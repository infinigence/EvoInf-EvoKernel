"""Run a built-in serial flow with a synchronous, host-managed turn executor."""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional

from .base import Agent, TaskHandle, load_flow
from .budget import APIFAIL, IDLE, OK, TIMEOUT, RoundResult


@dataclass(frozen=True)
class Turn:
    role: str
    purpose: str
    timeout: float
    number: int
    state_dir: Path


@dataclass(frozen=True)
class Outcome:
    """Activity and transport status. Only the host decides whether to accept work."""

    changed: bool
    rc: int = 0
    timed_out: bool = False
    stop: bool = False


def validate(name: str, agents: Mapping[str, str]) -> Path:
    """Check role bindings and resolve a built-in schedule without importing it."""
    if name == "ralph_loop_variants/basic":
        required = {"agent"}
    elif name in ("predict_then_calibrate", "fix_across_workloads"):
        required = {"large_model", "small_model"}
    elif name == "flame_chase_variants/basic":
        if len(agents) < 2:
            raise ValueError("flame_chase requires at least two roles")
        required = set(agents)
    else:
        raise ValueError(f"unsupported embedded flow: {name!r}")
    if set(agents) != required:
        raise ValueError(f"{name} requires exactly these roles: {sorted(required)}")
    if any(not isinstance(s, str) or not s.strip() or not s.isprintable()
           for pair in agents.items() for s in pair):
        raise ValueError("roles and model labels must be nonempty printable strings")
    source = Path(__file__).resolve()
    root = source.parents[3]
    path = root / "flows" / name / "flow.py"
    if (root / "src/hiker/flow/embedded.py" != source or path.resolve() != path
            or not path.is_file()):
        raise ValueError(f"{name} requires an editable Hiker checkout with its flows/ directory")
    return path.parent


@dataclass
class _HostDriver:
    model: str
    name = "host"
    effort: Optional[str] = None


class _StopFlow(Exception):
    """Leave even a nested turn, such as an advisor intervention."""


class _HostTask(TaskHandle):
    def __init__(self, workspace, run_dir, agents, budget_seconds, flow_dir, run_round):
        roster = [Agent(role, _HostDriver(model), {}) for role, model in agents.items()]
        super().__init__(run_dir, agents=roster, budget_seconds=budget_seconds, flow_dir=flow_dir)
        self.submit_dir = workspace
        self.run_round = run_round

    def ensure_state(self, name, initial):
        return super().ensure_state(name, "")

    def render(self, template, **values):
        if template == "round.md":
            handoff = f" Hand off to {values['NEXT_AGENT']}." if "NEXT_AGENT" in values else ""
            return "Continue the task using the previous round's evidence." + handoff
        return {
            "writer.md": "Act as the primary writer. Test one change and record the result.",
            "rebase.md": "Advise the writer. Diagnose the stall and suggest a different approach.",
            "architect.md": "As architect, identify the bottleneck and propose a plan.",
            "tuner.md": "As tuner, test the plan across workloads and report measurements.",
            "integrator.md": "As integrator, combine and validate the strongest candidate.",
        }[template]

    def round(self, agent, prompt, *, timeout=None, label=""):
        n = len(self.rounds) + 1
        limit = min(timeout or self.budget.remaining, self.budget.remaining)
        if limit <= 0:
            self.finish("budget_exhausted")
            raise _StopFlow
        self.log(f"round {n} agent={agent.name} model={agent.driver.model} "
                 f"timeout={limit:g}s {label}")
        start = time.monotonic()
        outcome = self.run_round(Turn(agent.name, prompt, limit, n, self.state_dir))
        elapsed = time.monotonic() - start
        if not isinstance(outcome, Outcome):
            raise TypeError("run_round must return an Outcome")
        if outcome.timed_out:
            kind = TIMEOUT
        elif outcome.rc:
            kind = APIFAIL
        else:
            kind = OK if outcome.changed else IDLE
        result = RoundResult(kind, outcome.rc, elapsed, agent.name, changed=outcome.changed)
        self._record_round(n, agent, result, stopping=outcome.stop)
        if outcome.stop:
            self.finish("host_stop")
            raise _StopFlow
        return result


def run_flow(name: str, *, workspace: Path, run_dir: Path, agents: Mapping[str, str],
             budget_seconds: float, run_round: Callable[[Turn], Outcome]) -> dict:
    """Run an installed serial schedule. The caller must enforce each turn's timeout,
    reap its processes before returning and report activity on the relevant source only.
    The result is a scheduling summary. Exceptions from the caller propagate.
    """
    directory = validate(name, agents)
    if not math.isfinite(budget_seconds) or budget_seconds <= 0:
        raise ValueError("budget_seconds must be positive and finite")
    if not Path(workspace).is_dir():
        raise ValueError("workspace must be an existing directory")
    flow = load_flow(name, {"dir": directory, "min_round_secs": 0})
    task = _HostTask(Path(workspace), run_dir, agents, budget_seconds, directory, run_round)
    with contextlib.suppress(_StopFlow):
        flow.run(task)
    return task.flow_result(name)
