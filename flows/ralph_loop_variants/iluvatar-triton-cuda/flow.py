"""iluvatar-triton-cuda -- single-agent loop for Iluvatar CoreX GPUs (BI-V150 / TG-V300).

Mirrors `ralph_loop_variants/triton-only` with CoreX-specific constraints: Triton (`warp_size=64`)
and CoreX CUDA C++, profiled with `ixkn-cli` / `ixsys`.
"""

from hiker import util
from hiker.flow import Flow, TaskHandle

STATE_INIT = """# STATE -- current best solution and conclusions

<!-- Cross-round memory. Overwrite at the end of each round: current best implementation,
     score, directions ruled out, profiling conclusions, and next steps. -->

## Current implementation
(not started yet)

## Best score
(none yet)

## Ruled out / dead ends
(none)

## Next steps
Read SPEC.md and the task's reference files, verify the CoreX GPU target (BI-V150 ivcore11 or
TG-V300 ivcore30), and establish whether the task is memory-bound or compute-bound.
"""

JOURNAL_INIT = """# JOURNAL -- per-round log

<!-- Append one entry per round: ### Round N (UTC) -- one-line conclusion;
     body: changes / data / conclusion / next steps. -->
"""


class IluvatarTritonCudaLoop(Flow):
    name = "iluvatar-triton-cuda"

    def run(self, task: TaskHandle) -> None:
        task.ensure_state("STATE.md", STATE_INIT)
        task.ensure_state("JOURNAL.md", JOURNAL_INIT)
        agent = task.agents[0]
        n = 0
        while task.budget.remaining > self.min_round_secs:
            n += 1
            rt = self.round_timeout(task)
            prompt = task.render("round.md", ROUND=n, AGENT_NAME=agent.name,
                                 ROUND_HUMAN=util.human_secs(rt))
            task.round(agent, prompt, timeout=rt)
            if task.idle_streak >= self.max_idle:
                task.log(f"{task.idle_streak} consecutive rounds with no changes, converged")
                return task.finish("converged")
            if agent.fail_streak >= int(self.cfg.get("max_infra_streak", 5)):
                return task.finish("infra_failure")
        task.finish("budget_exhausted")
