"""Exercise the built-in schedules without a benchmark, command driver or device."""

from __future__ import annotations

import pytest

from hiker.flow import base, embedded, vcs
from hiker.flow.embedded import Outcome, run_flow, validate

SINGLE = "ralph_loop_variants/basic"
RELAY = "flame_chase_variants/basic"
PAIR = {"large_model": "writer", "small_model": "helper"}


def test_writer_stalls_advisor_intervenes_then_writer_stops(tmp_path, monkeypatch):
    monkeypatch.setenv("HIKER_ROOT", str(tmp_path))
    monkeypatch.setattr(vcs, "tree_fingerprint", lambda *_: pytest.fail("walked workspace"))
    seen = []
    run_dir = tmp_path / "run"

    def host(turn):
        seen.append(turn)
        state = turn.state_dir / "STATE.md"
        assert state.read_text() == ("" if turn.number == 1 else str(turn.number - 1))
        state.write_text(str(turn.number))
        return Outcome(changed=turn.number == 6, stop=turn.number == 6)

    report = run_flow("predict_then_calibrate", agents=PAIR, workspace=tmp_path,
                      run_dir=run_dir, budget_seconds=60, run_round=host)
    assert [t.number for t in seen] == list(range(1, 7))
    assert [t.role for t in seen] == ["large_model"] * 4 + ["small_model", "large_model"]
    assert "Advise" in seen[4].purpose
    assert all(0 < t.timeout <= 30 and "kernel.py" not in t.purpose for t in seen)
    assert report["exit_reason"] == "host_stop"
    assert report["rounds_idle"] == 5 and report["rounds_with_progress"] == 1
    assert report["per_agent"]["small_model"]["rounds"] == 1
    assert report["state_bytes"] == {"STATE.md": 1, "JOURNAL.md": 0}
    assert "rebase=1" in (run_dir / "logs/flow.log").read_text()


def test_relay_uses_mapping_order_and_native_idle_limit(tmp_path):
    seen = []

    def idle(turn):
        seen.append(turn.role)
        return Outcome(changed=False)

    report = run_flow(RELAY, workspace=tmp_path, run_dir=tmp_path / "logs",
                      agents={"b": "first", "a": "second"}, budget_seconds=60, run_round=idle)
    assert seen == ["b", "a", "b"]
    assert report["exit_reason"] == "converged"


def test_workload_ring_stops_even_mid_cycle(tmp_path):
    seen = []

    def host(turn):
        seen.append(turn)
        return Outcome(changed=True, stop=turn.number == 4)

    run_flow("fix_across_workloads", workspace=tmp_path, agents=PAIR, run_dir=tmp_path / "run",
             budget_seconds=60, run_round=host)
    assert [t.role for t in seen] == ["small_model", "small_model", "large_model", "small_model"]
    assert all(duty in t.purpose for duty, t in zip(
        ["architect", "tuner", "integrator", "architect"], seen))


def test_failure_backoff_timeout_and_stop_do_not_rerun_a_turn(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(base.time, "sleep", waits.append)
    outcomes = iter([Outcome(False, rc=1), Outcome(False, rc=124, timed_out=True),
                     Outcome(False, rc=2, stop=True)])
    report = run_flow(SINGLE, workspace=tmp_path, run_dir=tmp_path / "run", budget_seconds=100,
                      agents={"agent": "model"}, run_round=lambda _: next(outcomes))
    assert waits == [30]
    assert report["exit_reason"] == "host_stop"
    assert report["rounds_timeout"] == 1 and report["infra_failures"] == 2


@pytest.mark.parametrize(("name", "roles"), [
    ("../flow", PAIR), ("live_weave", PAIR), (SINGLE, PAIR), (SINGLE, {"agent": ""}),
    (RELAY, {"a": "only"}), ("predict_then_calibrate", {"a": "x", "b": "y"}),
])
def test_reject_unreviewed_schedules_and_bad_bindings(name, roles):
    with pytest.raises(ValueError):
        validate(name, roles)


def test_require_a_checkout_with_the_selected_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(embedded, "__file__", str(tmp_path / "src/hiker/flow/embedded.py"))
    with pytest.raises(ValueError, match="editable"):
        validate(SINGLE, {"agent": "model"})


def test_plain_workspace_does_not_inherit_a_parent_commit(tmp_path):
    work = tmp_path / "child"
    work.mkdir()
    vcs.init_repo(tmp_path, msg="parent")
    report = run_flow(SINGLE, workspace=work, run_dir=tmp_path / "run", budget_seconds=60,
                      agents={"agent": "model"}, run_round=lambda _: Outcome(False, stop=True))
    assert report["head"] is None


def test_bad_inputs_do_not_start_turns_and_callback_errors_propagate(tmp_path):
    def host(_):
        raise RuntimeError("host error")

    def run(workspace=tmp_path, budget=60, callback=host):
        return run_flow(SINGLE, workspace=workspace, run_dir=tmp_path / "run",
                        agents={"agent": "model"}, budget_seconds=budget, run_round=callback)

    with pytest.raises(ValueError, match="workspace"):
        run(workspace=tmp_path / "absent")
    with pytest.raises(ValueError, match="budget"):
        run(budget=float("nan"))
    with pytest.raises(TypeError, match="Outcome"):
        run(callback=lambda _: None)
    with pytest.raises(RuntimeError, match="host error"):
        run()
