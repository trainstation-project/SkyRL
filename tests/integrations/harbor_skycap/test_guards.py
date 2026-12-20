"""The provider-outage gate (outage_guard.py) and the verifier retry, with fakes: no provider, no model."""

import asyncio
from types import SimpleNamespace

import pytest

from skyrl.integration.harbor.trial_metrics import TrialAttempts
from skyrl.integration.harbor_skycap import harbor_generator as hg
from skyrl.integration.harbor_skycap import outage_guard as og
from skyrl.integration.harbor_skycap.compose import TrialOutcome


async def fast_sleep(_seconds: float) -> None:
    await asyncio.sleep(0.01)


def failed(kind=None, agent_setup=None):
    info = SimpleNamespace(exception_type=kind) if kind else None
    return SimpleNamespace(exception_info=info, agent_setup=agent_setup, agent_execution=None)


def test_only_provider_failures_before_the_sandbox_count_as_an_outage() -> None:
    assert og.is_outage_result(failed("DaytonaServiceUnavailableError"))
    assert not og.is_outage_result(failed("DaytonaServiceUnavailableError", agent_setup=object()))
    assert not og.is_outage_result(failed("AgentTimeoutError"))
    assert not og.is_outage_result(failed())


def test_one_broken_task_does_not_close_the_gate_but_three_tasks_do() -> None:
    gate = og.OutageGate(threshold=8, min_tasks=3, window=60)
    for _ in range(40):
        gate.report(True, task="broken")
    gate.report(True, task="b")
    assert not gate.closed
    gate.report(True, task="c")
    assert gate.closed


@pytest.mark.asyncio
async def test_a_closed_gate_lets_one_canary_through_and_reopens_when_it_succeeds() -> None:
    gate = og.OutageGate(threshold=2, min_tasks=1, window=60, probe_every=0.05, canary_grace=60, sleep=fast_sleep)
    gate.report(True, task="a")
    gate.report(True, task="b")
    assert gate.closed
    waiters = [asyncio.create_task(gate.enter()) for _ in range(4)]
    done, pending = await asyncio.wait(waiters, timeout=0.5, return_when=asyncio.FIRST_COMPLETED)
    assert [w.result() for w in done] == [True] and len(pending) == 3
    gate.report(False, canary=True)
    assert await asyncio.gather(*pending) == [False] * 3 and not gate.closed


class FakeGenerator:
    """Just what ``_trial`` touches: each attempt takes the next (stop_reason, outage) of the script."""

    train_paths = "final"

    def __init__(self, gate, script):
        self._outage_gate, self.script, self.numbers = gate, list(script), []

    async def _attempt(self, prompt, trajectory_id, cache_salt, step, phase, attempt, attempts, info=None):
        self.numbers.append(attempt)
        stop_reason, info["outage"] = self.script.pop(0)
        return TrialOutcome(trajectory_id=trajectory_id, stop_reason=stop_reason)


async def run_trial(gate, script):
    gen = FakeGenerator(gate, script)
    outcome = await hg.HarborSkycapGenerator._trial(
        gen, "task", SimpleNamespace(instance_id="t"), None, 1, "train", TrialAttempts()
    )
    return outcome.stop_reason, gen.numbers


@pytest.mark.asyncio
async def test_outage_failures_do_not_use_up_a_trials_attempts(monkeypatch) -> None:
    monkeypatch.setattr(hg, "OUTAGE_RETRY_SEC", 0.0)
    down, broken, ok = ("error", True), ("error", False), ("complete", False)
    assert await run_trial(og.OutageGate(), [down, down, down, ok]) == ("complete", [0, 0, 0, 0])
    # Bounded while no outage is declared: three free retries, then the trial's own two attempts.
    assert await run_trial(og.OutageGate(), [down] * 5) == ("error", [0, 0, 0, 0, 1])
    # Guard off, or an ordinary failure: two attempts, as before.
    assert await run_trial(None, [down, down]) == ("error", [0, 1])
    assert await run_trial(og.OutageGate(), [broken, ok]) == ("complete", [0, 1])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retries, ran_on_call, calls, raises", [(0, None, 1, False), (2, 2, 2, False), (2, None, 3, True)]
)
async def test_a_verifier_whose_tests_never_ran_is_retried_then_raises(
    monkeypatch, tmp_path, retries, ran_on_call, calls, raises
) -> None:
    seen = []

    async def verifier(trial, **kwargs):
        seen.append(1)
        if len(seen) == ran_on_call:
            (tmp_path / "ctrf.json").write_text("{}")
        return SimpleNamespace(rewards={"reward": 0.0})

    monkeypatch.setattr(hg, "_original_run_shared_verifier", verifier)
    monkeypatch.setattr(hg, "VERIFIER_RETRIES", retries)
    monkeypatch.setattr(hg, "VERIFIER_RETRY_BACKOFF_SEC", 0.0)
    trial = SimpleNamespace(paths=SimpleNamespace(verifier_dir=tmp_path), config=SimpleNamespace(trial_name="t"))
    if raises:
        with pytest.raises(hg.VerifierTestsDidNotRunError):
            await hg._run_shared_verifier_retrying(trial)
    else:
        assert (await hg._run_shared_verifier_retrying(trial)).rewards == {"reward": 0.0}
    assert len(seen) == calls
