"""
uv run --isolated --extra dev --extra megatron pytest tests/backends/skyrl_train/distributed/test_recompute_layers_for_tokens.py
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("megatron.core")

from skyrl.backends.skyrl_train.distributed.megatron.megatron_utils import (  # noqa: E402
    set_recompute_layers_for_tokens,
)


def _config(granularity="full"):
    return SimpleNamespace(
        num_layers=32, recompute_granularity=granularity, recompute_method="uniform", recompute_num_layers=1
    )


@pytest.mark.parametrize(
    "num_tokens, recomputed",
    [(1_000, 0), (28_125, 0), (45_000, 12), (78_000, 21), (900_000, 31), (2_000_000, 32)],
)
def test_recomputes_only_the_layers_that_do_not_fit(num_tokens, recomputed):
    config = _config()
    assert set_recompute_layers_for_tokens(config, num_tokens, free_token_layers=900_000) == recomputed
    assert (config.recompute_method, config.recompute_num_layers) == ("block", recomputed)


def test_no_budget_or_no_full_recompute_leaves_config_alone():
    for config, budget in ((_config(), 0), (_config(granularity=None), 900_000), (_config("selective"), 900_000)):
        assert set_recompute_layers_for_tokens(config, 45_000, budget) == 32
        assert (config.recompute_method, config.recompute_num_layers) == ("uniform", 1)
