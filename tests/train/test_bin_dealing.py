"""Unit tests for _deal_bins (assignment of packed bins to DP shards, SKYRL_BIN_DEALING).

Run with:
  uv run --extra dev -- pytest tests/train/test_bin_dealing.py
"""

import random
import re

import pytest

from skyrl.train.dataset.collators import _deal_bins


def _random_bins(seed: int, n_bins: int):
    """Bins of 1-5 documents each, mixing short (100-4000) and long (20K-120K token) documents."""
    rng = random.Random(seed)
    lengths, bins = [], []
    for _ in range(n_bins):
        b = []
        for _ in range(rng.randint(1, 5)):
            b.append(len(lengths))
            lengths.append(rng.randint(100, 4000) if rng.random() < 0.7 else rng.randint(20000, 120000))
        bins.append(b)
    return bins, lengths


def _balances(note: str):
    m = re.search(r"predicted rank balance ([0-9.]+), round-robin ([0-9.]+)", note)
    return float(m.group(1)), float(m.group(2))


def test_round_robin_is_the_default(monkeypatch):
    monkeypatch.delenv("SKYRL_BIN_DEALING", raising=False)
    bins, lengths = _random_bins(0, 12)
    shard_bins, note = _deal_bins(bins, lengths, 4)
    assert shard_bins == [[bins[i] for i in range(s, 12, 4)] for s in range(4)]
    assert "dealing=round_robin" in note


@pytest.mark.parametrize("dp_size,n_bins", [(1, 3), (4, 12), (8, 104), (16, 112)])
def test_cost_keeps_every_bin_and_equal_counts(monkeypatch, dp_size, n_bins):
    monkeypatch.setenv("SKYRL_BIN_DEALING", "cost")
    bins, lengths = _random_bins(dp_size, n_bins)
    shard_bins, _ = _deal_bins(bins, lengths, dp_size)
    assert [len(s) for s in shard_bins] == [n_bins // dp_size] * dp_size
    assert sorted(tuple(b) for s in shard_bins for b in s) == sorted(tuple(b) for b in bins)


def test_cost_splits_heavy_bins_that_round_robin_stacks(monkeypatch):
    # Bins 0 and 2 hold one 100K-token document each; bins 1 and 3 hold 100 documents of 1000 tokens each.
    # Round-robin puts both heavy bins on shard 0; cost dealing puts one heavy bin on each shard.
    lengths = [100_000, 100_000] + [1000] * 200
    bins = [[0], list(range(2, 102)), [1], list(range(102, 202))]
    monkeypatch.setenv("SKYRL_BIN_DEALING", "cost")
    shard_bins, note = _deal_bins(bins, lengths, 2)
    assert sorted(len(b) for b in shard_bins[0]) == [1, 100]
    assert sorted(len(b) for b in shard_bins[1]) == [1, 100]
    chosen, round_robin = _balances(note)
    assert chosen == pytest.approx(1.0)
    assert round_robin < 0.7


def test_unknown_mode_raises(monkeypatch):
    monkeypatch.setenv("SKYRL_BIN_DEALING", "random")
    with pytest.raises(ValueError, match="SKYRL_BIN_DEALING"):
        _deal_bins([[0]], [10], 1)
