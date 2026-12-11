"""v0.5 exploratory additions: uniform-negative BPR, year popularity, table collection."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

torch = pytest.importorskip("torch")

from steam_nffmtl.baselines import (CountPopularityScorer, TorchBPRScorer, make_baseline,  # noqa: E402
                                    seed_dependent)

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _blocks(n_users: int = 60, n_items: int = 40, seed: int = 0) -> sp.csr_matrix:
    """Two user groups that each like one half of the catalog."""
    rng = np.random.default_rng(seed)
    rows, cols = [], []
    for u in range(n_users):
        half = np.arange(n_items // 2) + (0 if u < n_users // 2 else n_items // 2)
        for i in rng.choice(half, size=8, replace=False):
            rows.append(u); cols.append(i)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_users, n_items))


def test_bpr_uniform_learns_block_structure_and_is_deterministic():
    prof = _blocks()
    params = {"factors": 8, "learning_rate": 0.05, "regularization": 1e-4, "epochs": 40, "batch_size": 128}
    a = TorchBPRScorer(prof, params, seed=3, device="cpu")
    b = TorchBPRScorer(prof, params, seed=3, device="cpu")
    np.testing.assert_allclose(a.user_factors, b.user_factors, rtol=1e-5, atol=1e-6)
    assert a.history[-1] < a.history[0]
    s = a.score(np.array([0, 59]))
    assert s.shape == (2, 40)
    assert s[0, :20].mean() > s[0, 20:].mean()      # group 0 prefers the first half
    assert s[1, 20:].mean() > s[1, :20].mean()
    np.testing.assert_allclose(a.score_pairs(np.array([0, 59]), np.array([5, 30])), [s[0, 5], s[1, 30]], rtol=1e-6)


def test_bpr_uniform_registered():
    prof = _blocks()
    m = make_baseline("bpr_uniform", prof, np.zeros((40, 1)), {"factors": 4, "epochs": 1, "batch_size": 64}, 0)
    assert m.name == "BPR-uniform" and seed_dependent("BPR-uniform")


def test_count_popularity():
    s = CountPopularityScorer(np.array([3, 0, 7]), "Popularity-2020")
    assert s.score(np.array([0, 1])).tolist() == [[3, 0, 7], [3, 0, 7]]
    assert s.score_pairs(np.array([0]), np.array([2])).tolist() == [7]


def test_year_counts(tmp_path):
    rp = _load("recent_popularity")
    df = pd.DataFrame({"user_id": [1, 1, 2, 3, 3, 4],
                       "app_id": [10, 10, 10, 20, 99, 20],
                       "date": ["2020-01-01", "2020-05-01", "2020-03-03", "2020-02-02", "2020-02-02", "2019-12-31"],
                       "is_recommended": [True, True, True, True, True, True]})
    f = tmp_path / "r.csv"
    df.to_csv(f, index=False)
    counts, info = rp.year_counts(str(f), np.array([10, 20, 30]), 2020)
    assert counts.tolist() == [2, 1, 0]          # duplicate pair counted once; 99 not in catalog; 2019 excluded
    assert info["positive_pairs"] == 4 and info["positive_pairs_in_catalog"] == 3


def test_collect_tables(tmp_path):
    ct = _load("collect_tables")
    for model, seed, nd, run in [("NFF-MTL", 0, 0.03, "2026-01-01-a"), ("NFF-MTL", 1, 0.04, "2026-01-01-b"),
                                 ("ALS", 0, 0.05, "2026-01-01-c"), ("ALS", 0, 0.06, "2026-01-02-c")]:
        d = tmp_path / "runs" / run / "results"
        d.mkdir(parents=True)
        (d / f"{model}__test-positive.json").write_text(json.dumps({
            "model": model, "seed": seed, "valid": True, "summary": {"ndcg@20": nd, "recall@20": nd * 2},
            "beyond": {"coverage@20": 0.1, "gini@20": 0.9, "long_tail_share@20": 0.01, "arp@20": 100.0,
                       "novelty@20": 9.0}, "auc": {"auc_review_label": 0.6}}))
    ct.main(["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "o")])
    js = json.loads((tmp_path / "o" / "tables_v05.json").read_text())
    summ = {r["model"]: r for r in js["test-positive"]["summary"]}
    assert summ["ALS"]["ndcg20"] == pytest.approx(0.06)      # latest run of a repeated seed kept
    assert summ["NFF-MTL"]["ndcg20"] == pytest.approx(0.035) and summ["NFF-MTL"]["seeds"] == 2
