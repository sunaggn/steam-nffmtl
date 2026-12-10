"""Pre-registered analysis helpers in scripts/ (v0.4)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_ablation import equivalence_verdict, hierarchical_bootstrap, holm, welch_and_permutation  # noqa: E402

# Table 5 of the manuscript (NDCG@20 per seed, test 2022, positive relevance)
FULL = [0.03261, 0.03284, 0.03513, 0.03252, 0.03283]
NOC = [0.02918, 0.03140, 0.03036, 0.02887, 0.03280]
ST = [0.03548, 0.03688, 0.03516, 0.03746, 0.03666]


def test_welch_and_exact_permutation() -> None:
    r = welch_and_permutation(np.array(FULL), np.array(ST))
    assert r["p_welch"] == pytest.approx(stats.ttest_ind(FULL, ST, equal_var=False).pvalue)
    assert r["n_permutations"] == 252
    assert r["p_permutation"] == pytest.approx(2 / 252)      # the observed split is the most extreme one


def test_holm_and_verdicts() -> None:
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert equivalence_verdict(-0.004, -0.002, 0.0016).startswith("auxiliary task still reduces")
    assert equivalence_verdict(-0.001, 0.001, 0.0016).startswith("equivalent")
    assert equivalence_verdict(0.002, 0.003, 0.0016).startswith("auxiliary task helps")
    assert equivalence_verdict(-0.003, 0.0, 0.0016).startswith("inconclusive")


def test_bootstrap_centres_on_the_difference() -> None:
    rng = np.random.default_rng(0)
    base = rng.random(4000)
    mats = {"A": np.vstack([base + 0.10 + rng.normal(0, 0.001) for _ in range(5)]),
            "B": np.vstack([base + rng.normal(0, 0.001) for _ in range(5)])}
    bt = hierarchical_bootstrap(mats, [("A-B", "A", "B")], 500, 1)["A-B"]
    assert np.quantile(bt, 0.025) < 0.10 < np.quantile(bt, 0.975) + 0.002
    assert abs(bt.mean() - 0.10) < 0.002
