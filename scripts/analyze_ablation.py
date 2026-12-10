"""Pre-registered analysis of the NFF-MTL ablation contrasts (docs/2026-12-ablation-preregistration.md).

Reads the test-evaluation run folders of the NFF-MTL variants (any mix of
full, no_content, single_task, shuffled_content, clean_target; seeds 0-4 or more)
and reports, for every contrast A - B:

* seed-level Welch t-test on the per-seed means (no seed pairing) and an exact
  two-sided permutation test over all splits of the pooled seed means;
* a hierarchical bootstrap: seeds of each model resampled with replacement, users
  resampled with Poisson(1) weights shared by both models in a replicate;
* Holm adjustment over the contrast family (per metric);
* for the clean_target - single_task contrast, the pre-registered equivalence verdict.

Usage (Colab):
    python scripts/analyze_ablation.py --runs <eval-run-dir> <eval-run-dir> ... \
        --split test-positive --metrics ndcg@20 recall@20 --out ablation_test-positive
    python scripts/analyze_ablation.py --runs ... --split test-interaction --metrics ndcg@20 --out ablation_test-interaction
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

FULL, NOC, ST = "NFF-MTL", "NFF-MTL[no_content]", "NFF-MTL[single_task]"
SHUF, CLEAN = "NFF-MTL[shuffled_content]", "NFF-MTL[clean_target]"
# (label, A, B): statistic = mean(A) - mean(B)
DEFAULT_CONTRASTS = [
    ("C1 tag information at equal capacity", FULL, SHUF),
    ("C2 capacity / random item code", SHUF, NOC),
    ("C3 auxiliary task with clean target", CLEAN, ST),
    ("C4 effect of cleaning the target", CLEAN, FULL),
    ("C5 original tag ablation", FULL, NOC),
    ("C6 original auxiliary-task ablation", FULL, ST),
]
EQUIVALENCE = {"C3 auxiliary task with clean target": 0.0016}


def collect(run_dirs: list[str], split: str) -> pd.DataFrame:
    rows = []
    for d in run_dirs:
        for js in sorted(Path(d).glob(f"results/*__{split}.json")):
            meta = json.loads(js.read_text())
            if not meta["model"].startswith("NFF-MTL"):
                continue
            settings = dict(meta["training_settings"])
            settings.pop("variant", None)
            rows.append({"model": meta["model"], "seed": int(meta["seed"]), "csv": Path(str(js)[:-5] + ".csv.gz"),
                         "split_fp": meta["split_fingerprint"], "data_fp": meta["data_fingerprint"],
                         "settings": json.dumps(settings, sort_keys=True, default=str),
                         "code": meta.get("train_code_sha256", meta.get("code_sha256")), "valid": meta["valid"],
                         "run_dir": str(d)})
    if not rows:
        raise FileNotFoundError(f"No NFF-MTL results for split {split!r} in the given folders")
    res = pd.DataFrame(rows)
    for col, what in (("split_fp", "evaluation protocols"), ("data_fp", "prepared data"),
                      ("settings", "training settings (other than the variant)")):
        if res[col].nunique() != 1:
            raise ValueError(f"Runs mix different {what}; they are not comparable:\n"
                             + res[["model", "seed", col]].to_string())
    if not res["valid"].all():
        raise ValueError(f"Invalid results: {res.loc[~res['valid'], ['model', 'seed']].values.tolist()}")
    dup = res[res.duplicated(["model", "seed"], keep=False)]
    if len(dup):
        raise ValueError("Duplicate model/seed results:\n" + dup[["model", "seed", "run_dir"]].to_string())
    return res.sort_values(["model", "seed"]).reset_index(drop=True)


def load_matrix(res: pd.DataFrame, metric: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per model: array (n_seeds, n_users) of per-user metric values on one shared user order."""
    users = None
    out: dict[str, list[np.ndarray]] = {}
    for _, r in res.iterrows():
        f = pd.read_csv(r["csv"], usecols=["u", metric])
        if not f["u"].is_unique:
            raise ValueError(f"Duplicate users in {r['csv']}")
        f = f.sort_values("u")
        if users is None:
            users = f["u"].to_numpy()
        elif not np.array_equal(users, f["u"].to_numpy()):
            raise ValueError(f"User set of {r['csv']} differs from the others")
        out.setdefault(r["model"], []).append(f[metric].to_numpy(dtype=np.float64))
    return {m: np.vstack(v) for m, v in out.items()}, users


def welch_and_permutation(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    w = stats.ttest_ind(a, b, equal_var=False)
    pooled = np.concatenate([a, b])
    obs = a.mean() - b.mean()
    n = len(a)
    diffs = []
    for idx in itertools.combinations(range(len(pooled)), n):
        mask = np.zeros(len(pooled), dtype=bool)
        mask[list(idx)] = True
        diffs.append(pooled[mask].mean() - pooled[~mask].mean())
    diffs = np.asarray(diffs)
    p_perm = float((np.abs(diffs) >= abs(obs) - 1e-15).mean())
    return {"welch_t": float(w.statistic), "welch_df": float(w.df), "p_welch": float(w.pvalue),
            "p_permutation": p_perm, "n_permutations": int(len(diffs))}


def hierarchical_bootstrap(mats: dict[str, np.ndarray], contrasts: list[tuple[str, str, str]], n_boot: int,
                           seed: int, chunk: int = 200) -> dict[str, np.ndarray]:
    """Bootstrap distribution of mean(A) - mean(B) for every contrast."""
    rng = np.random.default_rng(seed)
    models = sorted(mats)
    stacked = np.vstack([mats[m] for m in models]).astype(np.float32)          # (sum seeds, n_users)
    offsets = np.cumsum([0] + [mats[m].shape[0] for m in models])
    n_users = stacked.shape[1]
    out = {c[0]: np.empty(n_boot) for c in contrasts}
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        w = rng.poisson(1.0, size=(n_users, b)).astype(np.float32)               # shared user weights
        seed_user_means = (stacked @ w) / w.sum(axis=0, keepdims=True)           # (sum seeds, b)
        model_means = {}
        for j, m in enumerate(models):
            block = seed_user_means[offsets[j]:offsets[j + 1]]                   # (n_seeds_m, b)
            pick = rng.integers(0, block.shape[0], size=(block.shape[0], b))      # seeds with replacement
            model_means[m] = np.take_along_axis(block, pick, axis=0).mean(axis=0)
        for label, a, bb in contrasts:
            out[label][done:done + b] = model_means[a] - model_means[bb]
        done += b
    return out


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted(p.items(), key=lambda kv: kv[1])
    m, run, adj = len(items), 0.0, {}
    for r, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - r) * v))
        adj[k] = run
    return adj


def equivalence_verdict(lo: float, hi: float, margin: float) -> str:
    if hi < -margin:
        return "auxiliary task still reduces ranking accuracy with the clean target"
    if lo > margin:
        return "auxiliary task helps with the clean target"
    if -margin <= lo and hi <= margin:
        return f"equivalent within +/-{margin} (neither helps nor hurts at this margin)"
    return "inconclusive at this number of seeds (pre-registered: extend clean_target and single_task to seeds 5-9)"


def analyse(res: pd.DataFrame, metrics: list[str], contrasts: list[tuple[str, str, str]], n_boot: int,
            seed: int) -> dict[str, Any]:
    present = set(res["model"])
    usable = [c for c in contrasts if c[1] in present and c[2] in present]
    skipped = [c[0] for c in contrasts if c not in usable]
    report: dict[str, Any] = {"runs": res[["model", "seed", "run_dir", "code"]].to_dict("records"),
                              "skipped_contrasts_missing_models": skipped, "metrics": {}}
    for metric in metrics:
        mats, users = load_matrix(res, metric)
        boots = hierarchical_bootstrap(mats, usable, n_boot, seed)
        rows, p_w, p_b = {}, {}, {}
        for label, a, b in usable:
            sa, sb = mats[a].mean(axis=1), mats[b].mean(axis=1)
            d = float(sa.mean() - sb.mean())
            bt = boots[label]
            lo, hi = np.quantile(bt, [0.025, 0.975])
            p_boot = float(min(1.0, 2 * min((bt <= 0).mean(), (bt >= 0).mean())))
            row = {"A": a, "B": b, "seeds_A": len(sa), "seeds_B": len(sb),
                   "seed_means_A": sa.round(6).tolist(), "seed_means_B": sb.round(6).tolist(),
                   "mean_A": float(sa.mean()), "mean_B": float(sb.mean()), "diff": d,
                   "diff_rel_to_full": d / float(mats[FULL].mean()) if FULL in mats else None,
                   **welch_and_permutation(sa, sb),
                   "boot_ci95": [float(lo), float(hi)], "p_boot": p_boot}
            if label in EQUIVALENCE:
                row["equivalence_margin"] = EQUIVALENCE[label]
                row["verdict"] = equivalence_verdict(lo, hi, EQUIVALENCE[label])
            rows[label] = row
            p_w[label], p_b[label] = row["p_welch"], p_boot
        hw, hb = holm(p_w), holm(p_b)
        for label in rows:
            rows[label]["p_welch_holm"] = hw[label]
            rows[label]["p_boot_holm"] = hb[label]
        report["metrics"][metric] = {"n_users": int(len(users)), "n_boot": n_boot, "contrasts": rows}
    return report


def markdown(report: dict[str, Any], split: str) -> str:
    lines = [f"# Ablation contrasts, {split}", ""]
    for metric, m in report["metrics"].items():
        lines += [f"## {metric} ({m['n_users']:,} users, {m['n_boot']:,} bootstrap replicates)", "",
                  "| Contrast | A | B | diff | rel. to full | Welch p (Holm) | perm. p | bootstrap 95% CI | boot p (Holm) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for label, r in m["contrasts"].items():
            rel = "" if r["diff_rel_to_full"] is None else f"{100 * r['diff_rel_to_full']:+.1f}%"
            lines.append(f"| {label} | {r['A']} ({r['seeds_A']}) | {r['B']} ({r['seeds_B']}) | {r['diff']:+.5f} | {rel} | "
                         f"{r['p_welch_holm']:.3g} | {r['p_permutation']:.3g} | "
                         f"[{r['boot_ci95'][0]:+.5f}, {r['boot_ci95'][1]:+.5f}] | {r['p_boot_holm']:.3g} |")
        for label, r in m["contrasts"].items():
            if "verdict" in r:
                lines += ["", f"**{label}** (margin ±{r['equivalence_margin']}): {r['verdict']}"]
        lines.append("")
    if report["skipped_contrasts_missing_models"]:
        lines.append(f"Skipped (models missing): {', '.join(report['skipped_contrasts_missing_models'])}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="test-evaluation run folders of NFF-MTL variants")
    ap.add_argument("--split", default="test-positive")
    ap.add_argument("--metrics", nargs="+", default=["ndcg@20", "recall@20"])
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", required=True, help="output prefix (writes .json and .md)")
    args = ap.parse_args()
    res = collect(args.runs, args.split)
    rep = analyse(res, args.metrics, DEFAULT_CONTRASTS, args.n_boot, args.seed)
    rep.update({"split": args.split, "bootstrap_seed": args.seed})
    Path(args.out + ".json").write_text(json.dumps(rep, indent=2))
    Path(args.out + ".md").write_text(markdown(rep, args.split))
    print(markdown(rep, args.split))


if __name__ == "__main__":
    main()
