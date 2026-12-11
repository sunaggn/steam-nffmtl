"""Collect manuscript tables from saved result files (no training, no new evaluation).

Writes one markdown file and one JSON file with:

* per-seed NDCG@20 / Recall@20 of every model with test results (supplementary table);
* list properties at K=20 and review-label AUC per model, mean over seeds (Table 6 rows);
* the tuning record: every validation candidate with its NDCG@20 and the selected one per model.

Usage:
    python scripts/collect_tables.py --runs /content/drive/MyDrive/steamRS/runs_final \
        --tuning /content/drive/MyDrive/steamRS/runs_tuning --out tables_v05
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LIST_KEYS = ["coverage@20", "gini@20", "long_tail_share@20", "arp@20", "novelty@20"]


def load_results(roots: list[Path], split: str) -> pd.DataFrame:
    rows = []
    for root in roots:
        for f in sorted(root.glob(f"*/results/*__{split}.json")):
            try:
                r = json.loads(f.read_text())
            except Exception:
                continue
            if not r.get("valid", True):
                continue
            rows.append({"model": r["model"], "seed": r.get("seed"), "seed_dependent": r.get("seed_dependent"),
                         "run": f.parent.parent.name, "config_id": r.get("config_id"),
                         "ndcg@20": r["summary"].get("ndcg@20"), "recall@20": r["summary"].get("recall@20"),
                         **{k: r.get("beyond", {}).get(k) for k in LIST_KEYS},
                         "auc": (r.get("auc") or {}).get("auc_review_label")})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # one row per model and seed: keep the latest run (directory names start with a timestamp)
    df = df.sort_values("run").drop_duplicates(["model", "seed"], keep="last")
    return df


def tuning_record(roots: list[Path]) -> pd.DataFrame:
    frames = []
    for root in roots:
        for f in sorted(root.glob("*tune*/tuning_results.csv")):
            d = pd.read_csv(f)
            d["run"] = f.parent.name
            sel = f.parent / "selection.json"
            chosen = json.loads(sel.read_text()) if sel.exists() else {}
            d["selected"] = [bool(k in chosen and int(t) == int(_trial_of(chosen[k], d, k)))
                             for k, t in zip(d["key"], d["trial"])]
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _trial_of(sel: dict[str, Any], d: pd.DataFrame, key: str) -> int:
    mine = d[d["key"] == key]
    metric = sel.get("metric", "ndcg@20")
    best = mine.sort_values([metric, "trial"], ascending=[False, True]).iloc[0]
    return int(best["trial"])


def md_table(df: pd.DataFrame, floatfmt: dict[str, str]) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else format(v, floatfmt.get(c, ".5f")))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tuning", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    roots = [Path(r) for r in args.runs]
    md, js = ["# Tables collected from saved results (v0.5)\n"], defaultdict(dict)
    for split in ("test-positive", "test-interaction"):
        df = load_results(roots, split)
        if df.empty:
            continue
        per_seed = df.pivot_table(index="seed", columns="model", values="ndcg@20", aggfunc="first")
        md += [f"## Per-seed NDCG@20, {split}\n", md_table(per_seed.reset_index(), {"seed": ".0f"}), ""]
        agg = df.groupby("model").agg(seeds=("seed", "nunique"), ndcg20=("ndcg@20", "mean"),
                                      ndcg20_sd=("ndcg@20", "std"), recall20=("recall@20", "mean"),
                                      **{k.replace("@20", ""): (k, "mean") for k in LIST_KEYS},
                                      auc=("auc", "mean")).sort_values("ndcg20", ascending=False)
        fmt = {"coverage": ".3f", "gini": ".3f", "long_tail_share": ".4f", "arp": ".0f", "novelty": ".2f",
               "auc": ".3f", "seeds": ".0f"}
        md += [f"## Model summary and list properties (K=20), {split}\n", md_table(agg.reset_index(), fmt), ""]
        js[split] = {"per_seed": df.to_dict(orient="records"), "summary": agg.reset_index().to_dict(orient="records")}
    tune = tuning_record([Path(t) for t in args.tuning])
    if not tune.empty:
        keep = [c for c in tune.columns if c in ("run", "model", "trial", "ndcg@20", "selected") or c.startswith("param.")]
        md += ["## Tuning record (validation 2021, NDCG@20)\n", md_table(tune[keep], {"trial": ".0f"}), ""]
        js["tuning"] = tune.to_dict(orient="records")
    (out / "tables_v05.md").write_text("\n".join(md), encoding="utf-8")
    (out / "tables_v05.json").write_text(json.dumps(js, indent=1, default=str), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
