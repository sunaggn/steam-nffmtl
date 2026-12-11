"""Recent-window Popularity baselines (v0.5, exploratory; added after the test results were seen).

The original Popularity counts positive reviews over 2010-2020, so it predicts 2022 from mostly
old activity. This script ranks the training catalog by positive reviews in one calendar year:

* ``Popularity-2020``: last training year only (stays inside the training period);
* ``Popularity-2021``: the validation year, the year immediately before the test year. The protocol
  already uses 2021 at test time to mask candidates; no other model uses 2021 interactions as
  input, so this row is a reference, not a protocol-equivalent baseline.

Counts come from the raw review file (all reviewers of that year, positive reviews, one count per
(user, game) pair), restricted to games in the training catalog. Results are written in the same
format as ``baselines`` so that ``compare`` can read them.

Usage (final-stage config, e.g. a final run's config.yaml):
    python scripts/recent_popularity.py --config CFG --years 2020 2021
"""
from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from steam_nffmtl.baselines import CountPopularityScorer
from steam_nffmtl.cli import _done, _eval_all, _guard_target, _identity, _save_result, _splits, _start
from steam_nffmtl.config import load_config
from steam_nffmtl.data import prepare_and_cache
from steam_nffmtl.evaluate import evaluate_classification_auc
from steam_nffmtl.protocol import classification_rows
from steam_nffmtl.repro import code_sha256


def year_counts(csv_path: str, item_ids: np.ndarray, year: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Positive reviews per training-catalog game in ``year`` (one per user-game pair)."""
    df = pd.read_csv(csv_path, usecols=["user_id", "app_id", "date", "is_recommended"])
    df = df[pd.to_datetime(df["date"]).dt.year == year]
    pos = df[df["is_recommended"].astype(bool)].drop_duplicates(["user_id", "app_id"])
    index = pd.Series(np.arange(len(item_ids)), index=pd.Index(item_ids))
    idx = index.reindex(pos["app_id"].to_numpy()).to_numpy()
    ok = ~np.isnan(idx)
    counts = np.bincount(idx[ok].astype(np.int64), minlength=len(item_ids)).astype(np.float64)
    info = {"year": year, "reviews_in_year": int(len(df)), "positive_pairs": int(len(pos)),
            "positive_pairs_in_catalog": int(ok.sum()), "catalog_games_with_count": int((counts > 0).sum())}
    return counts, info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--years", type=int, nargs="+", default=[2020, 2021])
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    _guard_target(cfg, args.split)
    run_dir, log = _start(cfg, f"recent-popularity-{args.split}", "recent_popularity",
                          {"years": args.years, "target": args.split, "exploratory": True})
    data = prepare_and_cache(cfg.data)
    if args.split == "val" and any(y >= cfg.data.val_year for y in args.years):
        raise ValueError("validation evaluation may only use training years")
    splits = _splits(data, cfg, args.split)
    auc_rows = classification_rows(data, args.split, cfg.eval.auc_rows, cfg.eval.sample_seed)
    for year in args.years:
        counts, info = year_counts(cfg.data.recommendations_csv, data.item_ids, year)
        name = f"Popularity-{year}"
        scorer = CountPopularityScorer(counts, name)
        settings = {"model": name, "train_task": cfg.task.primary, "params": {"year": year, "source": "raw csv"},
                    "exploratory": True}
        ident = _identity(cfg, data, settings, cfg.experiment.stage, code_sha256(), name)
        t0 = time.time()
        auc = evaluate_classification_auc(scorer, auc_rows)
        for res in _eval_all(scorer, splits, data, cfg):
            _save_result(run_dir, res, ident, {"seed": 0, "seed_dependent": False, "model_params": info,
                                              "auc": auc, "exploratory": True})
            log.info("%-16s %-17s ndcg@20=%.5f recall@20=%.5f users=%d", name, res.split_name,
                     res.summary.get("ndcg@20", float("nan")), res.summary.get("recall@20", float("nan")),
                     res.coverage["evaluated_users"])
        log.info("%s: %s; AUC=%.4f; %.0fs", name, info, auc["auc_review_label"], time.time() - t0)
    _done(run_dir)


if __name__ == "__main__":
    main()
