"""v0.4 ablation controls: shuffled_content and clean_target (docs/2026-12-ablation-preregistration.md)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from steam_nffmtl import cli
from steam_nffmtl.config import ExperimentConfig, load_config
from steam_nffmtl.data import PreparedData
from steam_nffmtl.identity import nffmtl_training_settings, signature
from steam_nffmtl.synthetic import make_synthetic
from steam_nffmtl.train import (TAG_PERMUTATION_OFFSET, VARIANTS, load_checkpoint, model_spec,
                                regression_game_mask, tag_permutation)

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "smoke.yaml"

# Signatures of the original variants under the default config, computed with v0.3.1 (commit ec172b1).
# If these change, checkpoints of the published runs could no longer be loaded or compared.
V031_SIGNATURES = {
    "full": "1a66a8c8eb5ba7008c407c7fccc2b1d75fc5545c2943168b8b894853b5f5bf27",
    "no_content": "cfd421cc8a94f1219a608c8814ed5ae9f6e46b2091d5834017b963922df43214",
    "single_task": "a782f49aa143c17d897599461fe4528be33604bfa78956b14b610e11f5131955",
}


def test_original_variants_are_unchanged(tiny_data) -> None:
    assert VARIANTS["full"] == {"use_content": True, "use_mtl": True}
    assert VARIANTS["no_content"] == {"use_content": False, "use_mtl": True}
    assert VARIANTS["single_task"] == {"use_content": True, "use_mtl": False}
    cfg = ExperimentConfig()
    for v, sig in V031_SIGNATURES.items():
        assert signature(nffmtl_training_settings(cfg, v)) == sig
        assert set(model_spec(tiny_data, cfg, v)) == {"variant", "use_content", "use_mtl", "n_users", "n_items",
                                                      "n_tags", "embedding_dim", "hidden", "dropout"}


def test_new_variants_have_their_own_identity() -> None:
    cfg = ExperimentConfig()
    sigs = {v: signature(nffmtl_training_settings(cfg, v)) for v in VARIANTS}
    assert len(set(sigs.values())) == len(VARIANTS)
    # same architecture as the full model
    for v in ("shuffled_content", "clean_target"):
        assert VARIANTS[v]["use_content"] and VARIANTS[v]["use_mtl"]


def test_tag_permutation_is_seeded_and_a_permutation() -> None:
    p0, p0b, p1 = tag_permutation(500, 0), tag_permutation(500, 0), tag_permutation(500, 1)
    assert np.array_equal(p0, p0b) and not np.array_equal(p0, p1)
    assert np.array_equal(np.sort(p0), np.arange(500))
    assert np.array_equal(p0, np.random.default_rng(TAG_PERMUTATION_OFFSET).permutation(500))


def _fake_data(hours_by_game: dict[int, list[float]]) -> SimpleNamespace:
    items = np.concatenate([[g] * len(h) for g, h in hours_by_game.items()]).astype(np.int64)
    hours = np.concatenate([h for h in hours_by_game.values()]).astype(np.float32)
    n_items = max(hours_by_game) + 1
    return SimpleNamespace(train={"i": items, "hours_log": np.log1p(hours)}, n_items=n_items,
                           item_ids=np.arange(1000, 1000 + n_items))


def test_regression_game_mask_rule() -> None:
    light = list(np.linspace(0.5, 40, 200))                 # p99 far below 500 h -> kept
    heavy = list(np.linspace(1, 300, 196)) + [900.0] * 4     # 2 % of rows >= 500 h -> p99 >= 500 -> excluded
    border = list(np.linspace(1, 300, 199)) + [900.0]        # 0.5 % >= 500 h -> p99 < 500 -> kept
    zeros = [0.0] * 50                                       # no regression rows -> irrelevant, kept
    keep, rep = regression_game_mask(_fake_data({0: light, 1: heavy, 2: border, 3: zeros}), 0.99, 500.0)
    assert keep.tolist() == [True, False, True, True]
    assert rep["games_excluded"] == 1 and rep["games_with_reg_rows"] == 3
    assert rep["regression_rows_before"] == 600 and rep["regression_rows_after"] == 400
    assert rep["excluded_app_ids_top20_by_rows"] == [1001]


def _cfg(tmp: Path) -> ExperimentConfig:
    d = tmp / "d"
    make_synthetic(d, n_users=400, n_items=80)
    over = {"experiment": {"stage": "pilot"}, "runs_dir": str(tmp / "r"),
            "data": {"recommendations_csv": str(d / "recommendations.csv"),
                     "metadata_json": str(d / "games_metadata.json"), "cache_dir": str(tmp / "c")},
            "train": {"max_epochs": 1, "max_batches_per_epoch": 3}}
    return load_config(SMOKE, over)


def test_shuffled_content_trains_and_reloads_permuted_tags(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    run = cli.cmd_train(cfg, "shuffled_content", [3])[0]
    info = json.loads((run / "training.json").read_text())
    assert info["tag_permutation"]["rng_seed"] == TAG_PERMUTATION_OFFSET + 3
    data = PreparedData.load(next((tmp_path / "c").glob("pp2-*")))
    model, ckpt = load_checkpoint(run / "checkpoint_best.pt", data, cfg, torch.device("cpu"))
    expected = data.tag_matrix[tag_permutation(data.n_items, 3)]
    assert ckpt["variant"] == "shuffled_content"
    np.testing.assert_array_equal(model.tags.numpy(), expected)
    assert not np.array_equal(model.tags.numpy(), data.tag_matrix)


def test_clean_target_trains_and_logs_filter(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    run = cli.cmd_train(cfg, "clean_target", [0])[0]
    info = json.loads((run / "training.json").read_text())
    rep = info["regression_filter"]
    assert rep["regression_rows_after"] <= rep["regression_rows_before"]
    assert 0.0 <= rep["regression_rows_removed_share"] <= 1.0
    data = PreparedData.load(next((tmp_path / "c").glob("pp2-*")))
    model, _ = load_checkpoint(run / "checkpoint_best.pt", data, cfg, torch.device("cpu"))
    np.testing.assert_array_equal(model.tags.numpy(), data.tag_matrix)   # tags untouched
    assert model.hour_head is not None


def test_model_buffer_does_not_alias_data_tags(tiny_data) -> None:
    from steam_nffmtl.train import build_model
    cfg = ExperimentConfig()
    cfg.train.embedding_dim, cfg.train.hidden = 8, [16, 8, 4]
    before = tiny_data.tag_matrix.copy()
    model = build_model(tiny_data, cfg, "full")
    with torch.no_grad():
        model.tags.zero_()
    np.testing.assert_array_equal(tiny_data.tag_matrix, before)
