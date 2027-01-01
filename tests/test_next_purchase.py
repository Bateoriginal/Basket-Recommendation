"""Tests for next-purchase inference, using a small synthetic dataset."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import GRNNDataModule, MITGNNDataModule, TGNDataModule
from inference import METHODS, NextPurchasePredictor
from models import GRNNModel, MITGNNModel, TGNModel
from utils import load_config

VARIANTS = {
    "mitgnn": (MITGNNDataModule, MITGNNModel),
    "grnn": (GRNNDataModule, GRNNModel),
    "tgn": (TGNDataModule, TGNModel),
}
N_USERS, N_ITEMS = 12, 20


def make_predictor(tmp_path, variant):
    data_dir = tmp_path / "data" / "g" / "d" / "next_basket"
    data_dir.mkdir(parents=True)
    # Customer u always buys item u, plus item 15; the held-out basket repeats item u.
    u2b, b2i, test_u2b, test_b2i, b = [], [], [], [], 0
    for u in range(N_USERS):
        u2b.append(f"{u} {b} {b + 1}")
        b2i += [f"{b} {u} 15", f"{b + 1} {u} {u} {(u + 1) % N_USERS}"]
        test_u2b.append(f"{u} {b + 2}")
        test_b2i.append(f"{b + 2} {u} 19")
        b += 3
    names = ["item_no\titemDescription"] + [f"{i}\tname {i}" for i in range(N_ITEMS)]
    files = {"train_u2b": u2b, "train_b2i": b2i, "test_u2b": test_u2b, "test_b2i": test_b2i,
             "item_index_mapping": names}
    for name, lines in files.items():
        (data_dir / f"{name}.txt").write_text("\n".join(lines) + "\n")

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / f"{variant}_next.yaml")
    config.data.data_path = str(tmp_path / "data")
    config.data.datagroup, config.data.dataset = "g", "d"
    config.data.num_workers, config.data.batch_size = 0, 4
    module_cls, model_cls = VARIANTS[variant]
    data_module = module_cls(config)
    data_module.setup()
    torch.manual_seed(0)
    model = model_cls(config, data_module.get_data_config())
    checkpoint = tmp_path / "model.pth"
    # best_metric is a NumPy scalar in checkpoints saved by older versions of the trainer.
    torch.save({"model_state_dict": model.state_dict(), "config": config.to_dict(),
                "best_metric": np.float64(0.1)}, checkpoint)
    return NextPurchasePredictor.from_checkpoint(config, data_module, checkpoint), config, data_module, checkpoint


@pytest.mark.parametrize("variant", VARIANTS)
def test_recommendations_are_valid_and_repeatable(tmp_path, variant):
    predictor, *_ = make_predictor(tmp_path, variant)
    first = predictor.recommend(3, k=5)
    assert [r["rank"] for r in first] == [1, 2, 3, 4, 5]
    assert len({r["item_id"] for r in first}) == 5
    assert all(r["item_name"] == f"name {r['item_id']}" for r in first)
    assert [r["score"] for r in first] == sorted((r["score"] for r in first), reverse=True)
    assert predictor.recommend(3, k=5) == first


def test_exclusions_and_new_customers(tmp_path):
    predictor, *_ = make_predictor(tmp_path, "mitgnn")
    everything = predictor.recommend(3, k=N_ITEMS)
    assert len(everything) == N_ITEMS
    top = everything[0]["item_id"]
    assert top not in {r["item_id"] for r in predictor.recommend(3, k=N_ITEMS, cart=[top])}
    new_only = {r["item_id"] for r in predictor.recommend(3, k=N_ITEMS, include_repeats=False)}
    assert new_only == set(range(N_ITEMS)) - {3, 4, 15}

    expected = predictor._model_scores(sorted(predictor.user_baskets)).mean(axis=0)
    np.testing.assert_allclose(predictor.scores(None), expected)
    assert predictor.recommend(None) == predictor.recommend(9999)
    with pytest.raises(ValueError):
        predictor.recommend(3, cart=[N_ITEMS])


def test_baselines_and_evaluation(tmp_path):
    predictor, *_ = make_predictor(tmp_path, "mitgnn")
    history = predictor.recommend(3, k=2, method="history")
    assert (history[0]["item_id"], history[0]["times_bought"]) == (3, 2)
    assert history[1]["item_id"] == 15  # tied with item 4 for this customer, but more popular
    assert predictor.recommend(3, k=1, method="popular")[0]["item_id"] == 15

    result = predictor.evaluate(ks=(1, N_ITEMS))
    assert result["n_customers"] == N_USERS // 2  # the other half are validation customers
    # History finds the repeat purchase but not item 19: 1 of 2 items.
    assert result["metrics"]["history"][1] == {"recall": 0.5, "precision": 1.0, "hit_rate": 1.0}
    assert all(result["metrics"][m][N_ITEMS]["recall"] == 1.0 for m in METHODS)


def test_rejects_mismatched_config(tmp_path):
    _, config, data_module, checkpoint = make_predictor(tmp_path, "mitgnn")
    config.model.variant = "tgn"
    with pytest.raises(ValueError, match="trained as"):
        NextPurchasePredictor.from_checkpoint(config, data_module, checkpoint)
    config.model.variant = "mitgnn"
    config.data.within_basket = True
    with pytest.raises(ValueError, match="within_basket"):
        NextPurchasePredictor.from_checkpoint(config, data_module, checkpoint)
