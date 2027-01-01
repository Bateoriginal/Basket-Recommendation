"""Tests for how the trainer scores, splits and selects models."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluator import UnifiedEvaluator
from tests.test_next_purchase import N_ITEMS, N_USERS, make_predictor
from run import find_checkpoint
from trainer import UnifiedTrainer


class FixedScores(torch.nn.Module):
    """Ranks each customer's own item first, then item 19, then everything else."""

    def get_all_item_scores(self, user_ids, basket_ids):
        scores = torch.zeros(len(user_ids), N_ITEMS)
        scores[:, 19] = 1.0
        scores[torch.arange(len(user_ids)), user_ids] = 2.0
        return scores


def make_trainer(tmp_path, variant="mitgnn", **evaluation):
    _, config, data_module, _ = make_predictor(tmp_path, variant)
    config.paths = {"output_dir": str(tmp_path / "out")}
    config.system.tensorboard = {"enabled": False}
    config.evaluation.prediction_analysis = {"enabled": False}
    for name, value in evaluation.items():
        setattr(config.evaluation, name, value)
    trainer = UnifiedTrainer(config, torch.device("cpu"))
    trainer.setup(data_module, UnifiedEvaluator(config, data_module))
    return trainer


def test_next_basket_configs_count_repeat_purchases(tmp_path):
    assert make_trainer(tmp_path).config.evaluation.filter_training_items is False


@pytest.mark.parametrize("filter_items", [True, False])
def test_perfect_model_scores_full_recall(tmp_path, filter_items):
    # Each test basket holds one repeat purchase and one new item (19).
    trainer = make_trainer(tmp_path, filter_training_items=filter_items)
    trainer.model = FixedScores()
    metrics = trainer.evaluate("test")
    assert metrics["recall@10"] == pytest.approx(1.0)
    assert metrics["precision@10"] == pytest.approx(0.1 if filter_items else 0.2)


@pytest.mark.parametrize("variant", ["mitgnn", "grnn", "tgn"])
def test_validation_and_test_customers_do_not_overlap(tmp_path, variant):
    data_module = make_trainer(tmp_path, variant).data_module
    val, test = (
        {int(u) for batch in loader for u in batch["user_id"]}
        for loader in (data_module.val_loader, data_module.test_loader)
    )
    assert not val & test
    assert val | test == set(range(N_USERS))


def test_final_test_and_test_mode_use_best_model(tmp_path, monkeypatch):
    trainer = make_trainer(tmp_path)
    trainer.config.training.epochs = 3
    trainer.config.training.test_start_epoch = 2
    recalls = iter([0.1, 0.9, 0.2])  # epoch 1 is the best
    evaluate, final_weights = trainer.evaluate, {}

    def fake_evaluate(mode="val"):
        if mode == "val":
            return {**evaluate("val"), "recall@20": next(recalls)}
        final_weights.update({k: v.clone() for k, v in trainer.model.state_dict().items()})
        return evaluate("test")

    monkeypatch.setattr(trainer, "evaluate", fake_evaluate)
    trainer.train()
    best_path = find_checkpoint(trainer.config)
    assert best_path.name == "best_model.pth"
    best = torch.load(best_path)
    assert best["epoch"] == trainer.best_epoch == 1
    assert torch.equal(final_weights["user_embedding.weight"], best["model_state_dict"]["user_embedding.weight"])


def test_trainer_loads_checkpoints_from_before_the_numpy_fix(tmp_path):
    trainer = make_trainer(tmp_path)
    old = tmp_path / "old.pth"
    torch.save({"model_state_dict": trainer.model.state_dict(), "epoch": 4, "best_metric": np.float64(0.3)}, old)
    trainer.load_checkpoint(str(old))
    assert (trainer.current_epoch, trainer.best_metric) == (4, 0.3)
