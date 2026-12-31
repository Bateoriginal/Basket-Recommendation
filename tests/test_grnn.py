"""Tests for GRNN training samples and purchase history."""

import torch

from tests.test_scoring import make_trainer


def test_training_uses_only_real_purchases(tmp_path):
    trainer = make_trainer(tmp_path, "grnn")
    assert trainer.config.training.loss_type == "bpr"
    assert {s["label"] for s in trainer.data_module.train_dataset.samples} == {1.0}


def test_history_stops_before_the_target_basket(tmp_path):
    model = make_trainer(tmp_path, "grnn").model
    # Customer 3 has training baskets 9 and 10, and held-out basket 11.
    assert model._baskets_before(3, 9) == []
    assert model._baskets_before(3, 10) == [9]
    assert model._baskets_before(3, 11) == [9, 10]
    model.sequence_max_length = 1
    assert model._baskets_before(3, 11) == [10]


def test_training_and_scoring_agree_and_repeat(tmp_path):
    model = make_trainer(tmp_path, "grnn").model.eval()
    users, baskets, items = torch.tensor([3, 3, 5]), torch.tensor([9, 11, 16]), torch.tensor([3, 19, 0])
    with torch.no_grad():
        scores = model.get_all_item_scores(users, baskets)
        assert torch.equal(scores, model.get_all_item_scores(users, baskets))
        forward = model({"user_id": users, "basket_id": baskets, "item_id": items})["predictions"]
    torch.testing.assert_close(forward, scores[torch.arange(3), items])
