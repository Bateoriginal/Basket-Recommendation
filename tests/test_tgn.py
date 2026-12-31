"""Tests for the TGN time embedding."""

import pytest
import torch

from data import TGNDataModule
from models import TGNModel
from tests.test_next_purchase import N_USERS, make_predictor


def dated_module(tmp_path, dates=("20251231", "20260101"), **sliding_window):
    """Every customer's first and second baskets get these two dates."""
    _, config, _, _ = make_predictor(tmp_path, "tgn")
    folder = config.get_data_directory()
    for name in ("train_b2i", "test_b2i"):
        path = folder / f"{name}.txt"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(f"{line} {dates[0 if int(line.split()[0]) % 3 == 0 else 1]}" for line in lines))
    config.data.sliding_window.update(sliding_window)
    data_module = TGNDataModule(config)
    data_module.setup()
    return config, data_module


def test_dates_become_real_days(tmp_path):
    _, data_module = dated_module(tmp_path)
    assert data_module.train_dataset.train_b2i[0] == [0, 15]  # the date is not an item
    assert data_module.basket_times[:2].tolist() == [0, 1]  # 31 December to 1 January is one day


def test_changing_dates_changes_scores(tmp_path):
    config, data_module = dated_module(tmp_path)
    data_config = data_module.get_data_config()
    users, baskets = torch.arange(N_USERS), torch.arange(N_USERS) * 3
    scores = []
    for shift in (0.0, 100.0):
        torch.manual_seed(0)
        times = data_config["basket_times"].clone()
        times[1::3] += shift
        model = TGNModel(config, {**data_config, "basket_times": times}).eval()
        with torch.no_grad():
            scores.append(model.get_all_item_scores(users, baskets))
    assert not torch.allclose(scores[0], scores[1])


def test_time_embedding_learns(tmp_path):
    config, data_module = dated_module(tmp_path)
    model = TGNModel(config, data_module.get_data_config())
    batch = {"user_id": torch.tensor([1, 2]), "basket_id": torch.tensor([3, 6]),
             "item_id": torch.tensor([1, 2]), "neg_item_id": torch.tensor([7, 8])}
    output = model(batch)
    (output["neg_scores"] - output["pos_scores"]).sum().backward()
    assert model.time_embedding.projection.weight.grad.abs().sum() > 0


def test_sliding_window_features_are_used(tmp_path):
    config, data_module = dated_module(tmp_path, enabled=True, length=5)
    model = TGNModel(config, data_module.get_data_config())
    assert model.time_embedding.features.shape[1] == 2 * len(config.model.tgn.temporal_periods) + 5
    assert torch.isfinite(model.time_embedding.features).all()


def test_undated_baskets_are_rejected(tmp_path):
    _, data_module = dated_module(tmp_path)
    del data_module.train_dataset._basket_timestamps[0]
    with pytest.raises(ValueError, match="no date"):
        data_module._load_basket_times()
