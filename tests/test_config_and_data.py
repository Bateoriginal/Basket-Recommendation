"""Tests for config loading and data file parsing."""

import shutil
from pathlib import Path

import pytest
import scipy.sparse as sp
import torch

from data import MITGNNDataModule
from data.base_data import BasketDataset
from evaluator.prediction_analyzer import PredictionAnalyzer
from models import GraphSAGEModel
from tests.test_next_purchase import make_predictor
from utils import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RUNNABLE = sorted(p for p in CONFIGS.rglob("*.yaml") if "base" not in p.relative_to(CONFIGS).parts)


@pytest.mark.parametrize("path", RUNNABLE, ids=lambda p: str(p.relative_to(CONFIGS)))
def test_every_shipped_config_loads(path):
    config = load_config(path)
    assert config.model.use_explicit_regularization is True


@pytest.mark.parametrize("token,expected", [
    ("20141129", True), ("20260101", True), ("20301231", True),
    ("20261301", False), ("20250230", False), ("12345678", False), ("2026", False),
])
def test_dates_are_recognised(token, expected):
    assert BasketDataset._is_date(token) is expected


def test_matrices_are_not_shared_between_tasks(tmp_path):
    _, config, _, _ = make_predictor(tmp_path, "mitgnn")
    next_basket = config.get_data_directory()
    within = next_basket.parent / "within_basket"
    shutil.copytree(next_basket, within)
    (within / "test_u2b.txt").unlink()
    (within / "train_b2i.txt").write_text((within / "train_b2i.txt").read_text().replace("15", "16"))
    matrices = []
    for config.data.within_basket in (False, True):
        data_module = MITGNNDataModule(config)
        data_module.setup()
        dataset = data_module.train_dataset
        assert (data_module.norm_adj_b2i != data_module._normalize_adj_single(dataset.R_b2i)).nnz == 0
        matrices.append(sp.csr_matrix(data_module.norm_adj_b2i))
    assert (matrices[0] != matrices[1]).nnz > 0


def test_prediction_report_shows_item_names(tmp_path):
    _, config, data_module, _ = make_predictor(tmp_path, "mitgnn")
    config.paths = {"output_dir": str(tmp_path / "out")}
    analyzer = PredictionAnalyzer(config, data_module)
    assert analyzer._load_item_mapping()[3] == "name 3"


def test_graphsage_builds_and_scores(tmp_path):
    _, config, data_module, _ = make_predictor(tmp_path, "mitgnn")
    config.model.variant = "graphsage"
    model = GraphSAGEModel(config, data_module.get_data_config()).eval()
    assert model.get_all_item_scores(torch.tensor([1, 2]), torch.tensor([3, 6])).shape == (2, 20)
