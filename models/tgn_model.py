"""
TGN model implementation for basket prediction.

TGN is MITGNN plus a time embedding. As in the original TensorFlow model, the time
embedding goes into each basket before graph convolution, so when customers shopped
shapes the basket, customer and item embeddings that are used for scoring.
"""

import logging
import math
from typing import Any, Dict

import torch
import torch.nn as nn

from .mitgnn_model import MITGNNModel
from utils.config import Config, TGNConfig


logger = logging.getLogger(__name__)


class TimeEmbedding(nn.Module):
    """Embeds basket times, in days, as learned mixes of cycles of different lengths."""
    
    def __init__(self, embed_dim: int, times: torch.Tensor, periods: list, extra_features: torch.Tensor = None):
        """
        Args:
            embed_dim: Embedding dimension
            times: Time of each basket in days [n_baskets]
            periods: Cycle lengths in days, e.g. 7 for weekly patterns
            extra_features: Optional further features per basket [n_baskets, n_features]
        """
        super().__init__()
        angles = 2 * math.pi * times.double().unsqueeze(1) / torch.tensor(periods, dtype=torch.float64)
        features = [torch.sin(angles), torch.cos(angles)]
        if extra_features is not None:
            extra = extra_features.double()
            features.append((extra - extra.mean(dim=0)) / extra.std(dim=0).clamp(min=1e-6))
        # Fixed inputs that come from the data, so they are not saved in checkpoints
        self.register_buffer("features", torch.cat(features, dim=1).float(), persistent=False)
        self.projection = nn.Linear(self.features.size(1), embed_dim, bias=False)
        nn.init.normal_(self.projection.weight, std=0.01)  # As in the original model
    
    def forward(self) -> torch.Tensor:
        """Return the time embedding of every basket [n_baskets, embed_dim]."""
        return self.projection(self.features)


class TGNModel(MITGNNModel):
    """MITGNN with a time embedding added to every basket before graph convolution."""
    
    def __init__(self, config: Config, data_config: Dict[str, Any]):
        """
        Initialize TGN model.
        
        Args:
            config: Global configuration object
            data_config: Data configuration from TGNDataModule, including `basket_times`
        """
        super().__init__(config, data_config)
        tgn = config.model.tgn or TGNConfig()
        self.temporal_weight = tgn.temporal_weight
        self.time_embedding = TimeEmbedding(
            self.embed_size, data_config['basket_times'], tgn.temporal_periods, data_config.get('window_features')
        )
        logger.info(f"TGN initialized with time cycles of {tgn.temporal_periods} days")
    
    def _basket_inputs(self) -> torch.Tensor:
        """Basket embeddings with their time embedding."""
        return self.basket_embedding.weight + self.temporal_weight * self.time_embedding()
