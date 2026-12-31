"""
TGN data module for the unified basket prediction pipeline.

TGN uses the MITGNN data plus the date of each basket. Dates (YYYYMMDD) come from the end
of each line in train_b2i.txt, or from basket_timestamps.txt ("basket_id date").
Without dates, the order of each customer's baskets is used instead.
"""

import logging
from datetime import datetime
from typing import Any, Dict

import torch

from .base_data import BasketDataset
from .mitgnn_data import MITGNNDataModule
from utils.config import Config


logger = logging.getLogger(__name__)


class TGNDataModule(MITGNNDataModule):
    """MITGNN data plus the time of each basket in days."""
    
    def __init__(self, config: Config):
        """
        Initialize TGN data module.
        
        Args:
            config: Global configuration object
        """
        super().__init__(config)
        self.basket_times = None  # Days since the first training basket [n_baskets]
        self.window_features = None  # Sliding-window aggregates [n_baskets, 5], if enabled
    
    def _setup_variant_specific(self) -> None:
        """Set up the MITGNN data, then basket times and sliding-window features."""
        super()._setup_variant_specific()
        self._load_basket_times()
        self._create_sliding_window_aggregates()
    
    def _load_basket_times(self) -> None:
        """Set `basket_times` for training baskets. Held-out baskets stay at 0: they are not in the graph."""
        dataset = self.train_dataset
        dates = getattr(dataset, '_basket_timestamps', {})
        dates_file = self.data_path / "basket_timestamps.txt"
        if not dates and dates_file.exists():
            dates = dict(map(float, line.split()) for line in dates_file.read_text().splitlines() if line.strip())
        
        if dates:
            missing = [b for b in dataset.train_b2i if b not in dates]
            if missing:
                raise ValueError(f"{len(missing)} training baskets have no date, for example basket {missing[0]}")
            days = {b: self._to_day(dates[b]) for b in dataset.train_b2i}
        else:
            logger.warning("No basket dates found, using the order of each customer's baskets")
            days = {b: i for baskets in dataset.train_u2b.values() for i, b in enumerate(baskets)}
        
        first = min(days.values())
        self.basket_times = torch.zeros(self.statistics['n_baskets'], dtype=torch.float64)
        for basket_id, day in days.items():
            self.basket_times[basket_id] = day - first
        logger.info(f"Basket times cover {int(self.basket_times.max())} days")
    
    @staticmethod
    def _to_day(date: float) -> int:
        """Convert a YYYYMMDD date to a day number, so gaps between dates are real days."""
        token = f"{date:.0f}"
        if not BasketDataset._is_date(token):
            raise ValueError(f"Basket date {token} is not a valid YYYYMMDD date")
        return datetime.strptime(token, "%Y%m%d").toordinal()
    
    def _create_sliding_window_aggregates(self) -> None:
        """Create additional temporal features from sliding windows over basket history."""
        sw_cfg = getattr(self.config.data, 'sliding_window', {})
        if not sw_cfg or not sw_cfg.get('enabled', False):
            return
        window_len = int(sw_cfg.get('length', 5))
        # Build per-basket aggregates using user histories and timestamps
        num_baskets_total = self.statistics['n_baskets']
        # Initialize feature buffers
        num_baskets_feat = torch.zeros(num_baskets_total, dtype=torch.float32)
        num_unique_items_feat = torch.zeros(num_baskets_total, dtype=torch.float32)
        avg_items_per_basket_feat = torch.zeros(num_baskets_total, dtype=torch.float32)
        time_since_last_feat = torch.zeros(num_baskets_total, dtype=torch.float32)
        median_time_gap_feat = torch.zeros(num_baskets_total, dtype=torch.float32)

        for user_id, basket_ids in self.train_dataset.train_u2b.items():
            for idx, b_id in enumerate(basket_ids):
                # Determine window (exclude current b_id to avoid leakage)
                start_idx = max(0, idx - window_len)
                window_baskets = basket_ids[start_idx:idx]
                if not window_baskets:
                    continue

                # Compute aggregates
                num_baskets_feat[b_id] = len(window_baskets)
                # Items in window
                items_in_window = []
                for wb in window_baskets:
                    items_in_window.extend(self.train_dataset.train_b2i.get(wb, []))
                if items_in_window:
                    num_unique_items_feat[b_id] = float(len(set(items_in_window)))
                    avg_items_per_basket_feat[b_id] = float(len(items_in_window)) / len(window_baskets)
                # Time features
                current_time = float(self.basket_times[b_id])
                times = [float(self.basket_times[wb]) for wb in window_baskets]
                times.sort()
                if times:
                    time_since_last_feat[b_id] = float(current_time - times[-1])
                    if len(times) >= 2:
                        gaps = [t2 - t1 for t1, t2 in zip(times[:-1], times[1:])]
                        gaps.sort()
                        m_idx = len(gaps) // 2
                        median_time_gap_feat[b_id] = float(gaps[m_idx])

        # Stack into tensor [n_baskets, num_features]
        self.window_features = torch.stack([
            num_baskets_feat,
            num_unique_items_feat,
            avg_items_per_basket_feat,
            time_since_last_feat,
            median_time_gap_feat
        ], dim=1)
        logger.info(f"Prepared temporal sliding-window aggregates: {self.window_features.shape}")
    
    def get_data_config(self) -> Dict[str, Any]:
        """Get the MITGNN data configuration plus the TGN inputs."""
        config = super().get_data_config()
        config['basket_times'] = self.basket_times
        config['window_features'] = self.window_features
        return config
