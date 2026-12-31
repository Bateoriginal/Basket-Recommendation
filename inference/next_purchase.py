"""
Next-purchase recommendations from a trained checkpoint.

Three methods share one interface so the model can be compared with simple baselines:

- "model":   scores from the trained MITGNN / GRNN / TGN / GraphSAGE model
- "history": the customer's own most frequently bought items, then popular items
- "popular": the items found in the most training baskets

Customer history always means the *training* baskets. Held-out test baskets are only
used as the answers in `evaluate`. Items bought before stay eligible unless
`include_repeats=False`, because repeat purchases are normal in grocery data.
"""

import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

from data.base_data import is_validation_user
from utils.config import Config


logger = logging.getLogger(__name__)

METHODS = ("model", "history", "popular")


def _load_checkpoint(path, device) -> Dict[str, Any]:
    """Load a checkpoint without allowing arbitrary code to run from the file."""
    if hasattr(torch.serialization, "safe_globals"):
        # Older checkpoints store `best_metric` as a NumPy scalar.
        numpy_core = getattr(np, "_core", None) or np.core
        allowed = [numpy_core.multiarray.scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]
        with torch.serialization.safe_globals(allowed):
            return torch.load(path, map_location=device, weights_only=True)
    return torch.load(path, map_location=device, weights_only=True)


class NextPurchasePredictor:
    """Recommend the items a customer is most likely to buy next."""

    # Customers averaged to build the profile used for new customers.
    MAX_PROFILE_USERS = 2000

    def __init__(self, model: torch.nn.Module, data_module, device="cpu", seed: int = 123):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.seed = seed

        dataset = data_module.train_dataset
        self.n_items = dataset.n_items
        self.user_baskets = {u: b for u, b in dataset.train_u2b.items() if b}
        self.basket_items = dataset.train_b2i
        self.test_baskets = data_module.test_dataset.test_u2b
        self.test_items = data_module.test_dataset.test_set
        self.item_names = self._load_item_names(Path(data_module.data_path))

        # Number of baskets containing each item; repeated lines in a basket count once.
        self.popularity = np.zeros(self.n_items)
        for items in self.basket_items.values():
            self.popularity[list(set(items))] += 1

        self._new_customer_scores: Optional[np.ndarray] = None

    @classmethod
    def from_checkpoint(cls, config: Config, data_module, checkpoint_path, device="cpu"):
        """Load a checkpoint written by UnifiedTrainer. `data_module` must be set up."""
        from models import GraphSAGEModel, GRNNModel, MITGNNModel, TGNModel

        model_classes = {
            "mitgnn": MITGNNModel, "grnn": GRNNModel, "tgn": TGNModel, "graphsage": GraphSAGEModel
        }
        if config.data.within_basket:
            raise ValueError("Next-purchase inference needs a config with data.within_basket: false")

        checkpoint = _load_checkpoint(checkpoint_path, device)
        variant = config.model.variant.lower()
        trained = checkpoint.get("config", {}).get("model", {}).get("variant", variant).lower()
        if trained != variant:
            raise ValueError(f"Checkpoint was trained as '{trained}' but the config says '{variant}'")

        data_config = data_module.get_data_config()
        model = model_classes[variant](config, data_config)
        try:
            model.load_state_dict(checkpoint["model_state_dict"])
        except RuntimeError as e:
            raise ValueError(
                "Checkpoint does not match this config and dataset. Use the same config and data "
                f"files it was trained with. Details: {e}"
            ) from e
        logger.info(f"Loaded {variant.upper()} checkpoint: {checkpoint_path}")
        return cls(model, data_module, device, seed=config.system.seed)

    @staticmethod
    def _load_item_names(data_dir: Path) -> Dict[int, str]:
        """Read item_index_mapping.txt (tab-separated, with a header) if it exists."""
        path = data_dir / "item_index_mapping.txt"
        if not path.exists():
            logger.warning(f"No item names found at {path}; showing item IDs only")
            return {}
        names = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                key, _, name = line.rstrip("\n").partition("\t")
                if key.isdigit():
                    names[int(key)] = name
        return names

    def _purchase_counts(self, user_id: int) -> Counter:
        """Number of the customer's training baskets that contain each item."""
        return Counter(
            item for b in self.user_baskets.get(user_id, []) for item in set(self.basket_items.get(b, []))
        )

    @torch.no_grad()
    def _model_scores(self, user_ids: Sequence[int], batch_size: int = 512) -> np.ndarray:
        """Score every item for known customers. Returns [n_customers, n_items]."""
        # The next basket does not exist yet, so the latest known basket is the context.
        baskets = [self.user_baskets[u][-1] for u in user_ids]
        devices = [self.device] if self.device.type == "cuda" else []
        chunks = []
        for i in range(0, len(user_ids), batch_size):
            # GRNN adds random noise when scoring; a fixed seed keeps results repeatable.
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(self.seed)
                chunks.append(self.model.get_all_item_scores(
                    torch.tensor(user_ids[i:i + batch_size], dtype=torch.long, device=self.device),
                    torch.tensor(baskets[i:i + batch_size], dtype=torch.long, device=self.device),
                ).cpu().numpy())
        return np.concatenate(chunks)

    def scores(self, user_id: Optional[int], method: str = "model") -> np.ndarray:
        """Score every item for one customer. Unknown or None means a new customer."""
        if method not in METHODS:
            raise ValueError(f"Unknown method '{method}'. Choose from {METHODS}")
        if method == "popular":
            return self.popularity
        if method == "history":
            # Popularity is scaled below 1, so it only breaks ties and fills remaining places.
            scores = self.popularity / (self.popularity.max() + 1.0)
            for item, count in self._purchase_counts(user_id).items():
                scores[item] += count
            return scores
        if user_id in self.user_baskets:
            return self._model_scores([user_id])[0]
        if self._new_customer_scores is None:
            users = sorted(self.user_baskets)
            step = max(1, -(-len(users) // self.MAX_PROFILE_USERS))
            self._new_customer_scores = self._model_scores(users[::step]).mean(axis=0)
        return self._new_customer_scores

    def recommend(
        self,
        user_id: Optional[int],
        k: int = 10,
        cart: Iterable[int] = (),
        include_repeats: bool = True,
        method: str = "model",
    ) -> List[Dict[str, Any]]:
        """
        Return the top `k` items for a customer, best first.

        Args:
            user_id: Customer index from the training data. None or an unknown ID is
                treated as a new customer (average of existing customers).
            k: Number of items to return.
            cart: Item IDs already in the cart. They are left out of the results but do
                not change the scores of other items.
            include_repeats: Whether items bought before can be recommended.
            method: One of METHODS.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        cart = set(cart)
        unknown = sorted(i for i in cart if not 0 <= i < self.n_items)
        if unknown:
            raise ValueError(f"Unknown item IDs in cart: {unknown}")

        scores = self.scores(user_id, method)
        bought = self._purchase_counts(user_id)
        excluded = cart if include_repeats else cart | set(bought)
        ranked = [int(i) for i in np.argsort(-scores, kind="stable") if int(i) not in excluded][:k]
        return [
            {
                "rank": rank,
                "item_id": item,
                "item_name": self.item_names.get(item, f"Item {item}"),
                "score": float(scores[item]),
                "times_bought": bought.get(item, 0),
            }
            for rank, item in enumerate(ranked, 1)
        ]

    def evaluate(self, ks: Sequence[int] = (10, 20), max_users: Optional[int] = None) -> Dict[str, Any]:
        """
        Compare all methods on the test customers' held-out baskets, counting repeat
        purchases as correct. Validation customers are left out: they picked the model.

        Metrics are averaged over customers. `model_vs_baselines` holds the model's recall
        minus each baseline's, with a 95% bootstrap interval. If that interval includes 0,
        the data does not show a clear difference.
        """
        rng = np.random.default_rng(self.seed)
        truth = {}
        for user, baskets in self.test_baskets.items():
            baskets = baskets if isinstance(baskets, list) else [baskets]
            items = {i for b in baskets for i in self.test_items.get(b, [])}
            if items and user in self.user_baskets and not is_validation_user(user):
                truth[user] = items
        users = sorted(truth)
        if max_users and len(users) > max_users:
            users = sorted(rng.choice(users, max_users, replace=False).tolist())
        if not users:
            raise ValueError("No customers have both training and test baskets")

        ks = sorted({min(k, self.n_items) for k in ks})
        hits = {m: np.zeros((len(users), len(ks))) for m in METHODS}
        batch = 512
        for start in range(0, len(users), batch):
            chunk = users[start:start + batch]
            model_scores = self._model_scores(chunk)
            for offset, user in enumerate(chunk):
                for method in METHODS:
                    s = model_scores[offset] if method == "model" else self.scores(user, method)
                    found = np.isin(np.argsort(-s, kind="stable")[:ks[-1]], list(truth[user]))
                    hits[method][start + offset] = [found[:k].sum() for k in ks]

        sizes = np.array([len(truth[u]) for u in users])
        recall = {m: hits[m] / sizes[:, None] for m in METHODS}
        metrics = {
            m: {
                k: {
                    "recall": float(recall[m][:, j].mean()),
                    "precision": float(hits[m][:, j].mean() / k),
                    "hit_rate": float((hits[m][:, j] > 0).mean()),
                }
                for j, k in enumerate(ks)
            }
            for m in METHODS
        }

        comparison = {}
        for baseline in METHODS[1:]:
            diff = recall["model"] - recall[baseline]
            boot = np.stack([diff[rng.integers(0, len(users), len(users))].mean(axis=0) for _ in range(1000)])
            low, high = np.percentile(boot, [2.5, 97.5], axis=0)
            comparison[baseline] = {
                k: {"recall_diff": float(diff[:, j].mean()), "ci_low": float(low[j]), "ci_high": float(high[j])}
                for j, k in enumerate(ks)
            }
        return {"n_customers": len(users), "metrics": metrics, "model_vs_baselines": comparison}
