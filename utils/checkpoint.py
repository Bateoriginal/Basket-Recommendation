"""Safe checkpoint loading."""

from typing import Any, Dict

import numpy as np
import torch


def load_checkpoint(path, device) -> Dict[str, Any]:
    """Load a checkpoint without allowing arbitrary code to run from the file."""
    if hasattr(torch.serialization, "safe_globals"):
        # Older checkpoints store `best_metric` as a NumPy scalar.
        numpy_core = getattr(np, "_core", None) or np.core
        allowed = [numpy_core.multiarray.scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]
        with torch.serialization.safe_globals(allowed):
            return torch.load(path, map_location=device, weights_only=True)
    return torch.load(path, map_location=device, weights_only=True)
