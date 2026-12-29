# -*- encoding: utf-8 -*-
"""Single import point for the project's required PyTorch dependency."""

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    F = None
    _HAS_TORCH = False
