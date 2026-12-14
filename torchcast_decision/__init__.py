# Copyright 2026 Torchcast AI. Licensed under the Apache License, Version 2.0 (see LICENSE in this folder).
"""Torchcast Decision: typed decisions (choice, noul, score) with calibrated probabilities from one forward pass."""
from . import _pin_triton  # noqa: F401  (deterministic Triton kernel selection; must run before fla is imported)
from .model import TorchcastDecision

__all__ = ["TorchcastDecision"]
