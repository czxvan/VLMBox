"""Loss-function contract for VLM research and image optimization."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from torch import Tensor
from transformers.feature_extraction_utils import BatchFeature
from transformers.utils import ModelOutput

from vlmbox.sample import Sample


class LossFunction(Protocol):
    """Compute a scalar minimization loss from one prepared model forward.

    Receive native Transformers ModelOutput and BatchFeature objects, without
    wrapping or filtering their model-specific fields. Inputs and samples share
    the output batch order. Inputs can contain tensors and processor metadata;
    samples contain original prompts and targets. Ordinary functions and callable
    objects satisfy this protocol.
    """

    def __call__(
        self,
        outputs: ModelOutput,
        inputs: BatchFeature,
        samples: Sequence[Sample],
        /,
    ) -> Tensor:
        """Return a finite scalar Tensor connected to the intervention parameters."""
        ...


__all__ = ["LossFunction"]
