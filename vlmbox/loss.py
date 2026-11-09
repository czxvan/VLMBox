"""Loss-function contract for VLM research and image optimization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from torch import Tensor

from vlmbox.sample import Sample


class LossFunction(Protocol):
    """Compute a scalar minimization loss from one prepared model forward.

    Inputs and samples share the output batch order. Inputs contain processed
    tensors such as token IDs and attention masks; samples contain original
    prompts and targets. Functions and callable objects satisfy this protocol.
    """

    def __call__(
        self,
        outputs: Any,
        inputs: Mapping[str, Any],
        samples: Sequence[Sample],
        /,
    ) -> Tensor:
        """Return a finite scalar Tensor connected to the intervention parameters."""
        ...


__all__ = ["LossFunction"]
