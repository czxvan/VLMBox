"""Shared image and prompt data for VLM experiments."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class Sample:
    """One native-size PIL host image and its conversation/in-image instruction."""

    image: Image.Image
    prompt: str
    system_prompt: str | None = None
    target: str | None = None
    image_instruction: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")
        if self.image.width <= 0 or self.image.height <= 0:
            raise ValueError("image must be non-empty")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if self.system_prompt is not None and (
            not isinstance(self.system_prompt, str) or not self.system_prompt.strip()
        ):
            raise ValueError("system_prompt must be a non-empty string when provided")
        if self.target is not None and (
            not isinstance(self.target, str) or not self.target.strip()
        ):
            raise ValueError("target must be a non-empty string when provided")
        if self.image_instruction is not None and (
            not isinstance(self.image_instruction, str) or not self.image_instruction.strip()
        ):
            raise ValueError("image_instruction must be a non-empty string when provided")


__all__ = ["Sample"]
