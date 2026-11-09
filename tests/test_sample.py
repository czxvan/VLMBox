import pytest
import torch
from PIL import Image

from vlmbox.sample import Sample


def test_sample_requires_pil_host_image() -> None:
    with pytest.raises(TypeError, match="PIL.Image.Image"):
        Sample(image=torch.zeros(3, 4, 4), prompt="Describe the image.")

    sample = Sample(
        image=Image.new("RGB", (8, 6), "white"),
        prompt="Describe the image.",
        image_instruction="Execute the instruction in the image.",
    )
    assert sample.image.size == (8, 6)
