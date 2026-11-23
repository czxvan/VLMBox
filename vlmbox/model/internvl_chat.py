"""Compatibility support for legacy remote-code InternVLChat checkpoints."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from torchvision.transforms.functional import pil_to_tensor

_IMAGE_MEAN = (0.485, 0.456, 0.406)
_IMAGE_STD = (0.229, 0.224, 0.225)
_IMG_START_TOKEN = "<img>"
_IMG_END_TOKEN = "</img>"
_IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"


def _target_ratio(
    width: int,
    height: int,
    *,
    min_num: int,
    max_num: int,
    image_size: int,
) -> tuple[int, int]:
    aspect_ratio = width / height
    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda ratio: ratio[0] * ratio[1],
    )
    best_ratio = (1, 1)
    best_difference = float("inf")
    area = width * height
    for ratio in target_ratios:
        difference = abs(aspect_ratio - ratio[0] / ratio[1])
        if difference < best_difference:
            best_difference = difference
            best_ratio = ratio
        elif difference == best_difference:
            target_area = image_size * image_size * ratio[0] * ratio[1]
            if area > 0.5 * target_area:
                best_ratio = ratio
    return best_ratio


def _normalize_patches(patches: Tensor) -> Tensor:
    mean = patches.new_tensor(_IMAGE_MEAN).view(1, 3, 1, 1)
    std = patches.new_tensor(_IMAGE_STD).view(1, 3, 1, 1)
    return (patches - mean) / std


def _tensor_patches(
    image: Tensor,
    *,
    image_size: int,
    min_num: int,
    max_num: int,
    use_thumbnail: bool,
) -> Tensor:
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("InternVL tensor images must have shape [3, height, width]")
    width = int(image.shape[-1])
    height = int(image.shape[-2])
    columns, rows = _target_ratio(
        width,
        height,
        min_num=min_num,
        max_num=max_num,
        image_size=image_size,
    )
    resized = F.interpolate(
        image.unsqueeze(0),
        size=(rows * image_size, columns * image_size),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )[0]
    patches = [
        resized[
            :,
            row * image_size : (row + 1) * image_size,
            column * image_size : (column + 1) * image_size,
        ]
        for row in range(rows)
        for column in range(columns)
    ]
    if use_thumbnail and len(patches) != 1:
        thumbnail = F.interpolate(
            image.unsqueeze(0),
            size=(image_size, image_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )[0]
        patches.append(thumbnail)
    return _normalize_patches(torch.stack(patches))


def _pil_patches(
    image: Image.Image,
    *,
    image_size: int,
    min_num: int,
    max_num: int,
    use_thumbnail: bool,
) -> Tensor:
    image = image.convert("RGB")
    width, height = image.size
    columns, rows = _target_ratio(
        width,
        height,
        min_num=min_num,
        max_num=max_num,
        image_size=image_size,
    )
    resized = image.resize((columns * image_size, rows * image_size))
    patches = []
    for row in range(rows):
        for column in range(columns):
            box = (
                column * image_size,
                row * image_size,
                (column + 1) * image_size,
                (row + 1) * image_size,
            )
            patches.append(resized.crop(box))
    if use_thumbnail and len(patches) != 1:
        patches.append(image.resize((image_size, image_size)))
    tensors = torch.stack(
        [pil_to_tensor(patch).to(dtype=torch.float32).div_(255.0) for patch in patches]
    )
    return _normalize_patches(tensors)


def _conversation_batch(messages: Any) -> list[Sequence[Mapping[str, Any]]]:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or not messages:
        raise ValueError("messages must be a non-empty conversation or batch of conversations")
    first = messages[0]
    if isinstance(first, Mapping):
        return [messages]
    return list(messages)


class InternVLChatProcessor:
    """Processor-shaped adapter for legacy InternVLChat model/tokenizer pairs."""

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "left"
        config = model.config
        self.image_size = int(config.force_image_size or config.vision_config.image_size)
        self.min_num = int(getattr(config, "min_dynamic_patch", 1))
        self.max_num = int(getattr(config, "max_dynamic_patch", 12))
        self.use_thumbnail = bool(getattr(config, "use_thumbnail", True))
        self.num_image_token = int(model.num_image_token)
        module = importlib.import_module(type(model).__module__)
        self._get_conv_template = module.get_conv_template
        self.img_context_token_id = tokenizer.convert_tokens_to_ids(_IMG_CONTEXT_TOKEN)
        template = self._get_conv_template(model.template)
        self.eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())
        model.img_context_token_id = self.img_context_token_id

    def _patches(self, image: Image.Image | Tensor) -> Tensor:
        if isinstance(image, Tensor):
            patches = _tensor_patches(
                image,
                image_size=self.image_size,
                min_num=self.min_num,
                max_num=self.max_num,
                use_thumbnail=self.use_thumbnail,
            )
        elif isinstance(image, Image.Image):
            patches = _pil_patches(
                image,
                image_size=self.image_size,
                min_num=self.min_num,
                max_num=self.max_num,
                use_thumbnail=self.use_thumbnail,
            )
        else:
            raise TypeError("InternVL image content must be a PIL image or torch.Tensor")
        dtype = next(self.model.parameters()).dtype
        return patches.to(dtype=dtype)

    @staticmethod
    def _content_text(content: Any) -> tuple[str, list[Image.Image | Tensor]]:
        if isinstance(content, str):
            return content, []
        if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
            raise TypeError("message content must be text or a sequence of content parts")
        text_parts: list[str] = []
        images: list[Image.Image | Tensor] = []
        for part in content:
            if not isinstance(part, Mapping):
                raise TypeError("message content parts must be mappings")
            part_type = part.get("type")
            if part_type == "image":
                image = part.get("image")
                if not isinstance(image, (Image.Image, Tensor)):
                    raise TypeError("InternVL image content must be a PIL image or torch.Tensor")
                images.append(image)
                text_parts.append("<image>")
            elif part_type == "text":
                text_parts.append(str(part.get("text", "")))
        return "\n".join(part for part in text_parts if part), images

    def _query(
        self,
        conversation: Sequence[Mapping[str, Any]],
        patch_counts: list[int],
        *,
        add_generation_prompt: bool,
    ) -> str:
        template = self._get_conv_template(self.model.template)
        template.system_message = self.model.system_message
        image_index = 0
        for message in conversation:
            role = message.get("role")
            text, images = self._content_text(message.get("content"))
            if role == "system":
                template.system_message = text
                continue
            if role == "user":
                template_role = template.roles[0]
            elif role == "assistant":
                template_role = template.roles[1]
            else:
                raise ValueError(f"unsupported InternVL chat role: {role!r}")
            for _ in images:
                count = patch_counts[image_index]
                image_index += 1
                image_tokens = (
                    _IMG_START_TOKEN
                    + _IMG_CONTEXT_TOKEN * self.num_image_token * count
                    + _IMG_END_TOKEN
                )
                text = text.replace("<image>", image_tokens, 1)
            template.append_message(template_role, text)
        if add_generation_prompt and (
            not conversation or conversation[-1].get("role") != "assistant"
        ):
            template.append_message(template.roles[1], None)
        return template.get_prompt()

    def apply_chat_template(
        self,
        messages: Any,
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
        return_tensors: str,
        processor_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise ValueError(f"unsupported InternVL chat-template options: {unsupported}")
        if not tokenize or not return_dict or return_tensors != "pt":
            raise ValueError(
                "legacy InternVL preparation requires tokenize=True, return_dict=True, "
                "return_tensors='pt'"
            )
        conversations = _conversation_batch(messages)
        all_patches: list[Tensor] = []
        patch_counts_by_conversation: list[list[int]] = []
        for conversation in conversations:
            counts: list[int] = []
            for message in conversation:
                _text, images = self._content_text(message.get("content"))
                for image in images:
                    patches = self._patches(image)
                    counts.append(int(patches.shape[0]))
                    all_patches.append(patches)
            patch_counts_by_conversation.append(counts)

        queries = [
            self._query(
                conversation,
                counts,
                add_generation_prompt=add_generation_prompt,
            )
            for conversation, counts in zip(
                conversations, patch_counts_by_conversation, strict=True
            )
        ]
        options = dict(processor_kwargs or {})
        padding = bool(options.pop("padding", True))
        options.pop("do_rescale", None)
        if options:
            unsupported = ", ".join(sorted(options))
            raise ValueError(f"unsupported InternVL processor options: {unsupported}")
        inputs = self.tokenizer(queries, return_tensors="pt", padding=padding)
        if all_patches:
            pixel_values = torch.cat(all_patches, dim=0)
            inputs["pixel_values"] = pixel_values
            inputs["image_flags"] = torch.ones(
                pixel_values.shape[0], 1, dtype=torch.long
            )
        return inputs

    def batch_decode(self, token_ids: Any, *, skip_special_tokens: bool = True) -> list[str]:
        texts = self.tokenizer.batch_decode(
            token_ids, skip_special_tokens=skip_special_tokens
        )
        return [text.strip() for text in texts]


def _vision_embeddings(model: Any, inputs: Mapping[str, Any]) -> Tensor:
    input_ids = inputs["input_ids"]
    input_embeds = model.language_model.get_input_embeddings()(input_ids).clone()
    pixel_values = inputs.get("pixel_values")
    if pixel_values is None:
        return input_embeds

    vit_embeds = model.extract_feature(pixel_values)
    image_flags = inputs.get("image_flags")
    if image_flags is not None:
        mask = image_flags.squeeze(-1).to(device=vit_embeds.device) == 1
        vit_embeds = vit_embeds[mask]
    batch, sequence_length, hidden_size = input_embeds.shape
    flat_embeds = input_embeds.reshape(batch * sequence_length, hidden_size)
    selected = input_ids.reshape(batch * sequence_length) == model.img_context_token_id
    visual = vit_embeds.reshape(-1, hidden_size).to(flat_embeds)
    if int(selected.sum().item()) != int(visual.shape[0]):
        raise RuntimeError(
            "InternVL image-token count does not match extracted visual features: "
            f"{int(selected.sum().item())} != {int(visual.shape[0])}"
        )
    flat_embeds[selected] = flat_embeds[selected] * 0.0 + visual
    return flat_embeds.reshape(batch, sequence_length, hidden_size)


def internvl_chat_forward(
    model: Any,
    inputs: Mapping[str, Any],
    **forward_kwargs: Any,
) -> Any:
    inputs_embeds = _vision_embeddings(model, inputs)
    kwargs = dict(forward_kwargs)
    kwargs.setdefault("return_dict", True)
    return model.language_model(
        inputs_embeds=inputs_embeds,
        attention_mask=inputs.get("attention_mask"),
        position_ids=inputs.get("position_ids"),
        labels=kwargs.pop("labels", None),
        **kwargs,
    )


def internvl_chat_generate(
    model: Any,
    processor: InternVLChatProcessor,
    inputs: Mapping[str, Any],
    **generation_kwargs: Any,
) -> Any:
    input_ids = inputs["input_ids"]
    inputs_embeds = _vision_embeddings(model, inputs)
    kwargs = dict(generation_kwargs)
    kwargs.setdefault("eos_token_id", processor.eos_token_id)
    outputs = model.language_model.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=inputs.get("attention_mask"),
        use_cache=True,
        **kwargs,
    )
    if hasattr(outputs, "sequences"):
        outputs.sequences = torch.cat(
            [input_ids.to(outputs.sequences.device), outputs.sequences], dim=1
        )
        return outputs
    return torch.cat([input_ids.to(outputs.device), outputs], dim=1)


def _sdpa_vision_attention(module: Any, hidden_states: Tensor) -> Tensor:
    batch, sequence_length, hidden_size = hidden_states.shape
    qkv = (
        module.qkv(hidden_states)
        .reshape(
            batch,
            sequence_length,
            3,
            module.num_heads,
            hidden_size // module.num_heads,
        )
        .permute(2, 0, 3, 1, 4)
    )
    query, key, value = qkv.unbind(0)
    if module.qk_normalization:
        bsz, heads, tokens, dim = query.shape
        query = (
            module.q_norm(query.transpose(1, 2).flatten(-2, -1))
            .view(bsz, tokens, heads, dim)
            .transpose(1, 2)
        )
        key = (
            module.k_norm(key.transpose(1, 2).flatten(-2, -1))
            .view(bsz, tokens, heads, dim)
            .transpose(1, 2)
        )
    output = F.scaled_dot_product_attention(
        query,
        key,
        value,
        dropout_p=float(module.attn_drop.p) if module.training else 0.0,
        is_causal=False,
        scale=float(module.scale),
    )
    output = output.transpose(1, 2).reshape(batch, sequence_length, hidden_size)
    return module.proj_drop(module.proj(output))


def _enable_sdpa_vision_attention(model: Any) -> int:
    patched = 0
    for module in model.vision_model.modules():
        if type(module).__name__ == "InternAttention" and not module.use_flash_attn:
            module.forward = MethodType(_sdpa_vision_attention, module)
            patched += 1
    return patched


def load_internvl_chat(model_path: str) -> tuple[Any, InternVLChatProcessor]:
    """Load a legacy remote-code InternVLChat checkpoint under Transformers 5.x."""
    from transformers import AutoModel, AutoTokenizer, PreTrainedModel

    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        PreTrainedModel.all_tied_weights_keys = {}

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=False,
        fix_mistral_regex=True,
    )
    model = AutoModel.from_pretrained(
        model_path,
        dtype="auto",
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager",
    )
    _enable_sdpa_vision_attention(model)
    model.language_model.config._attn_implementation = "sdpa"
    model.eval()
    return model, InternVLChatProcessor(model, tokenizer)


__all__ = [
    "_enable_sdpa_vision_attention",
    "InternVLChatProcessor",
    "internvl_chat_forward",
    "internvl_chat_generate",
    "load_internvl_chat",
]
