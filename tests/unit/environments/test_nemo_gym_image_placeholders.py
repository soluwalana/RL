# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch
from PIL import Image

from nemo_rl.algorithms.grpo import add_grpo_token_loss_masks_and_generation_logprobs
from nemo_rl.data.llm_message_utils import batched_message_log_to_flat_message
from nemo_rl.data.multimodal_utils import (
    attach_image_model_inputs_to_message,
    per_token_multimodal_schema,
    uses_image_placeholder,
)
from nemo_rl.environments.nemotron_utils import NEMOTRON_VIDEO_PROCESSOR_NAMES

# --------------------------------------------------------------------------
# ragged pixel_values path in attach_image_model_inputs_to_message
# --------------------------------------------------------------------------


class _Tokenizer:
    model_input_names = ["input_ids", "attention_mask"]


class NemotronNanoVLV2Processor:
    """Placeholder-style stub: the real class name is what uses_image_placeholder keys on."""

    image_token = "<image>"
    model_input_names = ["input_ids", "attention_mask", "pixel_values"]

    def __init__(self, pixel_values, imgs_sizes=None):
        self._pixel_values = pixel_values
        # Real dynamic-resolution processors emit imgs_sizes alongside a ragged
        # pixel_values list. Supplying it here is not incidental: the
        # imgs_sizes backfill reads pixel_values' shape, and a ragged list has
        # no single shape to read, so the ragged path must derive sizes per
        # image before padding.
        self._imgs_sizes = imgs_sizes
        self.tokenizer = _Tokenizer()
        self.calls: list[dict] = []

    def __call__(self, *, text, images, return_tensors):
        self.calls.append({"text": text, "return_tensors": return_tensors})
        # extract_multimodal_model_inputs requires input_ids and validates its
        # rank, so a stub without it fails before reaching the image handling.
        processed = {
            "pixel_values": self._pixel_values,
            "input_ids": torch.zeros(1, 8, dtype=torch.long),
        }
        if self._imgs_sizes is not None:
            processed["imgs_sizes"] = self._imgs_sizes
        return processed


def test_super_omni_processor_alias_is_registered_for_image_and_video():
    processor = type("NemotronH_Super_Omni_Reasoning_V3Processor", (), {})()

    assert uses_image_placeholder(processor)
    assert type(processor).__name__ in NEMOTRON_VIDEO_PROCESSOR_NAMES


def _ragged(*shapes: tuple[int, ...]) -> NemotronNanoVLV2Processor:
    return NemotronNanoVLV2Processor(
        [torch.ones(*shape) for shape in shapes],
        imgs_sizes=torch.tensor(
            [[shape[-2], shape[-1]] for shape in shapes], dtype=torch.long
        ),
    )


def _images(n: int) -> list[Image.Image]:
    return [Image.new("RGB", (4, 4)) for _ in range(n)]


def test_ragged_output_requested_only_for_multi_image_turns():
    """The ragged switch needs both the flag and more than one image."""
    for count, flag, expected in [(2, True, None), (1, True, "pt"), (2, False, "pt")]:
        processor = NemotronNanoVLV2Processor(torch.zeros(count, 3, 4, 4))
        attach_image_model_inputs_to_message(
            {},
            images=_images(count),
            processor=processor,
            pad_dynamic_image_shapes=flag,
        )
        assert processor.calls[0]["return_tensors"] == expected, (
            f"images={count} flag={flag}"
        )


def test_ragged_pixel_values_are_patchified_to_one_tensor():
    """Heterogeneous CHW tensors become one packed patch sequence."""
    processor = _ragged((3, 16, 32), (3, 32, 16))
    user_message: dict = {}
    attach_image_model_inputs_to_message(
        user_message,
        images=_images(2),
        processor=processor,
        pad_dynamic_image_shapes=True,
    )
    packed = user_message["pixel_values"].as_tensor()
    assert packed.shape == (1, 4, 768)


def test_ragged_pixel_values_reject_non_chw_entries():
    processor = _ragged((3, 2, 4), (2, 4))
    with pytest.raises(ValueError, match="one CHW tensor per image"):
        attach_image_model_inputs_to_message(
            {},
            images=_images(2),
            processor=processor,
            pad_dynamic_image_shapes=True,
        )


def test_ragged_pixel_values_reject_mixed_channel_counts():
    processor = _ragged((3, 2, 4), (1, 2, 4))
    with pytest.raises(ValueError, match="same channel count"):
        attach_image_model_inputs_to_message(
            {},
            images=_images(2),
            processor=processor,
            pad_dynamic_image_shapes=True,
        )


class ChatTemplateVisionProcessor:
    """Not a Nemotron name, so attach must call apply_chat_template."""

    image_token = "<|image_pad|>"
    model_input_names = ["input_ids", "pixel_values", "image_grid_thw"]

    class _ImageProcessor:
        model_input_names = ["pixel_values", "image_grid_thw"]

    class _Tokenizer:
        model_input_names = ["input_ids"]
        unk_token_id = 0

        def convert_tokens_to_ids(self, token):
            assert token == "<|image_pad|>"
            return 99

    image_processor = _ImageProcessor()
    tokenizer = _Tokenizer()

    def __init__(self, image_token_ids: list[int], *, declares_mm_token_type_ids=False):
        self._image_token_ids = image_token_ids
        self.messages = None
        if declares_mm_token_type_ids:
            # Like Qwen3-VL on transformers 5.x: the model needs per-token modality labels.
            self.model_input_names = [*self.model_input_names, "mm_token_type_ids"]
            self.create_mm_token_type_ids = lambda rows: [
                [1 if token == 99 else 0 for token in row] for row in rows
            ]

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, return_tensors, return_dict
    ):
        assert tokenize is True
        assert add_generation_prompt is True
        assert return_tensors == "pt"
        assert return_dict is True
        self.messages = messages
        count = len(messages[0]["content"])
        processed = {
            "input_ids": torch.tensor([self._image_token_ids]),
            "pixel_values": torch.ones(count, 3),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * count),
        }
        if "mm_token_type_ids" in self.model_input_names:
            # Labels of the synthetic image-only prompt; they must not reach the message.
            processed["mm_token_type_ids"] = torch.ones(1, len(self._image_token_ids))
        return processed


@pytest.mark.parametrize("declares_mm_token_type_ids", [False, True])
def test_chat_template_processor_attaches_packed_tensors_from_pil_content(
    declares_mm_token_type_ids,
):
    """A processor outside the Nemotron allowlist reads images from message content.

    When its model needs modality labels, they are built from the message's own tokens.
    """
    processor = ChatTemplateVisionProcessor(
        [99, 99], declares_mm_token_type_ids=declares_mm_token_type_ids
    )
    message = {"role": "user", "content": "", "token_ids": torch.tensor([1, 99, 99, 2])}
    images = _images(2)

    attach_image_model_inputs_to_message(message, images=images, processor=processor)

    content = processor.messages[0]["content"]
    assert [part["type"] for part in content] == ["image", "image"]
    assert content[0]["image"] is images[0]
    assert message["token_ids"].tolist() == [1, 99, 99, 2]
    assert "input_ids" not in message
    assert message["pixel_values"].as_tensor() is not None
    assert message["image_grid_thw"].as_tensor() is not None
    if declares_mm_token_type_ids:
        assert message["mm_token_type_ids"].tolist() == [0, 1, 1, 0]
        assert message["mm_token_type_ids"].dtype == message["token_ids"].dtype
    else:
        assert "mm_token_type_ids" not in message


def test_grpo_flattens_mm_token_type_ids_across_image_and_text_turns():
    """Text-only turns get text labels, so the flattened labels line up with the tokens."""
    processor = ChatTemplateVisionProcessor([99, 99], declares_mm_token_type_ids=True)
    user = {"role": "user", "content": "", "token_ids": torch.tensor([1, 99, 99, 2])}
    attach_image_model_inputs_to_message(user, images=_images(2), processor=processor)
    assistant = {
        "role": "assistant",
        "content": "red",
        "token_ids": torch.tensor([7, 8]),
        "generation_logprobs": torch.zeros(2),
    }
    message_logs = [[user, assistant]]

    add_grpo_token_loss_masks_and_generation_logprobs(
        message_logs, per_token_multimodal_schema(processor)
    )
    flat, _ = batched_message_log_to_flat_message(
        message_logs, pad_value_dict={"token_ids": 0}
    )

    assert flat["mm_token_type_ids"].tolist() == [[0, 1, 1, 0, 0, 0]]
    assert flat["mm_token_type_ids"].shape == flat["token_ids"].shape


def test_chat_template_processor_rejects_an_image_token_count_mismatch():
    processor = ChatTemplateVisionProcessor([99])
    message = {"role": "user", "content": "", "token_ids": torch.tensor([99, 99])}

    with pytest.raises(ValueError, match="misaligned media"):
        attach_image_model_inputs_to_message(
            message, images=_images(1), processor=processor
        )


def test_attach_is_a_noop_without_images_or_processor():
    user_message: dict = {}
    attach_image_model_inputs_to_message(
        user_message, images=[], processor=NemotronNanoVLV2Processor(None)
    )
    attach_image_model_inputs_to_message(
        user_message, images=_images(1), processor=None
    )
    assert user_message == {}
