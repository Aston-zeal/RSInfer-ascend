from importlib import import_module
from pathlib import Path

import pytest
import torch
from frontend.http.api import OpenAICompletionRequest


def test_decode_http_messages_and_prepare_ordered_vision_inputs(monkeypatch):
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).resolve().parents[3]
            / "deploy/packages/qwen4exp/units/models"
        )
    )
    prepare_chat = import_module("qwen4exp.chat_inputs").prepare_chat
    body = dict(
        model="model",
        messages=[
            dict(role="system", content="system text"),
            dict(
                role="user",
                content=[
                    {"type": "image_url", "image_url": {"url": "http://asset/1"}},
                    {"type": "text", "text": "compare"},
                    {"type": "image_url", "image_url": {"url": "http://asset/2"}},
                ],
            ),
        ],
    )
    messages = OpenAICompletionRequest.model_validate(body).model_dump()["messages"]

    class Processor:
        def apply_chat_template(self, chat, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt
            assert chat[0]["content"] == "system text"
            assert [p["type"] for p in chat[1]["content"]] == ["image", "text", "image"]
            return "rendered"

        def __call__(self, text, images, return_tensors):
            assert images == ["first", "second"] and text == ["rendered"]
            return dict(
                input_ids=torch.tensor([[1, 99, 99, 3, 99]]),
                pixel_values=torch.zeros(12, 2),
                image_grid_thw=torch.tensor([[1, 2, 4], [1, 2, 2]]),
            )

    hf = dict(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config={"hidden_size": 3, "hc_count": 2},
        vision_config={"out_hidden_size": 3, "spatial_merge_size": 2},
        image_token_id=99,
    )
    resolve = {"http://asset/1": "first", "http://asset/2": "second"}.__getitem__
    ids, pixels, grid, starts = prepare_chat(hf, messages, Processor(), resolve)
    assert (
        starts == [1, 4]
        and pixels.shape == (12, 2)
        and ids.shape == (5,)
        and grid.shape == (2, 3)
    )
    boundaries = import_module("qwen4exp.unit").Boundaries(None, None)
    positions, following = boundaries.prompt_positions(hf, ids, grid, starts)
    assert positions.shape == (3, 5) and following == 5
    with pytest.raises(KeyError):
        prepare_chat(hf, messages, Processor(), {}.__getitem__)
