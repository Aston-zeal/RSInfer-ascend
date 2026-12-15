"""OpenAI multimodal parsing, wire serialization and scheduler/worker forwarding."""

from __future__ import annotations

import base64
import io
from array import array
from typing import Any, cast

import pytest
import torch
import msgspec
from PIL import Image

from core.contracts.columns import Column
from core.contracts.multimodal import VisionRequest
from core.contracts.records import STEP_PLAN, BatchPlan
from core.contracts.requests import NewRequest, Requests
from core.ipc.records import RecordBuilder, decode_record, encode_record, read_sections
from core.plan.unit import EagerPlan
from core.sched.loop import Scheduler, Settings, _Step
from executors.pytorch.unit import check_plan
from frontend.http.api import OpenAICompletionRequest
from frontend.http.images import ImageLimits, resolve_image
from frontend.tokenizer.unit import prepare_vision


def _hf() -> dict[str, Any]:
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": {"hidden_size": 3, "hc_count": 2},
        "vision_config": {"out_hidden_size": 3, "spatial_merge_size": 2},
        "image_token_id": 99,
    }


def _messages():
    body = {
        "model": "model",
        "messages": [
            {"role": "system", "content": "system text"},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://asset/1"}},
                {"type": "text", "text": "compare"},
                {"type": "image_url", "image_url": {"url": "http://asset/2"}},
            ]},
        ],
    }
    return OpenAICompletionRequest.model_validate(body).model_dump()["messages"]


class Processor:
    def apply_chat_template(self, chat, tokenize, add_generation_prompt, **kwargs):
        assert not tokenize and add_generation_prompt
        assert [p["type"] for p in chat[1]["content"]] == ["image", "text", "image"]
        return "rendered"

    def __call__(self, text, images, return_tensors):
        assert images == ["first", "second"] and text == ["rendered"]
        return {
            "input_ids": torch.tensor([[1, 99, 99, 3, 99]]),
            "pixel_values": torch.arange(24, dtype=torch.float32).reshape(12, 2),
            "image_grid_thw": torch.tensor([[1, 2, 4], [1, 2, 2]]),
        }


def test_openai_grid_placeholder_and_msgspec_round_trip():
    ids, images = prepare_vision(_hf(), _messages(), Processor(), {"http://asset/1": "first", "http://asset/2": "second"}.__getitem__)
    assert ids == [1, 99, 99, 3, 99]
    assert [image.start for image in images] == [1, 4]
    assert [image.shape for image in images] == [(8, 2), (4, 2)]
    matrices = [torch.frombuffer(bytearray(image.data), dtype=torch.float32).reshape(image.shape) for image in images]
    assert torch.equal(torch.cat(matrices), torch.arange(24, dtype=torch.float32).reshape(12, 2))
    new = NewRequest(42, Column.of("i64", ids), max_tokens=2, vision=images)
    requests = Requests(new=[new])
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(requests), type=Requests)
    assert decoded.new[0].vision == images
    plan = BatchPlan(Column.of("i32", [0]), Column.of("i32", [len(ids)]), Column.of("i32", [0]),
                     Column.of("i64", ids), Column.of("u8", [0]), "prefill", 0,
                     prompt_lengths=Column.of("i32", [len(ids)]), request_ids=Column.of("i64", [42]),
                     vision=[VisionRequest(0, 42, images)])
    record = RecordBuilder(STEP_PLAN, 1).add(BatchPlan.SECTION, plan).build()
    got = read_sections(decode_record(encode_record(record)), {BatchPlan.SECTION: BatchPlan}).unwrap()
    assert got[BatchPlan.SECTION] == plan
    check_plan(plan)
    speculative = msgspec.structs.replace(plan, draft_tokens=3, next_tokens=Column.of("i64", [-1]))
    with pytest.raises(ValueError, match="unsupported"):
        check_plan(speculative)
    check_plan(speculative, multimodal_spec=True)
    with pytest.raises(ValueError, match="tails"):
        check_plan(msgspec.structs.replace(plan, draft_tokens=3), multimodal_spec=True)
    with pytest.raises(ValueError, match="separate phases"):
        check_plan(msgspec.structs.replace(speculative, phase="mixed"), multimodal_spec=True)
    bad = BatchPlan(Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [5]),
                    Column.of("i64", [1]), Column.of("u8", [0]), "decode", 0,
                    request_ids=Column.of("i64", [42]), vision=[VisionRequest(0, 42, images)])
    with pytest.raises(ValueError, match="decode"):
        check_plan(bad)


def test_grid_detail_and_deepstack_fail_closed():
    with pytest.raises(ValueError, match="deepstack"):
        bad = _hf()
        bad["vision_config"]["deepstack_visual_indexes"] = [1]
        prepare_vision(bad, _messages(), Processor(), {}.__getitem__)
    body = _messages()
    body[1]["content"][0]["image_url"]["detail"] = "high"
    with pytest.raises(ValueError, match="detail"):
        prepare_vision(_hf(), body, Processor(), {}.__getitem__)


def test_real_png_data_url_and_url_fail_closed():
    stream = io.BytesIO()
    Image.new("RGB", (2, 1), (10, 20, 30)).save(stream, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
    image = resolve_image(url)
    assert image.size == (2, 1) and image.mode == "RGB"
    with pytest.raises(ValueError, match="only data"):
        resolve_image("file:///etc/passwd")
    with pytest.raises(ValueError, match="base64"):
        resolve_image("data:image/png;base64,%%%")
    for invalid in ("http://user:password@asset/image", "https://asset:99999/image", "http://bad host/image"):
        with pytest.raises(ValueError):
            resolve_image(invalid)
    with pytest.raises(ValueError, match="pixel limit"):
        resolve_image(url, ImageLimits(max_pixels=1))
    with pytest.raises(ValueError, match="byte limit"):
        resolve_image(url, ImageLimits(max_bytes=2))


def test_scheduler_record_and_eager_plan_forward_multimodal():
    ids, images = prepare_vision(_hf(), _messages(), Processor(), {"http://asset/1": "first", "http://asset/2": "second"}.__getitem__)
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.settings = Settings(draft_tokens=0)
    scheduler.full = False
    scheduler.removed = []
    step = _Step(1)
    step.rows[0] = 42
    step.counts[0] = len(ids)
    step.positions.append(0)
    step.tokens = array("q", ids)
    step.from_previous.append(0)
    step.prompt_lengths.append(len(ids))
    step.next_tokens.append(-1)
    step.prefills = 1
    step.multimodal.add(0)
    step.vision[0] = images
    record = scheduler._record(step)
    plan = read_sections(decode_record(encode_record(record)), {BatchPlan.SECTION: BatchPlan}).unwrap()[BatchPlan.SECTION]
    assert list(plan.request_ids.values()) == [42] and plan.vision[0].request == 42

    class Model:
        def __init__(self):
            self.calls = []

        def forward(self, ids, positions, last_index):
            self.calls.append("text")
            return ids

        def forward_multimodal(self, ids, positions, last_index, plan):
            self.calls.append(("vision", int(plan.request_ids.values()[0])))
            return ids

    model = Model()
    eager = EagerPlan(model, [])
    eager.run(cast(Any, None), plan, torch.tensor(ids), torch.arange(len(ids)), torch.tensor([len(ids) - 1]))
    assert model.calls == [("vision", 42)]
    text_plan = BatchPlan(Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [0]),
                          Column.of("i64", [1]), Column.of("u8", [0]), "prefill", 0)
    eager.run(cast(Any, None), text_plan, torch.tensor([1]), torch.tensor([0]), torch.tensor([0]))
    assert model.calls[-1] == "text"


@pytest.mark.parametrize("fault", ["grid", "placeholder", "none"])
def test_fifteen_images_wire_and_invalid_processor_output(fault):
    messages = _messages()
    messages[1]["content"] = [messages[1]["content"][0]] * 15

    class Many:
        def apply_chat_template(self, chat, **kwargs):
            assert chat[1]["content"] == [{"type": "image"}] * 15
            return "many"

        def __call__(self, text, images, return_tensors):
            assert len(images) == 15
            return {
                "input_ids": torch.tensor([[99] * (14 if fault == "placeholder" else 15)]),
                "pixel_values": torch.arange(120, dtype=torch.bfloat16).reshape(60, 2),
                "image_grid_thw": torch.tensor([[1, 1, 4] if fault == "grid" else [1, 2, 2]] * 15),
            }

    if fault != "none":
        with pytest.raises(ValueError, match="divisible|placeholders"):
            prepare_vision(_hf(), messages, Many(), str)
        return
    ids, images = prepare_vision(_hf(), messages, Many(), str)
    new = NewRequest(15, Column.of("i64", ids), vision=images)
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(new), type=NewRequest)
    assert [image.start for image in decoded.vision] == list(range(15))
    assert all(image.dtype == "bf16" and len(image.data) == 16 for image in decoded.vision)
