from contextlib import contextmanager

from core.contracts.columns import Column
from core.contracts.requests import NewRequest, VisionMessage, VisionPart
from sched.reqs.unit import RequestTable


def test_vision_lease_is_request_scoped_and_outlives_inflight_cancel():
    assets: dict[int, list[str]] = {}

    class Vision:
        @contextmanager
        def bind(self, new):
            parts = new.vision_chat[0].content
            assert isinstance(parts, list)
            assets[new.request] = [p.value for p in parts]
            try:
                if "broken" in assets[new.request]:
                    raise ValueError("image unavailable")
                yield Column.of(
                    "f32" if "malformed" in assets[new.request] else "i64", [7, 99, 99]
                )
            finally:
                del assets[new.request]

    def request(uid, url):
        return NewRequest(
            uid,
            Column.of("i64"),
            vision_chat=[VisionMessage("user", [VisionPart("image_url", url)])],
        )

    table = RequestTable(Vision())
    assert not table.add(request(1, "broken")).ok and not assets
    assert not table.add(request(1, "malformed")).ok and not assets
    first = table.add(request(1, "A")).unwrap()
    second = table.add(request(2, "B")).unwrap()
    assert list(first.prompt_tokens) == list(second.prompt_tokens) == [7, 99, 99]
    assert not table.add(request(1, "C")).ok and assets == {1: ["A"], 2: ["B"]}
    table.start_step(1, {0: 1})
    table.cancel(1, "run")
    assert not first.reclaimable and assets[1] == ["A"]
    assert table.retire(1) == [1]
    table.reap(1)
    assert assets == {2: ["B"]}
    table.add(request(1, "C")).unwrap()
    assert assets == {2: ["B"], 1: ["C"]}
    for uid in (1, 2):
        table.cancel(uid, "run")
        table.reap(uid)
    assert not assets
