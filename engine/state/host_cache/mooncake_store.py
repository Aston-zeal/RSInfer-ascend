"""The shared store (L3): Mooncake Store's ``MooncakeDistributedStore``, in this process.

Keys, under ``rsinfer:v1:{namespace}:{weights version}``, as SGLang's Mooncake backend keys pages
(``mem_cache/storage/mooncake_store``), one object per KV page so that equal prefixes are stored once
across the cluster:

- ``...:{kv layout}:kv:{block hash}``: one KV page, its segments in layout order;
- ``...:{slot layout}:slot:{checkpoint}``: a checkpoint's slot state;
- ``...:{kv layout}:{slot layout}:cpmeta:{checkpoint}``: what the checkpoint is (``CheckpointMeta``).

A checkpoint is published pages first (only those the store lacks), then its slot state, then its
metadata: the metadata is the commit, so a reader never sees half of one. The store may evict any
object later; a reader that misses a page misses the checkpoint, and the next engine to publish it
puts back what is missing. Reading checks the metadata against the local layout before anything is
written.

Every call runs on one of the host cache's I/O threads, never on the worker loop. A failure (the
store full, an object evicted, the master unreachable) is a miss of that one call, logged; nothing
here gives up for good. The client connects on first use and again, at most every ``retry_s``, after
a failed connection. ``close`` waits for the calls in flight, then unregisters what it registered and
closes the client; it never kills anything.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import msgspec

META_VERSION = 1
WARMUP_TRIES, WARMUP_WAIT_S = 10, 1.0


@dataclass(frozen=True)
class L3Settings:
    master: str
    """``host:port`` of ``mooncake_master``."""
    metadata: str = "P2PHANDSHAKE"
    protocol: str = "tcp"
    device: str = ""
    local_hostname: str = ""
    """Where other clients reach this one; empty: ``POD_IP``, ``HOST_IP``, else this host's name resolved."""
    segment_bytes: int = 1 << 30
    """Memory this client gives the store's pool."""
    buffer_bytes: int = 512 << 20
    """The client's local transfer buffer."""
    retry_s: float = 10.0


class CheckpointMeta(msgspec.Struct, frozen=True):
    version: int
    namespace: str
    key: str
    slot_kind: str
    slot_count: int
    block_hashes: list[bytes]
    kv_layout_fp: str
    kv_stride_bytes: int
    slot_layout_fp: str
    slot_stride_bytes: int


@dataclass(frozen=True)
class Prefix:
    """The keys of one namespace, weights version and pair of layouts."""

    root: str
    kv_fp: str
    slot_fp: str

    def kv(self, block_hash: bytes) -> str:
        return f"{self.root}:{self.kv_fp}:kv:{block_hash.hex()}"

    def slot(self, key: str) -> str:
        return f"{self.root}:{self.slot_fp}:slot:{key}"

    def meta(self, key: str) -> str:
        return f"{self.root}:{self.kv_fp}:{self.slot_fp}:cpmeta:{key}"


type Buffers = tuple[list[int], list[int]]
"""One object's memory: addresses and sizes of its segments, in order."""


def resolve_hostname(configured: str) -> str:
    if configured:
        return configured
    for name in ("POD_IP", "HOST_IP"):
        if os.environ.get(name):
            return os.environ[name]
    return socket.gethostbyname(socket.gethostname())


def _note(text: str) -> None:
    print(f"state.host_cache: mooncake: {text}", file=sys.stderr, flush=True)


class MooncakeL3Store:
    def __init__(self, settings: L3Settings, *, factory: Callable[[], Any] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.settings, self.clock = settings, clock
        self._factory = factory
        self._store: Any = None
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._calls = 0
        self._closed = False
        self._retry_at = 0.0
        self._registered: list[tuple[int, int]] = []
        """Memory to give a (re)connected client, and to take back at close."""
        self._zero_copy = False
        """Every registration succeeded: objects move straight from and into the host slots."""

    # ------------------------------------------------------------------ the client

    def _new_client(self) -> Any:
        if self._factory is not None:
            return self._factory()
        from mooncake.store import MooncakeDistributedStore

        return MooncakeDistributedStore()

    def _client(self) -> Any:
        """The connected client, connecting first if it is time to try; ``None`` meanwhile."""
        with self._lock:
            if self._closed:
                return None
            if self._store is not None:
                self._calls += 1
                return self._store
            if self.clock() < self._retry_at:
                return None
            self._retry_at = self.clock() + self.settings.retry_s
            s = self.settings
            store: Any = None
            try:
                store = self._new_client()
                code = store.setup(resolve_hostname(s.local_hostname), s.metadata, s.segment_bytes, s.buffer_bytes,
                                   s.protocol, s.device, s.master)
                if code:
                    raise RuntimeError(f"setup returned {code}")
                self._warmup(store)
            except Exception as e:  # noqa: BLE001 - tried again after retry_s
                _note(f"no connection to {s.master} ({type(e).__name__}: {e}); retrying in {s.retry_s} s")
                if store is not None:
                    try:
                        store.close()
                    except Exception:  # noqa: BLE001 - it never connected
                        pass
                return None
            self._zero_copy = all(self._register(store, ptr, size) for ptr, size in self._registered)
            self._store = store
            self._calls += 1
            _note(f"connected to {s.master} ({s.protocol}), zero-copy {self._zero_copy}")
            return store

    def _done(self) -> None:
        with self._lock:
            self._calls -= 1
            if not self._calls:
                self._idle.notify_all()

    def connect(self) -> bool:
        """Connect now (at start, on an I/O thread) rather than on the first call that needs it."""
        if self._client() is None:
            return False
        self._done()
        return True

    def _warmup(self, store: Any) -> None:
        """An object through the store and back, as SGLang's Mooncake backend does after ``setup``: the
        transfer engine may not take the first transfers yet."""
        key = f"rsinfer:warmup:{uuid.uuid4().hex}"
        value = bytes(4096)
        for _ in range(WARMUP_TRIES):
            if store.put(key, value) == 0:
                break
            time.sleep(WARMUP_WAIT_S)
        else:
            raise RuntimeError(f"a first object was not stored after {WARMUP_TRIES} tries")
        try:
            if store.get(key) != value:
                raise RuntimeError("a first object did not come back")
        finally:
            store.remove(key)

    @staticmethod
    def _register(store: Any, ptr: int, size: int) -> bool:
        try:
            code = store.register_buffer(ptr, size)
        except Exception as e:  # noqa: BLE001
            _note(f"register_buffer failed ({type(e).__name__}: {e}): objects are copied through bytes")
            return False
        if code:
            _note(f"register_buffer returned {code}: objects are copied through bytes")
        return not code

    def register(self, ptr: int, size: int) -> None:
        """Memory the objects are read from and written into, given once (the host slots)."""
        with self._lock:
            self._registered.append((ptr, size))
            if self._store is not None:
                self._zero_copy = self._register(self._store, ptr, size) and self._zero_copy

    def unregister(self, ptr: int) -> None:
        """Memory about to be freed; no call in flight may use it."""
        with self._lock:
            self._registered = [(p, n) for p, n in self._registered if p != ptr]
            if self._store is not None:
                try:
                    self._store.unregister_buffer(ptr)
                except Exception as e:  # noqa: BLE001
                    _note(f"unregister_buffer failed: {type(e).__name__}: {e}")

    def close(self, timeout_s: float = 30.0) -> None:
        with self._lock:
            self._closed = True
            deadline = self.clock() + timeout_s
            while self._calls and self.clock() < deadline:
                self._idle.wait(max(0.0, deadline - self.clock()))
            store, self._store = self._store, None
            registered, self._registered = self._registered, []
        if store is None:
            return
        for ptr, _ in registered:
            try:
                store.unregister_buffer(ptr)
            except Exception as e:  # noqa: BLE001
                _note(f"unregister_buffer at close failed: {type(e).__name__}: {e}")
        try:
            code = store.close()
            if code:
                _note(f"close returned {code}")
        except Exception as e:  # noqa: BLE001
            _note(f"close failed: {type(e).__name__}: {e}")

    # ------------------------------------------------------------------ objects

    def _put(self, store: Any, keys: Sequence[str], buffers: Sequence[Buffers]) -> list[bool]:
        if not keys:
            return []
        if self._zero_copy:
            codes = store.batch_put_from_multi_buffers(list(keys), [b[0] for b in buffers], [b[1] for b in buffers])
        else:
            codes = [store.put(key, _read(b)) for key, b in zip(keys, buffers, strict=True)]
        out: list[bool] = []
        for key, code in zip(keys, codes, strict=True):
            # another engine may have published the same page in between: it is there either way
            out.append(code == 0 or store.is_exist(key) == 1)
        return out

    def _get(self, store: Any, keys: Sequence[str], buffers: Sequence[Buffers]) -> list[bool]:
        if not keys:
            return []
        if self._zero_copy:
            got = store.batch_get_into_multi_buffers(list(keys), [b[0] for b in buffers], [b[1] for b in buffers])
            return [int(n) == sum(b[1]) for n, b in zip(got, buffers, strict=True)]
        out: list[bool] = []
        for key, b in zip(keys, buffers, strict=True):
            raw: bytes | None = store.get(key)
            if raw is not None and len(raw) == sum(b[1]):
                _write(b, raw)
                out.append(True)
            else:
                out.append(False)
        return out

    def put_checkpoint(self, prefix: Prefix, meta: CheckpointMeta, pages: Sequence[Buffers], slot: Buffers) -> bool:
        """Publish a checkpoint: what of its pages and slot state the store lacks (also under metadata
        already there, whose objects the store may have evicted since), then its metadata."""
        store = self._client()
        if store is None:
            return False
        try:
            meta_key = prefix.meta(meta.key)
            keys = [*(prefix.kv(h) for h in meta.block_hashes), prefix.slot(meta.key)]
            exist = store.batch_is_exist([*keys, meta_key])
            todo = [i for i, e in enumerate(exist[:-1]) if e != 1]
            buffers = [*pages, slot]
            if not all(self._put(store, [keys[i] for i in todo], [buffers[i] for i in todo])):
                _note(f"checkpoint {meta.key[:16]}: pages or slot state not stored")
                return False
            if exist[-1] == 1:
                return True
            code = store.put(meta_key, msgspec.msgpack.encode(meta))
            if code != 0 and store.is_exist(meta_key) != 1:
                _note(f"checkpoint {meta.key[:16]}: metadata not stored ({code})")
                return False
            return True
        except Exception as e:  # noqa: BLE001 - one checkpoint not published
            _note(f"publishing {meta.key[:16]} failed: {type(e).__name__}: {e}")
            return False
        finally:
            self._done()

    def probe(self, prefix: Prefix, keys: Sequence[str]) -> list[bool]:
        """Which of the checkpoints ``keys`` are published (their metadata is there)."""
        store = self._client()
        if store is None:
            return [False] * len(keys)
        try:
            found = store.batch_is_exist([prefix.meta(k) for k in keys]) if keys else []
            return [f == 1 for f in found]
        except Exception as e:  # noqa: BLE001
            _note(f"probe failed: {type(e).__name__}: {e}")
            return [False] * len(keys)
        finally:
            self._done()

    def get_checkpoint(self, prefix: Prefix, expected: CheckpointMeta, pages: Sequence[tuple[int, Buffers]],
                       slot: Buffers) -> bool:
        """Read checkpoint ``expected.key`` into host memory: its metadata, checked against ``expected``
        (namespace, layouts, strides, pages), then the pages ``(position, buffers)`` asked for and its
        slot state. ``False``: nothing usable was read."""
        store = self._client()
        if store is None:
            return False
        try:
            raw = store.get(prefix.meta(expected.key))
            if not raw:
                return False
            meta = msgspec.msgpack.decode(raw, type=CheckpointMeta)
            mine = (META_VERSION, expected.namespace, expected.key, expected.slot_kind, 1, expected.kv_layout_fp,
                    expected.kv_stride_bytes, expected.slot_layout_fp, expected.slot_stride_bytes)
            theirs = (meta.version, meta.namespace, meta.key, meta.slot_kind, meta.slot_count, meta.kv_layout_fp,
                      meta.kv_stride_bytes, meta.slot_layout_fp, meta.slot_stride_bytes)
            if mine != theirs or meta.block_hashes != expected.block_hashes:
                _note(f"checkpoint {expected.key[:16]} does not match this cache's layout or pages")
                return False
            got = self._get(store, [prefix.kv(meta.block_hashes[i]) for i, _ in pages], [b for _, b in pages])
            return all(got) and all(self._get(store, [prefix.slot(expected.key)], [slot]))
        except Exception as e:  # noqa: BLE001 - this checkpoint is a miss
            _note(f"reading {expected.key[:16]} failed: {type(e).__name__}: {e}")
            return False
        finally:
            self._done()


def _read(buffers: Buffers) -> bytes:
    import ctypes

    return b"".join(ctypes.string_at(ptr, size) for ptr, size in zip(*buffers, strict=True))


def _write(buffers: Buffers, data: bytes) -> None:
    import ctypes

    at = 0
    for ptr, size in zip(*buffers, strict=True):
        ctypes.memmove(ptr, data[at:at + size], size)
        at += size
