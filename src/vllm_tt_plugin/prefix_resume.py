# SPDX-License-Identifier: Apache-2.0
"""Exact prefill resume for models whose prefill carries recurrent state across fixed chunks.

vLLM's block-hash prefix cache is not enough for such models: the recurrent state at the hit
position is not in the paged KV cache, and the chunked kernels are only bitwise reproducible
when a resumed prefill starts on the same chunk boundary a full prefill would cross. So:

* The model, while prefilling a request with its normal fixed-chunk schedule, publishes a
  snapshot at its last completed full-chunk boundary ``S`` (``put``): the model-owned host
  payload (recurrent state, ...) plus the physical KV block ids covering ``[0, S)`` and the
  allocation epoch of each block. A block's content is only ever written while it is freshly
  allocated to a request (prefix blocks handed out by this module are read-only), so an
  unchanged epoch proves the block still holds exactly what that full prefill wrote.
* ``attach`` wraps the scheduler's KV cache manager: the prefix "hit" of a new request is the
  longest snapshot whose token prefix matches and whose blocks are untouched, and the request
  is given exactly those blocks with ``num_computed_tokens = S``. Everything from ``S`` on is
  freshly prefilled into newly allocated blocks, with the same chunk schedule as a full prefill.
* The model takes the snapshot back by token prefix (``take``) when the prefill starts at ``S``.

Scheduler and model share this module-level registry: TT runs the worker in the engine-core
process (uni executor).
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)


def mm_items(
    mm_features,
    min_pixels: int = 0,
    max_pixels: int = 0,
    video_min_pixels: int = 0,
    video_max_pixels: int = 0,
) -> tuple[tuple, ...]:
    """Extract sorted multimodal item descriptors for prefix-resume keying:
    - image: ``(offset, length, identifier, min_pixels, max_pixels)`` (unchanged from r6)
    - video: ``(offset, length, identifier, video_min_pixels, video_max_pixels, "video")``
    Uses only fields guaranteed present on both scheduler Request and worker CachedRequestState
    (``feat.data`` is stripped/None on the scheduler side; ``feat.identifier`` is vLLM's content hash)."""
    if not mm_features:
        return ()
    out = []
    for feat in mm_features:
        pos = getattr(feat, "mm_position", None)
        off = int(getattr(pos, "offset", 0)) if pos is not None else 0
        length = int(getattr(pos, "length", 0)) if pos is not None else 0
        ident = str(getattr(feat, "identifier", "") or "")
        mod = str(getattr(feat, "modality", "image") or "image")
        if mod == "video":
            out.append((off, length, ident, int(video_min_pixels), int(video_max_pixels), "video"))
        else:
            out.append((off, length, ident, int(min_pixels), int(max_pixels)))
    out.sort()
    return tuple(out)


def token_key(tokens, length: int, mm: tuple = (), tower_mode: str = "") -> bytes:
    """Digest of the first ``length`` token ids (int32, host order), plus every multimodal item
    overlapping ``[0, length)`` and ``tower_mode``. Text-only keys (``mm == ()``) are unchanged."""
    array = np.asarray(tokens[:length], dtype=np.int32)
    if array.shape != (length,):
        raise ValueError(f"token prefix has shape {array.shape}, expected ({length},)")
    digest = hashlib.sha256(array.tobytes())
    if mm:
        overlapping = [item for item in mm if item[0] < length]
        if overlapping:
            digest.update(b"\x00mm_v1\x00")
            digest.update(tower_mode.encode("utf-8"))
            digest.update(b"\x00")
            for item in overlapping:
                digest.update((":".join(str(x) for x in item) + "|").encode("utf-8"))
    return digest.digest()


@dataclass
class _Snapshot:
    length: int
    block_ids: tuple[int, ...]
    epochs: tuple[int, ...]
    payload: Any
    nbytes: int


class PrefixResume:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.align: int | None = None  # model chunk size; None = model cannot resume
        self.block_size: int | None = None
        self.max_snapshots = 0
        self.enabled = False  # set by the scheduler when prefix caching is on
        self._snapshots: OrderedDict[bytes, _Snapshot] = OrderedDict()
        self._lengths: dict[int, int] = {}  # length -> number of snapshots with it
        self._pending: dict[str, bytes] = {}  # request id -> key handed to the scheduler
        self._epoch: dict[int, int] = {}
        self.fork_hints = False  # scheduler asks for snapshots where cached prompts fork
        self.lookahead_tokens = 0  # extra tokens hashed beyond boundary S (0 = default, 1 = MTP-1)
        self.tower_mode = ""  # vision tower precision/backend mode ("cpu_bf16" / "tt_bfp8")
        self.mm_min_pixels = 0
        self.mm_max_pixels = 0
        self.video_min_pixels = 0
        self.video_max_pixels = 0
        self._wanted: OrderedDict[bytes, int] = OrderedDict()  # prefix key -> boundary
        self._on_new_blocks_cb = None  # optional callback(list[int]) when KV blocks are allocated/recycled
        self.stats = {"queries": 0, "hits": 0, "hit_tokens": 0, "query_tokens": 0, "puts": 0,
                      "evicted": 0, "stale": 0}

    # ---- model side -------------------------------------------------------------------------
    def configure(
        self,
        align: int,
        block_size: int,
        max_snapshots: int,
        fork_hints: bool = False,
        lookahead_tokens: int = 0,
        tower_mode: str = "",
        mm_min_pixels: int = 0,
        mm_max_pixels: int = 0,
        video_min_pixels: int = 0,
        video_max_pixels: int = 0,
    ) -> None:
        if align <= 0 or block_size <= 0 or align % block_size:
            raise ValueError("resume alignment must be a positive multiple of the KV block size")
        if lookahead_tokens < 0:
            raise ValueError("lookahead_tokens must be >= 0")
        with self._lock:
            self.align, self.block_size, self.max_snapshots = align, block_size, max(0, max_snapshots)
            self.fork_hints = fork_hints
            self.lookahead_tokens = int(lookahead_tokens)
            self.tower_mode = str(tower_mode or "")
            self.mm_min_pixels = int(mm_min_pixels)
            self.mm_max_pixels = int(mm_max_pixels)
            self.video_min_pixels = int(video_min_pixels)
            self.video_max_pixels = int(video_max_pixels)
        logger.info(
            "Prefix resume: chunk %d, block %d, max snapshots %d, lookahead %d, tower_mode=%r",
            align, block_size, max_snapshots, self.lookahead_tokens, self.tower_mode,
        )

    def clear(self) -> None:
        """Drop all cached snapshots (leaves configuration and block epochs intact)."""
        with self._lock:
            self._snapshots.clear()
            self._lengths.clear()
            self._pending.clear()
            self._wanted.clear()

    @property
    def active(self) -> bool:
        return self.enabled and self.align is not None and self.max_snapshots > 0

    def put(self, tokens, length: int, block_ids, payload: Any, nbytes: int, mm: tuple = ()) -> None:
        """Publish the state after a full prefill of ``tokens[:length]`` into ``block_ids``."""
        if not self.active:
            return
        if length <= 0 or length % self.align:
            raise ValueError(f"snapshot length {length} is not a positive multiple of {self.align}")
        nblocks = length // self.block_size
        block_ids = tuple(int(b) for b in block_ids[:nblocks])
        if len(block_ids) != nblocks or any(b <= 0 for b in block_ids):
            raise ValueError("snapshot needs one real (non-null) KV block per prefix block")
        key = token_key(tokens, length + self.lookahead_tokens, mm=mm, tower_mode=self.tower_mode)
        with self._lock:
            old = self._snapshots.pop(key, None)
            if old is not None:
                self._forget_length(old.length)
            self._snapshots[key] = _Snapshot(
                length, block_ids, tuple(self._epoch.get(b, 0) for b in block_ids), payload, int(nbytes)
            )
            self._lengths[length] = self._lengths.get(length, 0) + 1
            self.stats["puts"] += 1
            pinned = set(self._pending.values())
            for victim in [k for k in self._snapshots if k != key and k not in pinned][: max(0, len(self._snapshots) - self.max_snapshots)]:
                self._forget_length(self._snapshots.pop(victim).length)
                self.stats["evicted"] += 1

    def take(self, tokens, length: int, request_id: str | None = None, mm: tuple = ()) -> Any:
        """Payload of the snapshot the scheduler resumed this prefill from. With ``request_id``
        only that request is unpinned: concurrent requests may resume from one snapshot."""
        key = token_key(tokens, length + self.lookahead_tokens, mm=mm, tower_mode=self.tower_mode)
        with self._lock:
            snapshot = self._snapshots.get(key)
            if request_id is not None:
                if self._pending.pop(request_id, None) != key:
                    raise RuntimeError(f"request {request_id} was not scheduled to resume at {length}")
            else:
                for pinned in [r for r, k in self._pending.items() if k == key]:
                    del self._pending[pinned]
            if snapshot is None or snapshot.length != length:
                raise RuntimeError(f"no prefix-resume snapshot for the scheduled {length}-token prefix")
            self._snapshots.move_to_end(key)
            return snapshot.payload

    def resuming(self, request_id: str) -> bool:
        """Whether the scheduler resumed this request from a snapshot (not yet taken)."""
        with self._lock:
            return request_id in self._pending

    def has(self, tokens, length: int, mm: tuple = ()) -> bool:
        if length not in self._lengths or len(tokens) < length + self.lookahead_tokens:
            return False
        key = token_key(tokens, length + self.lookahead_tokens, mm=mm, tower_mode=self.tower_mode)
        with self._lock:
            return key in self._snapshots

    def wanted(self, tokens, length: int, mm: tuple = ()) -> bool:
        """Consume a scheduler request to snapshot ``tokens[:length]`` (a fork boundary)."""
        if len(tokens) < length + self.lookahead_tokens:
            return False
        with self._lock:
            if length not in self._wanted.values():
                return False
            return self._wanted.pop(token_key(tokens, length + self.lookahead_tokens, mm=mm, tower_mode=self.tower_mode), None) is not None

    # ---- scheduler side ---------------------------------------------------------------------
    def want(self, tokens, length: int, mm: tuple = ()) -> None:
        """Ask the model to snapshot ``tokens[:length]`` when a prefill crosses that boundary."""
        if len(tokens) < length + self.lookahead_tokens:
            return
        key = token_key(tokens, length + self.lookahead_tokens, mm=mm, tower_mode=self.tower_mode)
        with self._lock:
            if key in self._snapshots:
                return
            self._wanted[key] = length
            self._wanted.move_to_end(key)
            while len(self._wanted) > 4 * max(1, self.max_snapshots):
                self._wanted.popitem(last=False)

    def register_block_callback(self, cb) -> None:
        """Register an optional callback(block_ids: list[int]) invoked when KV blocks are allocated/recycled."""
        with self._lock:
            self._on_new_blocks_cb = cb

    def on_new_blocks(self, blocks) -> None:
        epoch = self._epoch
        ids = []
        for block in blocks:
            bid = int(block.block_id)
            epoch[bid] = epoch.get(bid, 0) + 1
            ids.append(bid)
        cb = self._on_new_blocks_cb
        if cb is not None and ids:
            cb(ids)

    def find(self, request_id: str, tokens, max_length: int, mm: tuple = ()) -> tuple[int, tuple[int, ...]]:
        """Longest valid snapshot prefix of ``tokens`` no longer than ``max_length``."""
        with self._lock:
            self.stats["queries"] += 1
            self.stats["query_tokens"] += max_length + 1
            self._pending.pop(request_id, None)
            lengths = sorted((n for n in self._lengths if n <= max_length), reverse=True)
            if not lengths:
                return 0, ()
            la = self.lookahead_tokens
            max_key_len = min(len(tokens), lengths[0] + la)
            array = np.asarray(tokens[:max_key_len], dtype=np.int32)
            for length in lengths:
                if length + la > max_key_len:
                    continue
                key = token_key(array, length + la, mm=mm, tower_mode=self.tower_mode)
                snapshot = self._snapshots.get(key)
                if snapshot is None:
                    continue
                if any(self._epoch.get(b, 0) != e for b, e in zip(snapshot.block_ids, snapshot.epochs)):
                    # A prefix block was reallocated and rewritten: the snapshot can never be used.
                    del self._snapshots[key]
                    self._forget_length(length)
                    self.stats["stale"] += 1
                    continue
                self._snapshots.move_to_end(key)
                self._pending[request_id] = key
                self.stats["hits"] += 1
                self.stats["hit_tokens"] += length
                return length, snapshot.block_ids
            return 0, ()

    def _forget_length(self, length: int) -> None:
        count = self._lengths.get(length, 0) - 1
        if count > 0:
            self._lengths[length] = count
        else:
            self._lengths.pop(length, None)

    def attach(self, kv_cache_manager) -> None:
        """Route the scheduler's prefix-cache lookups through this registry."""
        groups = kv_cache_manager.kv_cache_config.kv_cache_groups
        if len(groups) != 1:
            raise ValueError("prefix resume supports a single KV cache group")
        pool = kv_cache_manager.block_pool
        get_new_blocks = pool.get_new_blocks

        def tracked_get_new_blocks(num_blocks):
            blocks = get_new_blocks(num_blocks)
            self.on_new_blocks(blocks)
            return blocks

        pool.get_new_blocks = tracked_get_new_blocks
        vllm_get_computed_blocks = kv_cache_manager.get_computed_blocks

        def get_computed_blocks(request):
            if self.align is None:
                # The model never configured resume: plain vLLM prefix caching semantics.
                return vllm_get_computed_blocks(request)
            mm = (
                mm_items(
                    request.mm_features,
                    self.mm_min_pixels,
                    self.mm_max_pixels,
                    self.video_min_pixels,
                    self.video_max_pixels,
                )
                if request.mm_features
                else ()
            )
            if (
                request.skip_reading_prefix_cache
                or request.lora_request is not None
                or getattr(request, "cache_salt", None)
            ):
                length, block_ids = 0, ()
            else:
                length, block_ids = self.find(request.request_id, request.all_token_ids, request.num_tokens - 1, mm=mm)
            if kv_cache_manager.log_stats and kv_cache_manager.prefix_cache_stats is not None:
                kv_cache_manager.prefix_cache_stats.record(
                    num_tokens=request.num_tokens, num_hits=length, preempted=request.num_preemptions > 0
                )
            if self.fork_hints and self.max_snapshots and not (
                request.skip_reading_prefix_cache or request.lora_request is not None
                or getattr(request, "cache_salt", None)
            ):
                # vLLM's block hashes only locate where this prompt leaves another cached prompt
                # (shared system prompt / document); their KV is never reused. The prefill
                # publishes a snapshot at the last chunk boundary inside the shared part, so
                # later requests with that prefix resume there.
                shared = kv_cache_manager.coordinator.find_longest_cache_hit(
                    request.block_hashes, request.num_tokens - 1
                )[1]
                fork = shared // self.align * self.align
                if fork > length:
                    self.want(request.all_token_ids, fork, mm=mm)
            if not length:
                return kv_cache_manager.empty_kv_cache_blocks, 0
            logger.info("Prefix resume: request %s resumes at %d of %d tokens", request.request_id, length,
                        request.num_tokens)
            return kv_cache_manager.create_kv_cache_blocks(([pool.blocks[b] for b in block_ids],)), length

        kv_cache_manager.get_computed_blocks = get_computed_blocks
        self.enabled = True
        logger.info("Prefix resume attached to the KV cache manager")


REGISTRY = PrefixResume()
