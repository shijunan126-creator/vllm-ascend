# SPDX-License-Identifier: Apache-2.0
"""True two-block sliding-window ring cache for InfiX-V1.

InfiX-V1 SWA layers use ``sliding_window=512`` with 256-token KV pages.
Each active request holds at most two physical blocks ``[B0, B1]`` for its
entire lifetime (both prefill and decode):
- In the worker slot-mapping kernel, token position ``p`` maps to ring block
  ``(p // 256) % 2`` and offset ``p % 256``.
- When a prefill/chunk writes tokens with ``last_pos``, only the sliding tail
  ``p > last_pos - 512`` is written (earlier tokens get ``PAD_SLOT_ID = -1``),
  avoiding overwriting older slots before attention reads them.
- In ChunkedPrefill/PrefillCacheHit, eager SWA reads the intact prefix window
  from ``[B0, B1]`` BEFORE calling ``reshape_and_cache``.
- In single-token decode (``Q_S=1``), ``FIA_v2`` executes masklessly
  (``atten_mask=None, sparse_mode=0, actual_seq_kvlen=min(seq_len, 512)``).

Ring-aware prefix caching
------------------------
The standard SWA manager caches every stable block.  That is impossible for a
two-block ring because a later token overwrites an earlier page.  This module
instead borrows the mature vLLM SWA lookup contract, while keeping the ring's
small active footprint:

* At a scheduler-aligned prefill/decode boundary the ring holds exactly the
  last two logical blocks (the 512-token window).  We allocate two immutable
  shadow blocks, copy the ring window into them with vLLM's existing KV
  copy-on-write (CoW) plan, and register the shadow blocks under the normal
  cumulative block hashes at those logical block positions.  Shadow blocks stay
  pinned while their request is active (async scheduling may run ahead of the
  worker copy), then become ordinary evictable prefix-cache entries on request
  release.
* ``find_longest_cache_hit`` is inherited unchanged from
  ``SlidingWindowManager``: it walks the hash chain right-to-left and requires
  a contiguous window's worth of blocks.  No ring-specific cache-hit algorithm
  is introduced.
* On a hit, ``add_local_computed_blocks`` copies the cached window into two
  private ring blocks through the same CoW path.  The private pair is the
  request's ring; writing to it can never mutate a shared prefix-cache page.
* ``free`` can also publish the final ring window directly when the completed
  sequence lands on a block-aligned boundary.  This is only an extra capture
  point; the steady-state capture above does not depend on it.

The scheduler must expose aligned chunk boundaries for a prompt that is not
already chunked by the token budget; ``install_ring_prefix_scheduler_patch``
does that only for InfiX ring groups with prefix caching enabled.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields
from typing import Any

from vllm.utils.math_utils import cdiv
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import resolve_block_hashes
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import SlidingWindowSpec
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

logger = init_logger(__name__)

_RING_PREFIX_CACHE_WARNED = False
_RING_PREFIX_BUDGET_WARNED = False
_SCHEDULER_PATCHED = False
_NATURAL_FINISH_STATUSES = frozenset(
    {"FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED", "FINISHED_REPETITION"}
)


def is_infix_full_mxfp8_kv_enabled() -> bool:
    return os.environ.get("INFIX_ENABLE_FULL_MXFP8_KV", "0") == "1"


def is_infix_ring_swa_enabled(vllm_config=None) -> bool:
    if not (
        os.environ.get("INFIX_ENABLE_SHARED_KV", "0") == "1"
        and os.environ.get("INFIX_ENABLE_RING_SWA", "0") == "1"
    ):
        return False
    if vllm_config is not None:
        cache_config = getattr(vllm_config, "cache_config", None)
        if getattr(cache_config, "enable_prefix_caching", False):
            # The two-block ring overwrites old SWA pages.  Prefix caching is a
            # hard requirement, so without the ring-aware path take the standard
            # SlidingWindowManager fallback rather than returning false hits.
            if not _ring_prefix_cache_supported():
                global _RING_PREFIX_CACHE_WARNED
                if not _RING_PREFIX_CACHE_WARNED:
                    logger.warning(
                        "InfiX ring SWA is disabled because prefix caching is enabled; "
                        "falling back to the standard SlidingWindowManager."
                    )
                    _RING_PREFIX_CACHE_WARNED = True
                return False
    return True


def _ring_prefix_cache_supported() -> bool:
    """Whether the ring-aware prefix snapshot path is available.

    The implementation is enabled by default; this hook exists so it can be
    rolled back without also disabling the ring itself.
    """
    return os.environ.get("INFIX_RING_PREFIX_CACHE", "1") != "0"


@dataclass(frozen=True, kw_only=True)
class InfiXRingSWASpec(SlidingWindowSpec):
    """SWA spec fixed to a two-block physical ring per request."""

    def max_admission_blocks_per_request(
        self, max_in_flight_tokens: int, max_model_len: int
    ) -> int:
        del max_in_flight_tokens, max_model_len
        return 2

    def max_num_blocks_per_req(self, vllm_config, max_len: int) -> int:
        # The slot mapping wraps logical block indices modulo two, so the ring
        # itself needs only two slots.  Prefix caching appends shadow-window
        # blocks after the ring pair so vLLM's existing CoW path can find their
        # cache-group ownership in the worker block table.  The width is only a
        # tiny int32 table and limits the number of live snapshot entries.
        cache_config = getattr(vllm_config, "cache_config", None)
        if getattr(cache_config, "enable_prefix_caching", False) and _ring_prefix_cache_supported():
            return max(4, cdiv(max_len, self.block_size) + 2)
        return 2

    @classmethod
    def merge(cls, specs):
        base = next(iter(specs))
        return cls(
            **{
                field.name: getattr(base, field.name)
                for field in fields(base)
                if field.init
            }
        )


class InfiXRingSWAManager(SlidingWindowManager):
    """Two-block ring manager with window snapshots for prefix caching."""

    supports_fine_grained_hash_lookup = False

    def __init__(self, kv_cache_spec, **kwargs) -> None:
        super().__init__(kv_cache_spec, **kwargs)
        # Requests are remembered from cache_blocks() so allocation-time logic
        # can inspect the already-computed boundary and cumulative hashes.
        self._ring_requests: dict[str, Any] = {}
        self._ring_last_snapshot: dict[str, int] = {}
        self._ring_pending_snapshot: dict[str, int] = {}
        self._ring_allocated_snapshot: dict[str, int] = {}
        self._ring_new_snapshot_blocks: dict[str, list[Any]] = {}
        self._ring_new_snapshot_boundary: dict[str, int] = {}

    def _target_blocks(self, num_tokens: int) -> int:
        return min(cdiv(num_tokens, self.block_size), 2)

    def _active_ring(self, request_id: str) -> list[Any]:
        req_blocks = self.req_to_blocks.get(request_id, [])
        return req_blocks[: min(2, len(req_blocks))]

    def _snapshot_boundary(
        self, request_id: str, total_computed_tokens: int
    ) -> int | None:
        request = self._ring_requests.get(request_id)
        if request is None or not self.enable_caching:
            return None
        if len(self._active_ring(request_id)) < 2:
            return None
        boundary = int(total_computed_tokens)
        alignment = int(getattr(self, "cache_hit_alignment_tokens", 0) or self.scheduler_block_size or 1)
        if boundary <= 0 or boundary % alignment != 0 or boundary % self.block_size != 0:
            return None
        if boundary // self.block_size < 2:
            return None
        if self._ring_last_snapshot.get(request_id) == boundary:
            return None
        # A window at ``boundary`` is only present in the ring after that many
        # tokens have actually been computed.  At allocation time this is the
        # current computed prefix (the newly scheduled tokens are not in it yet).
        if int(getattr(request, "num_computed_tokens", -1)) != boundary:
            return None
        return boundary

    def get_num_blocks_to_allocate(
        self,
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        *args,
        apply_admission_cap=False,
        **kwargs,
    ) -> int:
        del (
            new_computed_blocks,
            num_local_computed_tokens,
            num_tokens_main_model,
            args,
            apply_admission_cap,
            kwargs,
        )
        req_blocks = self.req_to_blocks.get(request_id, [])
        existing_ring = min(len(req_blocks), 2)
        need = max(0, self._target_blocks(num_tokens) - existing_ring)

        boundary = self._snapshot_boundary(request_id, total_computed_tokens)
        if boundary is not None:
            self._ring_pending_snapshot[request_id] = boundary
            if self._ring_allocated_snapshot.get(request_id) != boundary:
                need += 2
        return need

    def allocate_new_blocks(
        self, request_id, num_tokens, num_tokens_main_model, *args, **kwargs
    ):
        del num_tokens_main_model, args, kwargs
        req_blocks = self.req_to_blocks[request_id]
        new_blocks: list[Any] = []

        existing_ring = min(len(req_blocks), 2)
        ring_need = max(0, self._target_blocks(num_tokens) - existing_ring)
        if ring_need:
            ring_blocks = self.block_pool.get_new_blocks(ring_need)
            req_blocks.extend(ring_blocks)
            new_blocks.extend(ring_blocks)
            if self._record_new_block_ids:
                self.new_block_ids.extend(block.block_id for block in ring_blocks)

        boundary = self._ring_pending_snapshot.get(request_id)
        if (
            boundary is not None
            and self._ring_allocated_snapshot.get(request_id) != boundary
        ):
            snapshot_blocks = self.block_pool.get_new_blocks(2)
            # The two shadow blocks are appended after the active ring pair.
            # The ring slot-mapping kernel wraps logical indices modulo two and
            # therefore continues to address only entries [0, 1].
            req_blocks.extend(snapshot_blocks)
            new_blocks.extend(snapshot_blocks)
            self._ring_new_snapshot_blocks[request_id] = snapshot_blocks
            self._ring_new_snapshot_boundary[request_id] = boundary
            self._ring_allocated_snapshot[request_id] = boundary
            if self._record_new_block_ids:
                self.new_block_ids.extend(block.block_id for block in snapshot_blocks)
        return new_blocks

    def _publish_snapshot(self, request: Any, boundary: int) -> None:
        request_id = request.request_id
        snapshot_blocks = self._ring_new_snapshot_blocks.pop(request_id, None)
        self._ring_new_snapshot_boundary.pop(request_id, None)
        self._ring_pending_snapshot.pop(request_id, None)
        if snapshot_blocks is None:
            return
        assert len(snapshot_blocks) == 2

        end_block = boundary // self.block_size
        window_start = end_block - 2
        ring = self._active_ring(request_id)
        if (
            len(ring) < 2
            or any(block.is_null for block in ring)
            or window_start < 0
        ):
            self._ring_last_snapshot[request_id] = boundary
            return

        hashes = resolve_block_hashes(
            request.block_hashes,
            self.block_pool.hash_block_size,
            self.block_size,
        )
        if end_block > len(hashes):
            self._ring_last_snapshot[request_id] = boundary
            return

        # Logical block window_start lives in ring[window_start % 2], the next
        # block in ring[(window_start + 1) % 2].  The snapshot pair is ordered
        # by logical position so the copied page has the normal meaning.
        sources = [ring[window_start % 2], ring[(window_start + 1) % 2]]
        destinations = list(snapshot_blocks)

        # Hold both copy endpoints until this step's copy has completed.  The
        # scheduler drains these entries through its normal CoW fence and then
        # releases exactly one reference from each endpoint.  Sources return to
        # their request reference; destinations lose the request reference but
        # stay cached.
        self.block_pool.touch(sources)
        self.block_pool.touch(destinations)
        for source, destination in zip(sources, destinations):
            self._pending_cow_copies.append((source, destination))

        blocks_by_position = [self._null_block] * (window_start + 2)
        blocks_by_position[window_start] = destinations[0]
        blocks_by_position[window_start + 1] = destinations[1]
        self.block_pool.cache_full_blocks(
            request=request,
            blocks=blocks_by_position,
            num_cached_blocks=window_start,
            num_full_blocks=window_start + 2,
            block_size=self.block_size,
            kv_cache_group_id=self.kv_cache_group_id,
        )
        self._ring_last_snapshot[request_id] = boundary

    def cache_blocks(self, request, num_tokens, *args, **kwargs) -> None:
        del num_tokens, args, kwargs
        request_id = request.request_id
        self._ring_requests[request_id] = request
        if request_id in self._ring_new_snapshot_blocks:
            boundary = self._ring_new_snapshot_boundary[request_id]
            self._publish_snapshot(request, boundary)

    # The classic SWA lookup is exactly what ring prefix caching needs: a
    # right-to-left search for a contiguous cached window, expressed in stable
    # cumulative block hashes.  Inherit SlidingWindowManager.find_longest_cache_hit.

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        """Install a prefix-cache window into two private ring blocks.

        ``new_computed_blocks`` has the standard SWA shape: mostly null slots
        followed by the cached window at the end.  That sparse list is a valid
        block table for a normal SWA manager, but not for a two-block ring.
        Copy every non-null cached block into the fresh ring slot with the same
        logical-block parity, then use only the fresh ring pair for the request.
        """
        del num_external_computed_tokens
        request_id = str(request_id)
        req_blocks = self.req_to_blocks[request_id]
        usable = [
            (index, block)
            for index, block in enumerate(new_computed_blocks)
            if not getattr(block, "is_null", False)
        ]
        if not usable:
            return
        assert not req_blocks

        fresh = self.block_pool.get_new_blocks(2)
        self.block_pool.touch([block for _, block in usable])
        # Extra destination reference for the CoW retention fence.  After the
        # fence one reference remains: the request's ownership of the ring.
        self.block_pool.touch(fresh)
        for logical_index, source in usable:
            destination = fresh[logical_index % 2]
            self._pending_cow_copies.append((source, destination))

        req_blocks.extend(fresh)
        self.num_cached_block[request_id] = len(new_computed_blocks)
        boundary = int(num_local_computed_tokens)
        if boundary > 0 and boundary % self.block_size == 0:
            # This boundary is already represented by the cache-hit blocks;
            # do not make a redundant shadow copy of the same window.
            self._ring_last_snapshot[request_id] = boundary

    def free(self, request_id: str) -> None:
        """Optionally publish the final computed window, then free normally."""
        request = self._ring_requests.pop(request_id, None)
        self._ring_pending_snapshot.pop(request_id, None)
        self._ring_allocated_snapshot.pop(request_id, None)
        self._ring_new_snapshot_blocks.pop(request_id, None)
        self._ring_new_snapshot_boundary.pop(request_id, None)

        if (
            request is not None
            and self.enable_caching
            and request_id in self.req_to_blocks
            and request.is_finished()
            and getattr(getattr(request, "status", None), "name", "")
            in _NATURAL_FINISH_STATUSES
        ):
            self._publish_final_window(request)

        req_blocks = self.req_to_blocks.pop(request_id, None)
        self.num_cached_block.pop(request_id, None)
        self._partial_hit_reqs.pop(request_id, None)
        self._ring_last_snapshot.pop(request_id, None)
        if req_blocks:
            # Free the request's references exactly once.  A final active ring
            # page that was just hashed becomes a cached, evictable block here;
            # snapshots from earlier steps are freed the same way.
            self.block_pool.free_blocks(reversed(req_blocks))

    def _publish_final_window(self, request: Any) -> None:
        request_id = request.request_id
        req_blocks = self.req_to_blocks.get(request_id, [])
        if len(req_blocks) < 2:
            return
        ring = req_blocks[:2]
        if any(block.is_null for block in ring):
            return
        boundary = int(request.num_computed_tokens)
        if boundary <= 0 or boundary % self.block_size != 0:
            return
        end_block = boundary // self.block_size
        if end_block < 2:
            return
        window_start = end_block - 2
        if self._ring_last_snapshot.get(request_id) == boundary:
            return
        hashes = resolve_block_hashes(
            request.block_hashes,
            self.block_pool.hash_block_size,
            self.block_size,
        )
        if end_block > len(hashes):
            return
        sources = [ring[window_start % 2], ring[(window_start + 1) % 2]]
        blocks_by_position = [self._null_block] * (window_start + 2)
        blocks_by_position[window_start] = sources[0]
        blocks_by_position[window_start + 1] = sources[1]
        self.block_pool.cache_full_blocks(
            request=request,
            blocks=blocks_by_position,
            num_cached_blocks=window_start,
            num_full_blocks=window_start + 2,
            block_size=self.block_size,
            kv_cache_group_id=self.kv_cache_group_id,
        )
        self._ring_last_snapshot[request_id] = boundary

    def remove_skipped_blocks(
        self, request_id, processed_computed_tokens, num_prompt_tokens=None, *args, **kwargs
    ) -> None:
        del request_id, processed_computed_tokens, num_prompt_tokens, args, kwargs
        return

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        del num_computed_tokens
        return 0

    def get_num_common_prefix_blocks(self, running_request_id) -> int:
        del running_request_id
        return 0


_REGISTERED = False


def register_infix_ring_swa(vllm_config) -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    KVCacheSpecRegistry._ensure_registered(vllm_config)
    KVCacheSpecRegistry.register(
        InfiXRingSWASpec,
        InfiXRingSWAManager,
        uniform_type_base_spec=SlidingWindowSpec,
    )
    _REGISTERED = True


def _scheduler_ring_alignment(scheduler: Any) -> int:
    manager = getattr(scheduler, "kv_cache_manager", None)
    coordinator = getattr(manager, "coordinator", None)
    if coordinator is None:
        return 0
    config = getattr(manager, "kv_cache_config", None) or getattr(
        coordinator, "kv_cache_config", None
    )
    if config is None:
        return 0
    try:
        if not any(isinstance(group.kv_cache_spec, InfiXRingSWASpec) for group in config.kv_cache_groups):
            return 0
    except Exception:
        return 0
    if not getattr(manager, "enable_caching", False):
        return 0
    alignment = int(getattr(coordinator, "scheduler_block_size", 0) or 0)
    if alignment <= 0:
        alignment = int(getattr(coordinator, "lcm_block_size", 0) or 0)
    return alignment


def install_ring_prefix_scheduler_patch() -> None:
    """Align single-request prefill chunks for ring prefix snapshots.

    Snapshots are taken between steps, when the ring holds the last completed
    window.  If one request is allowed to prefill the whole prompt in a single
    step, every intermediate aligned window is overwritten before the manager
    can observe it.  vLLM's normal long-prefill split deliberately does not
    apply to a lone request; this wrapper temporarily tightens the token budget
    for the ring-prefix combination only.  With multiple requests the ordinary
    ``long_prefill_token_threshold`` knobs are used instead.
    """
    global _SCHEDULER_PATCHED
    if _SCHEDULER_PATCHED:
        return
    try:
        from vllm.v1.core.sched.scheduler import Scheduler
    except Exception:
        return

    original_schedule = Scheduler.schedule

    def ring_prefix_schedule(self, throttle_prefills: bool = False):
        global _RING_PREFIX_BUDGET_WARNED
        alignment = _scheduler_ring_alignment(self)
        if alignment <= 0:
            return original_schedule(self, throttle_prefills)

        scheduler_config = self.scheduler_config
        if (
            not _RING_PREFIX_BUDGET_WARNED
            and min(
                self.max_num_scheduled_tokens,
                scheduler_config.max_num_batched_tokens,
            )
            < alignment
        ):
            logger.warning(
                "InfiX ring-aware prefix caching needs a step token budget at least "
                "the scheduler hit alignment (%d tokens); the current budget (%d) "
                "may not expose any cacheable window boundary.",
                alignment,
                min(
                    self.max_num_scheduled_tokens,
                    scheduler_config.max_num_batched_tokens,
                ),
            )
            _RING_PREFIX_BUDGET_WARNED = True
        old_threshold = scheduler_config.long_prefill_token_threshold
        old_max_scheduled = self.max_num_scheduled_tokens
        old_max_batched = scheduler_config.max_num_batched_tokens
        try:
            # For multi-request schedules, cap one long prefill at an aligned
            # boundary through the existing knob.
            if (
                scheduler_config.enable_chunked_prefill
                and (old_threshold <= 0 or old_threshold > alignment)
            ):
                scheduler_config.long_prefill_token_threshold = alignment

            running, waiting = self.get_request_counts()
            if (
                scheduler_config.enable_chunked_prefill
                and old_max_scheduled > 0
                and old_max_batched > 0
                and running + waiting <= 1
            ):
                # A lone prefill ignores long_prefill_token_threshold upstream.
                # Temporarily cap the whole step so its chunk boundary lands on
                # the scheduler's cache-hit alignment.
                self.max_num_scheduled_tokens = min(old_max_scheduled, alignment)
                scheduler_config.max_num_batched_tokens = min(old_max_batched, alignment)
            return original_schedule(self, throttle_prefills)
        finally:
            scheduler_config.long_prefill_token_threshold = old_threshold
            self.max_num_scheduled_tokens = old_max_scheduled
            scheduler_config.max_num_batched_tokens = old_max_batched

    Scheduler.schedule = ring_prefix_schedule
    _SCHEDULER_PATCHED = True
    logger.info(
        "InfiX ring-aware prefix caching: scheduler aligned prefill chunks are enabled."
    )


def to_ring_swa_spec(spec, vllm_config):
    if not isinstance(spec, SlidingWindowSpec):
        return spec
    if not is_infix_ring_swa_enabled(vllm_config):
        return spec
    register_infix_ring_swa(vllm_config)
    cache_config = getattr(vllm_config, "cache_config", None)
    if getattr(cache_config, "enable_prefix_caching", False) and _ring_prefix_cache_supported():
        install_ring_prefix_scheduler_patch()
    if type(spec) is InfiXRingSWASpec:
        return spec
    return InfiXRingSWASpec(
        **{
            field.name: getattr(spec, field.name)
            for field in fields(spec)
            if field.init
        }
    )
