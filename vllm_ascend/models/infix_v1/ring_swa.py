# SPDX-License-Identifier: Apache-2.0
"""Two-block sliding-window ring cache for InfiX-V1.

The InfiX SWA layers use a 512-token window with 256-token KV pages.  A
sliding-window manager normally holds three logical blocks while decoding
(the window can straddle three 256-token blocks), and reserves a much larger
admission cap for chunked prefill.  For InfiX the same 512 slots fit in two
physical pages: logical block ``i`` and ``i - 2`` share one physical page at
disjoint offsets whenever a 512-token window straddles three logical blocks.

The worker block table is append-only.  During decode a new logical block
therefore reuses the page that is two logical indices back.  The worker
appends the reused block id, giving a repeating physical block table while
the manager owns only two pages.  The FIA sliding-window mask makes the old,
aliased logical entries invisible; this is exact for the 512-token window.

Prefill stays on the normal linear sliding-window path: only decode (after
the request has completely prefilled) switches to ring reuse.  This avoids
overwriting KV that a multi-token prefill query still reads.

SWA prefix caching is deliberately not materialized: the ring overwrites pages,
so a cached SWA block would not remain valid.  The spec stays
``prefix_cacheable`` so the hybrid coordinator includes this group in the hit
lookup; ``find_longest_cache_hit`` returns zero, which caps the combined
Full/SWA hit at zero instead of allowing a Full-only hit to skip recomputation
of the SWA layers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields

from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import SlidingWindowSpec
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry


@dataclass(frozen=True, kw_only=True)
class InfiXRingSWASpec(SlidingWindowSpec):
    """SWA spec with the decode ring's two-block admission bound."""

    def max_admission_blocks_per_request(
        self, max_in_flight_tokens: int, max_model_len: int
    ) -> int:
        del max_in_flight_tokens, max_model_len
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
    """SlidingWindowManager that reuses the oldest page for the next ring page."""

    supports_fine_grained_hash_lookup = False

    def __init__(self, kv_cache_spec, **kwargs):
        super().__init__(kv_cache_spec, **kwargs)
        self._decode_mode: dict[str, bool] = {}

    def remove_skipped_blocks(
        self, request_id, processed_computed_tokens, num_prompt_tokens=None, *args, **kwargs
    ) -> None:
        if (
            num_prompt_tokens is not None
            and processed_computed_tokens >= num_prompt_tokens
        ):
            self._decode_mode[request_id] = True
        super().remove_skipped_blocks(
            request_id, processed_computed_tokens, num_prompt_tokens, *args, **kwargs
        )

    def _ring_source(self, request_id: str, num_tokens: int):
        blocks = self.req_to_blocks.get(request_id)
        if blocks is None or not self._decode_mode.get(request_id):
            return None
        num_required = (num_tokens + self.block_size - 1) // self.block_size
        if num_required - len(blocks) != 1:
            return None
        index = len(blocks)
        if index < 2 or blocks[index - 2] is self._null_block:
            return None
        return index, blocks[index - 2]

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
        if self._ring_source(request_id, num_tokens) is not None:
            return 0
        return super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            *args,
            apply_admission_cap=apply_admission_cap,
            **kwargs,
        )

    def allocate_new_blocks(
        self, request_id, num_tokens, num_tokens_main_model, *args, **kwargs
    ):
        source = self._ring_source(request_id, num_tokens)
        if source is not None:
            index, ring_block = source
            blocks = self.req_to_blocks[request_id]
            blocks[index - 2] = self._null_block
            blocks.append(ring_block)
            if self._record_new_block_ids:
                self.new_block_ids.append(ring_block.block_id)
            return [ring_block]
        return super().allocate_new_blocks(
            request_id, num_tokens, num_tokens_main_model, *args, **kwargs
        )

    def pop_blocks_for_free(self, request_id, *args, **kwargs):
        self._decode_mode.pop(request_id, None)
        return super().pop_blocks_for_free(request_id, *args, **kwargs)

    @classmethod
    def find_longest_cache_hit(cls, *args, **kwargs):
        kv_cache_group_ids = kwargs.get("kv_cache_group_ids")
        if kv_cache_group_ids is None and len(args) >= 3:
            kv_cache_group_ids = args[2]
        kv_cache_group_ids = kv_cache_group_ids or ()
        return tuple([] for _ in kv_cache_group_ids), 0

    def cache_blocks(self, *args, **kwargs) -> None:
        return

    def add_local_computed_blocks(self, *args, **kwargs) -> None:
        return

    def allocate_external_computed_blocks(self, *args, **kwargs) -> None:
        return

    def get_num_common_prefix_blocks(self, running_request_id) -> int:
        return 0


_REGISTERED = False


def register_infix_ring_swa(vllm_config) -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    # Built-in registrations must be present before the custom class is
    # added, otherwise _ensure_registered() would skip them.
    KVCacheSpecRegistry._ensure_registered(vllm_config)
    KVCacheSpecRegistry.register(
        InfiXRingSWASpec,
        InfiXRingSWAManager,
        uniform_type_base_spec=SlidingWindowSpec,
    )
    _REGISTERED = True


def to_ring_swa_spec(spec, vllm_config):
    if not isinstance(spec, SlidingWindowSpec):
        return spec
    if (
        os.environ.get("INFIX_ENABLE_SHARED_KV", "0") != "1"
        or os.environ.get("INFIX_ENABLE_RING_SWA", "0") != "1"
    ):
        return spec
    register_infix_ring_swa(vllm_config)
    if type(spec) is InfiXRingSWASpec:
        return spec
    return InfiXRingSWASpec(
        **{
            field.name: getattr(spec, field.name)
            for field in fields(spec)
            if field.init
        }
    )
