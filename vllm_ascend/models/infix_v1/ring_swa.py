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
- If ``cache_config.enable_prefix_caching`` is true, the ring is not
  installed: the standard ``SlidingWindowManager`` is used instead so the
  hybrid prefix cache can retain stable blocks. Prefix caching takes priority
  over the ring capacity optimization.
- On the ring path, prefix caching is disabled cleanly for SWA by keeping
  ``prefix_cacheable=True`` while returning zero hits, capping the hybrid
  prefix hit at 0.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields

from vllm.utils.math_utils import cdiv
from vllm.logger import init_logger
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import SlidingWindowSpec
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

logger = init_logger(__name__)

_RING_PREFIX_CACHE_WARNED = False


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
            # The two-block ring overwrites old SWA pages, so it cannot keep
            # stable prefix-cache blocks. Prefix caching takes priority; fall
            # back to the standard SlidingWindowManager path.
            global _RING_PREFIX_CACHE_WARNED
            if not _RING_PREFIX_CACHE_WARNED:
                logger.warning(
                    "InfiX ring SWA is disabled because prefix caching is enabled; "
                    "falling back to the standard SlidingWindowManager."
                )
                _RING_PREFIX_CACHE_WARNED = True
            return False
    return True


@dataclass(frozen=True, kw_only=True)
class InfiXRingSWASpec(SlidingWindowSpec):
    """SWA spec fixed to a two-block physical ring per request."""

    def max_admission_blocks_per_request(
        self, max_in_flight_tokens: int, max_model_len: int
    ) -> int:
        del max_in_flight_tokens, max_model_len
        return 2

    def max_num_blocks_per_req(self, vllm_config, max_len: int) -> int:
        del vllm_config, max_len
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
    """SlidingWindowManager capped at two resident ring blocks per request."""

    supports_fine_grained_hash_lookup = False

    def _target_blocks(self, num_tokens: int) -> int:
        return min(cdiv(num_tokens, self.block_size), 2)

    def remove_skipped_blocks(
        self, request_id, processed_computed_tokens, num_prompt_tokens=None, *args, **kwargs
    ) -> None:
        del request_id, processed_computed_tokens, num_prompt_tokens, args, kwargs
        return

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        del num_computed_tokens
        return 0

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
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            args,
            apply_admission_cap,
            kwargs,
        )
        existing = len(self.req_to_blocks.get(request_id, ()))
        return max(0, self._target_blocks(num_tokens) - existing)

    def allocate_new_blocks(
        self, request_id, num_tokens, num_tokens_main_model, *args, **kwargs
    ):
        del num_tokens_main_model, args, kwargs
        req_blocks = self.req_to_blocks[request_id]
        num_new = max(0, self._target_blocks(num_tokens) - len(req_blocks))
        if num_new <= 0:
            return []
        new_blocks = self.block_pool.get_new_blocks(num_new)
        req_blocks.extend(new_blocks)
        if self._record_new_block_ids:
            self.new_block_ids.extend(block.block_id for block in new_blocks)
        return new_blocks

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        kv_cache_spec,
        drop_eagle_block,
        alignment_tokens,
        dcp_world_size=1,
        pcp_world_size=1,
        *args,
        **kwargs,
    ):
        del (
            block_hashes,
            max_length,
            block_pool,
            kv_cache_spec,
            drop_eagle_block,
            alignment_tokens,
            dcp_world_size,
            pcp_world_size,
            args,
            kwargs,
        )
        return tuple([] for _ in kv_cache_group_ids), 0

    def cache_blocks(self, *args, **kwargs) -> None:
        return

    def add_local_computed_blocks(self, *args, **kwargs) -> None:
        return

    def allocate_external_computed_blocks(self, *args, **kwargs) -> None:
        return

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


def to_ring_swa_spec(spec, vllm_config):
    if not isinstance(spec, SlidingWindowSpec):
        return spec
    if not is_infix_ring_swa_enabled(vllm_config):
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
