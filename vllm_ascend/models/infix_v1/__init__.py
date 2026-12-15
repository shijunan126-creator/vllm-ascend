# SPDX-License-Identifier: Apache-2.0
"""Ascend 950PR adapted InfiX-V1 model package."""

from __future__ import annotations

from vllm_ascend.models.infix_v1.aclgraph import (
    InfixV1ACLGraphRunner,
    InfixV1StaticBSNDKVCache,
    InfixV1UpdatableFIATask,
    allocate_shared_fia_v2_workspace,
    capture_fia_v2_updatable,
    update_fia_v2_tasks,
)

__all__ = [
    "AscendInfixV1ForCausalLM",
    "InfixV1ACLGraphRunner",
    "InfixV1StaticBSNDKVCache",
    "InfixV1UpdatableFIATask",
    "allocate_shared_fia_v2_workspace",
    "capture_fia_v2_updatable",
    "update_fia_v2_tasks",
]


def __getattr__(name: str):
    if name == "AscendInfixV1ForCausalLM":
        from vllm_ascend.models.infix_v1.model import AscendInfixV1ForCausalLM

        return AscendInfixV1ForCausalLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
