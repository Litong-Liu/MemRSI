#!/usr/bin/env python3
"""
MemoryR1MMMemory

Thin memory class that reuses MMMemory but swaps the store operation for
MemoryR1MMMemoryStore.

Recall/answer-time behavior is inherited from MMMemory.
Only store/write behavior is changed.
"""

from __future__ import annotations

try:
    from .MMMemory import MMMemory
except Exception:
    from memengine.memory.MMMemory import MMMemory

try:
    from memengine.operation.MemoryR1Store import MemoryR1MMMemoryStore
except Exception:
    from ..operation.MemoryR1Store import MemoryR1MMMemoryStore


class MemoryR1MMMemory(MMMemory):
    """
    MMMemory + manager-controlled store operation.

    If manager config is disabled, this behaves like baseline MMMemory.
    """

    def __init__(self, config):
        super().__init__(config)

        base_store_op = self.store_op

        manager_cfg = getattr(self.config.args, "manager", {})

        self.store_op = MemoryR1MMMemoryStore(
            config=manager_cfg,
            storage=self.storage,
            multimodal_retrieval=self.multimodal_retrieval,
            base_store_op=base_store_op,
        )

    def get_manager_logs(self):
        if hasattr(self.store_op, "get_logs"):
            return self.store_op.get_logs()
        return []

    def get_manager_records(self):
        if hasattr(self.store_op, "get_records"):
            return self.store_op.get_records()
        return []