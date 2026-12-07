"""Pure-Python partitioning helper for the selective-fold diagnostic."""

from __future__ import annotations


def selective_partition(
    importance: list[float],
    target_slot_count: int,
) -> tuple[list[int], list[int], int]:
    """Keep high-importance entries and assign the rest to fold slots.

    Returns retained token indices, one fold-group ID per non-retained token
    in original order, and the number of fold groups. The retained count is
    approximately half the target slots.
    """
    token_count = len(importance)
    if target_slot_count < 1 or target_slot_count > token_count:
        raise ValueError("target_slot_count must be in [1, token_count]")
    if target_slot_count == token_count:
        return list(range(token_count)), [], 0

    retained_count = target_slot_count // 2
    fold_slot_count = target_slot_count - retained_count
    retained_indices = sorted(
        sorted(range(token_count), key=importance.__getitem__, reverse=True)[:retained_count]
    )
    retained_set = set(retained_indices)
    folded_indices = [index for index in range(token_count) if index not in retained_set]
    fold_group_ids = [
        min(fold_slot_count - 1, position * fold_slot_count // len(folded_indices))
        for position in range(len(folded_indices))
    ]
    return retained_indices, fold_group_ids, fold_slot_count
