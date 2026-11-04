from __future__ import annotations

from typing import Dict, List, Sequence


def summarize_accuracy_matrix(
    matrix: Sequence[Sequence[float]], counts: Sequence[int]
) -> Dict[str, float]:
    if not matrix:
        return {}
    final = list(matrix[-1])
    macro = sum(final) / len(final)
    final_counts = list(counts[: len(final)])
    micro = sum(value * count for value, count in zip(final, final_counts)) / max(
        sum(final_counts), 1
    )
    forgetting: List[float] = []
    backward_transfer: List[float] = []
    for task_id in range(len(final) - 1):
        history = [row[task_id] for row in matrix[task_id:] if len(row) > task_id]
        forgetting.append(max(history) - final[task_id])
        backward_transfer.append(final[task_id] - matrix[task_id][task_id])
    session_macro = [sum(row) / len(row) for row in matrix if row]
    return {
        "final_macro_accuracy": macro,
        "final_micro_accuracy": micro,
        "average_forgetting": sum(forgetting) / max(len(forgetting), 1),
        "backward_transfer": sum(backward_transfer) / max(len(backward_transfer), 1),
        "cl_auc": sum(session_macro) / len(session_macro),
    }
