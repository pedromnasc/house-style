"""C8 debugging fixture: interval merging loses nested interval endpoints."""
from __future__ import annotations


def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    """Return merged [start, end] intervals sorted by start."""
    if not intervals:
        return []

    ordered = sorted(intervals, key=lambda item: item[0])
    merged: list[list[int]] = []
    current_start = ordered[0][0]
    current_end = ordered[0][1]

    for start, end in ordered[1:]:
        if start > current_end:
            merged.append([current_start, current_end])
            current_start = start
            current_end = end
        else:
            current_end = end

    merged.append([current_start, current_end])
    return merged


if __name__ == "__main__":
    sample = [[1, 10], [2, 3], [4, 5]]
    print(merge_intervals(sample))
