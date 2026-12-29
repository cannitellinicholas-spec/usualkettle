def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    # BUG: fails on unsorted input, nested intervals, touching intervals, and empty list
    out = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = out[-1]
        if s < pe:
            out[-1] = (ps, e)
        else:
            out.append((s, e))
    return out
