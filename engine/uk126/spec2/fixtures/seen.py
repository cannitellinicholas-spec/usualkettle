def first_duplicate(values):
    """Return first repeated element, or None."""
    seen = set()
    for x in values:
        if x in seen:
            return x
        seen.add(x)
    return None
