"""Share identical parser outcome distributions in a candidate forecast."""

PROJECTIONS = ("category", "features", "operations")


def compact_groups(groups):
    """Store each distinct distribution once per prefix."""
    indices = {}
    positions = {}
    distributions = []
    for group, outcomes in groups.items():
        key = tuple(tuple(sorted(outcomes[name].items())) for name in PROJECTIONS)
        position = positions.setdefault(key, len(distributions))
        if position == len(distributions):
            distributions.append(outcomes)
        indices[group] = position
    return {"group_indices": indices, "distributions": distributions}


def grouped_projection(row, names, projection):
    """Return the distributions and word assignments for one formal projection."""
    if "groups" in row:
        return (
            {group: values[projection] for group, values in row["groups"].items()},
            names,
        )
    indices = row["group_indices"]
    values = row["distributions"]
    if indices.keys() != set(names.values()) or any(
        type(index) is not int or not 0 <= index < len(values)
        for index in indices.values()
    ):
        raise ValueError("Invalid distribution indexes in candidate forecast.")
    return (
        {index: value[projection] for index, value in enumerate(values)},
        {word: indices[group] for word, group in names.items()},
    )
