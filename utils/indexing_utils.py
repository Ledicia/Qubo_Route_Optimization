from typing import Sequence, Union, Any, List

def _get_group_item(
    container: Sequence[List[int]],
    gi: int,
    n_groups: int,
) -> List[int]:
    """
    Return the route/group associated with group index gi. Supported conventions
      - 0-based list/tuple with length n_groups: container[0] is group 0, ..., container[n_groups - 1] is group n_groups - 1
      - 1-based list/tuple with dummy at index 0 and length n_groups + 1: container[1] is the first real group, ..., container[n_groups] is the last real group

    Parameters
      container (Sequence[list[int]]): Grouped/prerouted city lists.
      gi (int): Group id in {0, ..., n_groups - 1}.
      n_groups (int): Total number of groups.

    Returns
      list[int]: The group/route corresponding to gi.
    """
    if not (0 <= gi < n_groups):
        raise IndexError(f"gi must be in [0, {n_groups - 1}], got {gi}.")

    if len(container) == n_groups + 1:
        return container[gi + 1]

    if len(container) == n_groups:
        return container[gi]

    raise ValueError(
        f"Unsupported container length {len(container)}. "
        f"Expected {n_groups} (0-based) or {n_groups + 1} "
        f"(1-based with dummy at index 0)."
    )


def _get_budget_for_group(
    budgets: Union[float, int, Sequence[float]],
    gi: int,
    n_groups: int,
) -> float:
    """
    Return the pruning budget for group gi. Supported formats
      - scalar float/int:
          same budget for all groups
      - 0-based list/tuple with length n_groups
      - 1-based list/tuple with dummy at index 0 and length n_groups + 1
    """
    if not (0 <= gi < n_groups):
        raise IndexError(f"gi must be in [0, {n_groups - 1}], got {gi}.")

    if isinstance(budgets, (float, int)):
        return float(budgets)

    if len(budgets) == n_groups + 1:
        return float(budgets[gi + 1])

    if len(budgets) == n_groups:
        return float(budgets[gi])

    raise ValueError(
        f"Unsupported budgets length {len(budgets)}. "
        f"Expected a scalar, {n_groups} (0-based), or {n_groups + 1} "
        f"(1-based with dummy at index 0)."
    )