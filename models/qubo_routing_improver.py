# --------------------------------------------------
# Route improvement classical algorithm
# --------------------------------------------------

from __future__ import annotations

from typing import List, Sequence, Tuple
import numpy as np


def route_cost(
    route: Sequence[int],
    t_ij: np.ndarray,
    t_ti: np.ndarray,
) -> float:
    """
    Compute the total travel cost of a route.

    The route is assumed to start and end at the origin:
        origin -> first city -> ... -> last city -> origin

    Parameters
    route (Sequence[int]): Ordered sequence of city indices.
    t_ij (np.ndarray): Pairwise travel-time/cost matrix of shape (P, P), where
                       t_ij[a, b] is the travel cost from city a to city b.
    t_ti (np.ndarray): Origin-to-city travel-time/cost vector of shape (P,).
                       It is also reused for the return trip from the last city back to the origin.

    Returns
        float: Total route cost, including:
            - travel from origin to first city (t_ti)
            - travel between consecutive cities (t_ij)
            - return from last city to origin 
    """

    # Cost from origin to first city
    cost: float = float(t_ti[route[0]])

    # Cost between consecutive cities
    for i in range(len(route) - 1):
        cost += float(t_ij[route[i], route[i + 1]])

    # Cost from last city back to origin
    cost += float(t_ti[route[-1]])

    return cost


def two_opt(
    route: Sequence[int],
    t_ij: np.ndarray,
    t_ti: np.ndarray,
) -> Tuple[List[int], float]:
    """
    Improve a route using the classical 2-opt local search heuristic
        - 2-opt only tests reversing full segments of the route (not all permutations).
        - E.g.:
            - i = 1, j = 3:
                - Route: 1 -> 2 -> 3 -> 4 -> ... -> n
                - Segment considered for reversal: 1 -> 2 -> 3
                    - 2-opt tests: 1 -> 3 -> 2 -> ... vs 1 -> 2 -> 3 -> ...
                                   It checks whether reversing that segment improves the route cost.
            - i = 1, j = 4:
                - Route: 1 -> 2 -> 3 -> 4 -> 5 -> ... -> n
                - Segment considered for reversal: 1 -> 2 -> 3 -> 4
                    - 2-opt tests: 1 -> 4 -> 3 -> 2 -> ... vs 1 -> 2 -> 3 -> 4 -> ...
                    - 2-opt does NOT test: 1 -> 2 -> 4 -> 3 -> ... or 1 -> 3 -> 4 -> 2 -> ...
                - Route 1 -> 3 -> 2 -> 4 -> 5 -> ... -> n (if the previous move changed the route)
                - Segment considered for reversal: 1 -> 3 -> 2 -> 4
                    - 2-opt tests: 1 -> 4 -> 2 -> 3 -> ... vs 1 -> 3 -> 2 -> 4 -> ...
                                   2-opt works from that new current route.
                    - 2-opt does NOT test: 1 -> 2 -> 4 -> 3 -> ... or 1 -> 3 -> 4 -> 2 -> ...
    Important:
    - More complex reorderings may appear after several iterations, but this is NOT guaranteed.
    - The algorithm may get stuck in a local optimum.
    
    What the algorithm does:
    - Iteratively tries reversing route segments
    - Keeps the change only if it reduces total cost
    - Helps remove crossings and improve route locally

    Parameters
        route (Sequence[int]): Initial ordered route as a sequence of city indices.
        t_ij (np.ndarray): Pairwise travel-time/cost matrix of shape (P, P).
        t_ti (np.ndarray): Origin-to-city travel-time/cost vector of shape (P,).
                           Also reused for the return trip to the origin.

    Returns
        Tuple[List[int], float]:
            - best_route (List[int]): Locally optimized route after 2-opt improvements.
            best_cost (float): Total cost of the optimized route.
    """

    # Start from the current route as the best known solution
    best_route: List[int] = list(route)
    best_cost: float = route_cost(best_route, t_ij, t_ti)

    improved: bool = True

    # Keep searching until no further local improvement is found
    while improved:
        improved = False

        # Try all segment reversals (i, j) excluding start:
        # E.g. If there are n cities it tries the following segments:
        #   (1,2), (1,3), ..., (1,n)
        #   (2,3), ..., (2,n)
        #   ...
        for i in range(1, len(best_route) - 2):
            for j in range(i + 1, len(best_route)):

                # Reversing a segment of length 1 (e.g. (1,2)) changes nothing (Going from 1->2 is the same as going to 2->1)
                if j - i == 1:
                    continue

                # Candidate route obtained by reversing the segment [i:j)
                new_route: List[int] = best_route.copy()
                new_route[i:j] = best_route[j - 1:i - 1:-1]

                # Evaluate the candidate route
                new_cost: float = route_cost(new_route, t_ij, t_ti)

                # Accept the change if it improves the route cost
                if new_cost < best_cost:
                    best_route = new_route
                    best_cost = new_cost
                    improved = True

    return best_route, best_cost


def improve_all_routes(
    routes: Sequence[Sequence[int]],
    t_ij: np.ndarray,
    t_ti: np.ndarray,
) -> List[List[int]]:
    """
    Apply 2-opt improvement independently to all routes.

    Parameters
        routes (Sequence[Sequence[int]]): Collection of routes, where each route is an ordered sequence of city indices.
        t_ij (np.ndarray): Pairwise travel-time/cost matrix of shape (P, P).
        t_ti (np.ndarray): Origin-to-city travel-time/cost vector of shape (P,).
                           Also reused for the return trip to the origin.

    Returns
        List[List[int]]: List of improved routes, one for each input route.
    """

    improved_routes: List[List[int]] = []

    for i, route in enumerate(routes):
        print("Improving route for group", i + 1)

        # Apply local 2-opt improvement to the current route
        new_route, cost = two_opt(route, t_ij, t_ti)

        print("Improved cost:", cost)

        improved_routes.append(new_route)

    return improved_routes