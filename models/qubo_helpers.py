"""
Utilities for building and solving QUBO models.

This module contains reusable helper functions shared across
clustering, routing, and pruning code.

It intentionally excludes problem-specific logic such as:
- Hamiltonian builders for a specific phase
- phase-specific variable naming
- lambda estimation strategies
- calibration policies

Those should remain in their corresponding phase modules for
clarity, reproducibility, and easier mathematical traceability.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import dimod
import numpy as np


# =============================================================
# QUBO dictionary utilities
# =============================================================
def add_qubo_term(
    Q: Dict[Tuple[int, int], float],
    i: int,
    j: int,
    value: float,
) -> None:
    """
    Add a value to a QUBO coefficient stored in dictionary form.
    When building a QUBO as a dictionary Q[(i, j)] = value, two important issues arise:
        1) Terms can be added multiple times
            Different parts of the Hamiltonian may contribute to the same pair (i, j),
            so we need to accumulate values instead of overwriting them.
            Example:
                - add_qubo_term(Q, 1, 2, 3.0)  # from constraint
                - add_qubo_term(Q, 1, 2, 5.0)  # from objective
                - Final result should be:
                    - Q[(1,2)] = 8.0  (values are accumulated, not overwritten)
        2) (i, j) and (j, i) are the same interaction because x_i * x_j = x_j * x_i
            To avoid duplicating the same term and prevent the dictionary 
            from treating (i, j) and (j, i) as different keys, always store
            the pair in sorted order: (min(i, j), max(i, j)).
    
    Add a value to a QUBO term (i, j) safely.
        - Ensures symmetry: (i, j) == (j, i)
        - Accumulates values instead of overwriting
        - Avoids duplicate entries when building the Hamiltonian

    Parameters
        Q (dict[tuple[int, int], float]): QUBO coefficient dictionary.
        i (int): First variable index.
        j (int): Second variable index.
        value (float): Value to add to the coefficient.
    """
    if i > j:
        i, j = j, i

    Q[(i, j)] = Q.get((i, j), 0.0) + value


# =============================================================
# BQM construction helpers
# =============================================================
def add_square_of_affine(
    bqm: dimod.BinaryQuadraticModel,
    terms: Sequence[tuple[Any, float]],
    const: float = 0.0,
    lambd: float = 1.0,
) -> None:
    """
    Add to a BinaryQuadraticModel the term: lambd * (sum_i a_i v_i + const)^2

    This is useful for constraints such as:
        - exactly one active variable
        - balanced assignment
        - affine penalties in general

    Parameters
        bqm (dimod.BinaryQuadraticModel): Target BQM to which the expression is added.
        terms (sequence[tuple[Any, float]]): Sequence of (variable, coefficient) pairs.
                                            v_i: binary variable which can be either 0 or 1
                                            a_i: coeficient (number)
        const (float, default=0.0): Constant term in the affine expression.
        lambd (float, default=1.0): Global multiplier of the squared penalty.

    Notes
        Since v_i is a binary variable, if v_i = 1 => v_i^2 = v_i, so:
            lambd * (sum_i a_i v_i + const)^2 =
                = lambd * [
                    sum_i a_i^2 v_i
                    + 2 sum_{i<j} a_i a_j v_i v_j
                    + 2 const sum_i a_i v_i
                    + const^2
                ]
                
    Example: 
        - So as to enforce x1 + x2 + x3 = 1, QUBO restriction needs to be written as a quadratic penalty (x1 + x2 + x3 - 1)^2
            - (x1 + x2 + x3 - 1)^2 =  x1 + x2 + x3 - 2x1 - 2x2 - 2x3 + 2*x1*x2 + 2*x1*x3 + 2*x2*x3 + 1
                - Linear terms: x1 + x2 + x3 - 2x1 - 2x2 - 2x3 = -x1 - x2 - x3
                - Quadratic terms: 2*x1*x2 + 2*x1*x3 + 2*x2*x3
                - Constant: +1
        - Mapping to add_square_of_affine:
            - add_square_of_affine(
                 bqm,
                 terms=[(x1, 1), (x2, 1), (x3, 1)],
                 const=-1,
                 lambd=5.0,
                )
        - In order to acomplish the same results without this helper:
            - LINEAR terms
                bqm.add_linear(x1, lambd * (-1))
                bqm.add_linear(x2, lambd * (-1))
                bqm.add_linear(x3, lambd * (-1))
            - QUADRATIC terms
                bqm.add_quadratic(x1, x2, lambd * 2)
                bqm.add_quadratic(x1, x3, lambd * 2)
                bqm.add_quadratic(x2, x3, lambd * 2)
            - CONSTANT (offset): bqm.offset += lambd * 1
    """
    # Linear contribution
    for v, a in terms:
        bqm.add_linear(v, lambd * (a * a + 2.0 * const * a))

    # Quadratic contribution
    for i in range(len(terms)):
        vi, ai = terms[i]
        for j in range(i + 1, len(terms)):
            vj, aj = terms[j]
            bqm.add_quadratic(vi, vj, lambd * 2.0 * ai * aj)

    # Constant offset
    bqm.offset += lambd * (const**2)


# =============================================================
# Solver helper
# =============================================================
def solve_qubo(
    Q_or_bqm: Dict[Tuple[int, int], float] | dimod.BinaryQuadraticModel,
    sampler: Any = None,
    num_reads: int = 10,
    num_sweeps: Optional[int] = None,
    beta_range: Optional[tuple[float, float]] = None,
    beta_schedule_type: Optional[str] = None,
    seed: Optional[int] = None,
):
    """
    Solve either a QUBO dictionary or a BinaryQuadraticModel.

    By default, this function uses neal's simulated annealing sampler.

    Parameters
        Q_or_bqm (dict or dimod.BinaryQuadraticModel): Problem to solve.
            If a dictionary is provided, it is first converted to a BQM.
        sampler (optional): Custom dimod-compatible sampler.
            If None, uses neal.SimulatedAnnealingSampler().
        num_reads (int, default=10): Number of independent annealing runs.
        num_sweeps (int | None, default=None): Number of sweeps per read.
        beta_range (tuple[float, float] | None, default=None): Optional beta range for annealing.
        beta_schedule_type (str | None, default=None): Optional annealing schedule type.
        seed (int | None, default=None): Optional random seed.

    Returns
        dimod.SampleSet: Sample set returned by the solver.
    """
    if sampler is None:
        import neal

        sampler = neal.SimulatedAnnealingSampler()

    if isinstance(Q_or_bqm, dimod.BinaryQuadraticModel):
        bqm = Q_or_bqm
    else:
        bqm = dimod.BinaryQuadraticModel.from_qubo(Q_or_bqm)

    sample_kwargs: Dict[str, Any] = {"num_reads": num_reads}

    if num_sweeps is not None:
        sample_kwargs["num_sweeps"] = num_sweeps
    if beta_range is not None:
        sample_kwargs["beta_range"] = beta_range
    if beta_schedule_type is not None:
        sample_kwargs["beta_schedule_type"] = beta_schedule_type
    if seed is not None:
        sample_kwargs["seed"] = seed

    return sampler.sample(bqm, **sample_kwargs)


# =============================================================
# Generic indexing helper
# =============================================================
def variable_index(city: int, group: int, n_groups: int) -> int:
    """
    Convert a pair (city, group) (2D variable) into a flat QUBO index. 
    This is needed because QUBO variables are 1D (x_k), while the model is naturally defined as x_{city, group}.
    Formula index = city * n_groups + group => there would be (n_cities x n_groups) variables
    Example:
       - (city=0, group=0) -> 0
       - (city=0, group=1) -> 1
       - (city=1, group=0) -> n_groups

    Parameters
        city (int): City index.
        group (int): Group index.
        n_groups (int): Total number of groups.

    Returns
        int: Flattened variable index.
    """
    return city * n_groups + group


# =============================================================
# Input validation helpers
# =============================================================
def _validate_routing_inputs(
    travel_time_matrix: np.ndarray,
    origin_time: np.ndarray,
    city_priority: Optional[np.ndarray] = None,
) -> int:
    """
    Validate routing input arrays and return the group size M.
    Raises ValueError if any input has an invalid shape.

    Parameters
        travel_time_matrix (np.ndarray): Square matrix of shape (M, M) with pairwise travel times.
        origin_time (np.ndarray): Vector of shape (M,) with origin-to-city travel times.
        city_priority (np.ndarray | None, default=None): Optional priority vector of shape (M,).

    Returns
        int: Group size M.
    """
    if travel_time_matrix.ndim != 2:
        raise ValueError("travel_time_matrix must be a 2D square array.")

    n_rows, n_cols = travel_time_matrix.shape
    if n_rows != n_cols:
        raise ValueError("travel_time_matrix must be square.")

    group_size = n_rows

    if origin_time.shape != (group_size,):
        raise ValueError(
            f"origin_time must have shape ({group_size},), got {origin_time.shape}."
        )

    if city_priority is not None and city_priority.shape != (group_size,):
        raise ValueError(
            f"city_priority must have shape ({group_size},), got {city_priority.shape}."
        )

    return group_size


# =============================================================
# Small array-format helpers
# =============================================================
def _as_vector(x: np.ndarray) -> np.ndarray:
    """
    Convert input into a 1D vector whenever possible.
    Useful for handling shapes such as:
        - (N, 1)
        - (1, N)

    Parameters
        x (np.ndarray): Input array.

    Returns
        np.ndarray: Flattened 1D vector of shape (N,)
    """
    x = np.asarray(x)

    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]

    if x.ndim != 1:
        x = x.reshape(-1)

    return x


def _as_column_vector(v: np.ndarray) -> np.ndarray:
    """
    Convert input into column shape (N, 1) whenever possible.

    Parameters
        v (np.ndarray): Input array.

    Returns
        np.ndarray: Column array of shape (N, 1) when applicable.
    """
    v = np.asarray(v, dtype=float)

    if v.ndim == 1:
        return v.reshape(-1, 1)

    if v.ndim == 2 and v.shape[0] == 1:
        return v.T

    return v


# =============================================================
# Sampling / statistics helpers
# =============================================================
def _percentile(x: np.ndarray, q: float) -> float:
    """
    Compute a robust percentile in [0, 1].

    Parameters
        x (np.ndarray): Input values.
        q (float): Percentile expressed in [0, 1].

    Returns
        float: Percentile value. Returns 0.0 if the input is empty.
    """
    x = np.asarray(x, dtype=float)

    if x.size == 0:
        return 0.0

    return float(np.percentile(x, 100.0 * q))