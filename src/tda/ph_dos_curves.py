# src/tda/ph_dos_curves.py

# PART X   – PH on DOS/IDOS curves
# PART XI  – Parameter–energy diagrams (“butterflies”)
# PART XII – PH feature extraction


from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from ripser import ripser
except ImportError:  # pragma: no cover
    ripser = None

# Reuse PH0 helpers from eigenvalue module
from .ph0_eigenvalues import (
    BettiCurve,
    PH0Result,
    betti_curve_from_diagram,
    total_persistence_from_diagram,
)



######################################
### PART X – PH on DOS/IDOS curves ###
######################################

@dataclass
class CurvePHResult:
    """
    PH result for a 2D point cloud (e.g. DOS graph or spectral butterfly).

    Attributes
    ----------
    diagrams : dict[int, np.ndarray]
        Maps homological dimension k to a (n_bars, 2) array of [birth, death].
    betti_curves : dict[int, BettiCurve]
        Betti curves β_k(ε) for each dimension present.
    total_persistence : dict[int, float]
        α-total persistence for each dimension (α may be stored separately).
    max_scale : float
        Maximum filtration scale used (Rips threshold or derived).
    """
    diagrams: Dict[int, np.ndarray]
    betti_curves: Dict[int, BettiCurve]
    total_persistence: Dict[int, float]
    max_scale: float


# ----------------------------------------------------------------
# --------- Internal Helper : Lower-star PH₀ on 1D Array ---------
# ----------------------------------------------------------------

def _lower_star_ph0_1d(f_vals: np.ndarray) -> np.ndarray:
    """
    Compute 0D persistence diagram of a 1D discrete function using a
    lower-star filtration on the vertex values.

    Parameters
    ----------
    f_vals : np.ndarray, shape (M,)
        Function values f(E_i) on a 1D grid (order = connectivity).

    Returns
    -------
    diag : np.ndarray, shape (n_bars, 2)
        [birth, death] for each 0D bar. Infinite bars have death = np.inf.
    """
    f_vals = np.asarray(f_vals, dtype=float).ravel()
    n = f_vals.size
    if n == 0:
        return np.zeros((0, 2), dtype=float)

    # Sort vertex indices by function value (increasing)
    order = np.argsort(f_vals)

    parent = np.arange(n, dtype=int)  # union-find parent
    birth = np.zeros(n, dtype=float)  # birth time for component representatives
    active = np.zeros(n, dtype=bool)  # has this vertex been added?

    def find(i: int) -> int:
        # Path-compressed find
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    diag: List[Tuple[float, float]] = []

    for idx in order:
        fi = f_vals[idx]
        active[idx] = True
        parent[idx] = idx
        birth[idx] = fi

        # Check 1D neighbours (idx-1, idx+1)
        for nb in (idx - 1, idx + 1):
            if nb < 0 or nb >= n or not active[nb]:
                continue

            root_i = find(idx)
            root_j = find(nb)
            if root_i == root_j:
                continue

            # Older component (smaller birth) survives; younger dies at current fi
            if birth[root_i] <= birth[root_j]:
                older, younger = root_i, root_j
            else:
                older, younger = root_j, root_i

            diag.append((birth[younger], fi))
            parent[younger] = older
            birth[older] = min(birth[older], birth[younger])

    # Remaining components → infinite bars
    for i in range(n):
        root = find(i)
        if root == i:  # representative
            diag.append((birth[root], np.inf))

    return np.asarray(diag, dtype=float)


# ----------------------------------------------------------------
# --------- Internal Helper : Lower-star PH₀ on 1D Array ---------
# ----------------------------------------------------------------

def compute_ph0_sublevel_dos(
    energies: np.ndarray,
    values: np.ndarray,
    max_scale: Optional[float] = None,
    n_grid: int = 200,
    alpha: float = 1.0,
    include_infinite: bool = False,
) -> PH0Result:
    """
    Compute PH₀ of a DOS/IDOS curve via lower-star filtration on f(E).

    Parameters
    ----------
    energies : array_like, shape (M,)
        Energy grid E_i (not used directly in the filtration, except to sort).
    values : array_like, shape (M,)
        Function values f(E_i): e.g. N_tot(E_i) for DOS, or IDOS(E_i).
    max_scale : float, optional
        Maximum function value to consider as filtration bound. If None, uses
        max(values).
    n_grid : int
        Number of sampling points for the Betti curve β₀(α).
    alpha : float
        Exponent α for total persistence Σ (death - birth)^α.
    include_infinite : bool
        Whether to include truncated infinite bars in total persistence.

    Returns
    -------
    PH0Result
        diagram: PH₀ diagram in value-space (birth, death in f-units),
        betti: Betti curve β₀(α), total_persistence, max_scale (≈ max f).
    """
    E = np.asarray(energies, dtype=float).ravel()
    f_vals = np.asarray(values, dtype=float).ravel()
    if E.size != f_vals.size:
        raise ValueError(
            f"E and f must have same length, got {E.size} and {f_vals.size}."
        )

    # Sort by energy so that adjacency is along the physical spectrum
    order = np.argsort(E)
    f_sorted = f_vals[order]

    diag = _lower_star_ph0_1d(f_sorted)

    if max_scale is None:
        max_scale = float(np.max(f_sorted))

    # Betti curve in α-space (vertical)
    betti = betti_curve_from_diagram(
        diag,
        max_scale=max_scale,
        n_grid=n_grid,
    )

    # α-total persistence in value-space
    tp = total_persistence_from_diagram(
        diag,
        max_scale=max_scale,
        alpha=alpha,
        include_infinite=include_infinite,
    )

    # Truncate infinite deaths for storage
    diag_trunc = np.copy(diag)
    diag_trunc[:, 1] = np.where(
        np.isfinite(diag_trunc[:, 1]),
        diag_trunc[:, 1],
        max_scale,
    )

    return PH0Result(
        diagram=diag_trunc,
        betti=betti,
        total_persistence=tp,
        max_scale=max_scale,
    )


# --------------------------------------------------------
# --------- Rips PH on DOS curves Embedded in ℝ² ---------
# --------------------------------------------------------

def compute_rips_ph_curve(
    points: np.ndarray,
    maxdim: int = 1,
    max_scale: Optional[float] = None,
    n_grid: int = 200,
    alpha: float = 1.0,
) -> CurvePHResult:
    """
    Compute Rips PH (up to maxdim) for a 2D point cloud.

    Parameters
    ----------
    points : np.ndarray, shape (N, 2)
        2D point cloud, e.g. (E, f(E)) for a DOS curve or (λ, E) for a butterfly.
    maxdim : int
        Maximum homology dimension to compute (typically 1).
    max_scale : float, optional
        Rips threshold (maximum ε). If None, use range of the data times a factor.
    n_grid : int
        Number of ε-samples for Betti curves.
    alpha : float
        Exponent α for total persistence.

    Returns
    -------
    CurvePHResult
    """
    if ripser is None:
        raise ImportError(
            "ripser is required for Rips PH. Please `pip install ripser`."
        )

    X = np.asarray(points, dtype=float)
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("points must have shape (N, 2).")

    if max_scale is None:
        # rough scale based on diameter of point cloud
        mins = X.min(axis=0)
        maxs = X.max(axis=0)
        diam = float(np.linalg.norm(maxs - mins))
        if diam == 0.0:
            diam = 1.0
        max_scale = 1.05 * diam

    out = ripser(
        X,
        maxdim=maxdim,
        thresh=max_scale,
        distance_matrix=False,
    )

    dgms = out["dgms"]  # list of diagrams: dgms[k] is H_k

    # Determine effective max_scale from diagrams if needed
    maxd = 0.0
    for dgm in dgms:
        if dgm.size > 0:
            maxd = max(maxd, float(np.nanmax(dgm[:, 1])))
    max_scale_used = max(max_scale, maxd)

    diagrams: Dict[int, np.ndarray] = {}
    betti_curves: Dict[int, BettiCurve] = {}
    total_persistence: Dict[int, float] = {}

    for k, dgm in enumerate(dgms):
        if dgm.size == 0:
            diag_k = np.zeros((0, 2), dtype=float)
        else:
            diag_k = np.asarray(dgm, dtype=float)

        # Truncate infinite deaths
        diag_trunc = np.copy(diag_k)
        diag_trunc[:, 1] = np.where(
            np.isfinite(diag_trunc[:, 1]),
            diag_trunc[:, 1],
            max_scale_used,
        )

        diagrams[k] = diag_trunc
        betti_curves[k] = betti_curve_from_diagram(
            diag_trunc,
            max_scale=max_scale_used,
            n_grid=n_grid,
        )
        total_persistence[k] = total_persistence_from_diagram(
            diag_trunc,
            max_scale=max_scale_used,
            alpha=alpha,
            include_infinite=False,
        )

    return CurvePHResult(
        diagrams=diagrams,
        betti_curves=betti_curves,
        total_persistence=total_persistence,
        max_scale=max_scale_used,
    )


# -------------------------------------------------------
# --------- Convenience Wrappers for DOS Curves ---------
# -------------------------------------------------------

def compute_rips_ph_dos(
    energies: np.ndarray,
    values: np.ndarray,
    **kwargs,
) -> CurvePHResult:
    """
    Convenience wrapper: build (E, f(E)) point cloud and run Rips PH.

    Parameters
    ----------
    energies : array_like
        Energy grid E_i.
    values : array_like
        DOS/IDOS values f(E_i).

    Returns
    -------
    CurvePHResult
    """
    E = np.asarray(energies, dtype=float).ravel()
    f = np.asarray(values, dtype=float).ravel()
    if E.size != f.size:
        raise ValueError("E and f must have the same length.")

    X = np.column_stack([E, f])
    return compute_rips_ph_curve(X, **kwargs)



#################################################
### Parameter–energy diagrams (“butterflies”) ###
#################################################

# -------------------------------------------------------
# --------- Building the Butterfly Point Cloud ---------
# -------------------------------------------------------

def assemble_butterfly_cloud(
    params: Sequence[float],
    eigs_list: Sequence[np.ndarray],
) -> np.ndarray:
    """
    Assemble a parameter–energy point cloud from eigenvalue data.

    Parameters
    ----------
    params : sequence of float
        Parameter values (e.g. λ) of length P.
    eigs_list : sequence of array_like
        eigs_list[k] is an array of eigenvalues at params[k].

    Returns
    -------
    X : np.ndarray, shape (N_total, 2)
        Point cloud with rows (param, eigenvalue).
    """
    if len(params) != len(eigs_list):
        raise ValueError(
            f"params and eigs_list must have same length; "
            f"got {len(params)} and {len(eigs_list)}."
        )

    xs = []
    ys = []
    for lam, eigs in zip(params, eigs_list):
        eigs_arr = np.asarray(eigs, dtype=float).ravel()
        xs.append(np.full_like(eigs_arr, lam))
        ys.append(eigs_arr)

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    X = np.column_stack([x, y])
    return X


# ---------------------------------------
# --------- PH on the Butterfly ---------
# ---------------------------------------

def compute_ph_butterfly(
    params: Sequence[float],
    eigs_list: Sequence[np.ndarray],
    maxdim: int = 1,
    **kwargs,
) -> CurvePHResult:
    """
    Compute Rips PH for a spectral butterfly built from (param, eigenvalue) pairs.

    Parameters
    ----------
    params : sequence of float
        Parameter values.
    eigs_list : sequence of array_like
        Eigenvalues at each parameter.
    maxdim : int
        Maximum homology dimension to compute (0 or 1).

    Returns
    -------
    CurvePHResult
    """
    cloud = assemble_butterfly_cloud(params, eigs_list)
    return compute_rips_ph_curve(cloud, maxdim=maxdim, **kwargs)



########################################
### PART XII – PH feature extraction ###
########################################

# -------------------------------------------------------------
# --------- Bar-length Statistics and Long-bar Counts ---------
# -------------------------------------------------------------

def bar_lengths(
    diagram: np.ndarray,
    max_scale: float,
    ignore_infinite: bool = True,
) -> np.ndarray:
    """
    Compute bar lengths from a diagram with births/deaths.

    Parameters
    ----------
    diagram : np.ndarray, shape (n_bars, 2)
        [birth, death] pairs.
    max_scale : float
        Truncation value for infinite bars.
    ignore_infinite : bool
        If True, ignore infinite bars entirely; otherwise treat them as
        having death = max_scale.

    Returns
    -------
    lengths : np.ndarray
    """
    dgm = np.asarray(diagram, dtype=float)
    births = dgm[:, 0]
    deaths = dgm[:, 1]

    finite = np.isfinite(deaths)
    if ignore_infinite:
        L = deaths[finite] - births[finite]
    else:
        deaths_eff = np.where(finite, deaths, max_scale)
        L = deaths_eff - births

    return np.maximum(0.0, L)


# ---------------------------------------
# --------- Statistics + Counts ---------
# ---------------------------------------

def bar_statistics(
    diagram: np.ndarray,
    max_scale: float,
    ignore_infinite: bool = True,
) -> dict:
    """
    Basic statistics of bar lengths: mean, var, skew, max, count.

    Returns
    -------
    stats : dict
        Keys: n_bars, mean_len, var_len, skew_len, max_len.
    """
    L = bar_lengths(diagram, max_scale, ignore_infinite=ignore_infinite)
    n = int(L.size)
    if n == 0:
        return {
            "n_bars": 0,
            "mean_len": 0.0,
            "var_len": 0.0,
            "skew_len": 0.0,
            "max_len": 0.0,
        }

    mean = float(L.mean())
    var = float(L.var())
    # simple skewness estimator
    if var > 0.0:
        std = np.sqrt(var)
        skew = float(np.mean(((L - mean) / std) ** 3))
    else:
        skew = 0.0
    max_len = float(L.max())

    return {
        "n_bars": n,
        "mean_len": mean,
        "var_len": var,
        "skew_len": skew,
        "max_len": max_len,
    }


def count_long_bars(
    diagram: np.ndarray,
    max_scale: float,
    thresholds: Sequence[float],
    ignore_infinite: bool = True,
) -> dict:
    """
    Count bars with length ≥ given thresholds.

    Parameters
    ----------
    thresholds : sequence of float
        Length thresholds.

    Returns
    -------
    counts : dict
        Keys: f"n_bars_len_ge_{L}" with integer counts.
    """
    L = bar_lengths(diagram, max_scale, ignore_infinite=ignore_infinite)
    counts = {}
    for thr in thresholds:
        key = f"n_bars_len_ge_{thr:.3f}"
        counts[key] = int(np.sum(L >= thr))
    return counts


# -------------------------------------------------------------
# --------- Simple Persistence Silhouette / Landscape ---------
# -------------------------------------------------------------

def persistence_silhouette(
    diagram: np.ndarray,
    t_grid: np.ndarray,
    max_scale: float,
    ignore_infinite: bool = True,
    p: float = 1.0,
) -> np.ndarray:
    """
    Compute a simple persistence silhouette on a grid.

    Parameters
    ----------
    diagram : np.ndarray, shape (n_bars, 2)
        [birth, death] pairs.
    t_grid : np.ndarray, shape (M,)
        Grid of parameter values where the silhouette is evaluated.
        For DOS sublevel PH, this is in value-space (α); for Rips, in ε-space.
    max_scale : float
        Used to truncate infinite bars.
    ignore_infinite : bool
        If True, ignore infinite bars; otherwise truncate at max_scale.
    p : float
        Exponent p for the weights w_i = (length_i)^p.

    Returns
    -------
    silhouette : np.ndarray, shape (M,)
    """
    dgm = np.asarray(diagram, dtype=float)
    births = dgm[:, 0]
    deaths = dgm[:, 1]

    finite = np.isfinite(deaths)
    if ignore_infinite:
        births = births[finite]
        deaths = deaths[finite]

    deaths_eff = np.where(np.isfinite(deaths), deaths, max_scale)
    lengths = np.maximum(0.0, deaths_eff - births)
    if births.size == 0:
        return np.zeros_like(t_grid, dtype=float)

    w = lengths ** p
    w_sum = float(w.sum())
    if w_sum == 0.0:
        w = np.ones_like(lengths)
        w_sum = float(w.size)

    t_grid = np.asarray(t_grid, dtype=float)
    sil = np.zeros_like(t_grid, dtype=float)

    # Naive implementation: O(n_bars * n_grid)
    for j, t in enumerate(t_grid):
        # tent heights at t
        left = t - births
        right = deaths_eff - t
        h = np.maximum(0.0, np.minimum(left, right))
        sil[j] = float(np.sum(w * h) / w_sum)

    return sil


# ------------------------------------------------
# --------- PH Feature Vector per System ---------
# ------------------------------------------------

def ph_feature_vector(
    diagram: np.ndarray,
    max_scale: float,
    dim_label: str,
    thresholds: Sequence[float] = (0.1, 0.2, 0.5),
    n_silhouette: int = 50,
) -> dict:
    """
    Build a basic PH feature vector from a single diagram.

    Returns
    -------
    feats : dict
        Keys are prefixed by dim_label (e.g. 'H0_dos', 'H1_butterfly').
    """
    stats = bar_statistics(diagram, max_scale)
    counts = count_long_bars(diagram, max_scale, thresholds)
    t_grid = np.linspace(0.0, max_scale, n_silhouette)
    silhouette = persistence_silhouette(diagram, t_grid, max_scale)

    feats = {}
    prefix = f"{dim_label}_"

    # stats
    for key, val in stats.items():
        feats[prefix + key] = val

    # counts
    for key, val in counts.items():
        feats[prefix + key] = val

    # silhouette samples
    for i, val in enumerate(silhouette):
        feats[f"{prefix}sil_{i:03d}"] = float(val)

    return feats
