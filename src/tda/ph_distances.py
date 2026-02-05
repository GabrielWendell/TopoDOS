# src/tda/ph_distances.py

# PART XIII – PH distance analysis + MDS map


from __future__ import annotations
import numpy as np

try:
    from gudhi.wasserstein import wasserstein_distance
except Exception as e:
    wasserstein_distance = None

def _as_diag(diag) -> np.ndarray:
    diag = np.asarray(diag, dtype=float)
    if diag.ndim != 2 or diag.shape[1] != 2:
        raise ValueError("diagram must be array-like of shape (n,2)")
    return diag

def wasserstein(diagA, diagB, p: int = 1, internal_p: int = 2, order: float = np.inf) -> float:
    """
    p-Wasserstein distance between diagrams using Gudhi.
    order = np.inf uses L_infty point metric (typical for PD distances).
    """
    if wasserstein_distance is None:
        raise ImportError("gudhi not available; install gudhi to use wasserstein distances")
    A = _as_diag(diagA)
    B = _as_diag(diagB)
    return float(wasserstein_distance(A, B, order=order, internal_p=internal_p, p=p))

def betti_curve_L1(eps: np.ndarray, bA: np.ndarray, bB: np.ndarray) -> float:
    eps = np.asarray(eps, dtype=float)
    bA = np.asarray(bA, dtype=float)
    bB = np.asarray(bB, dtype=float)
    if eps.shape != bA.shape or eps.shape != bB.shape:
        raise ValueError("eps, bA, bB must have same shape")
    return float(np.trapz(np.abs(bA - bB), eps))
