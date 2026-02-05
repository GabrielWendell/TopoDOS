# src/tda/ph0_eigenvalues.py

# PART VII  – PH₀ implementation for 1D eigenvalues
# PART VIII – PH₀ for TB spectra
# PART IX   – PH₀ for BCN spectra

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple
import csv

import numpy as np

try:
    from ripser import ripser
except ImportError:  # pragma: no cover
    ripser = None


#########################################################
### PART VII  – PH₀ implementation for 1D eigenvalues ###
#########################################################

@dataclass
class BettiCurve:
    """Container for a 0D Betti curve β₀(ε)."""
    eps_grid: np.ndarray  # shape (M,), filtration radii ε
    beta0: np.ndarray     # shape (M,), β₀(ε)


@dataclass
class PH0Result:
    """
    Result of PH₀ on a 1D eigenvalue set.

    Attributes
    ----------
    diagram : np.ndarray
        Array of shape (n_bars, 2) with [birth, death] pairs.
        Infinite deaths are truncated at max_scale.
    betti : BettiCurve
        Betti curve β₀(ε) on a regular grid.
    total_persistence : float
        α-total persistence (α = 1 by default).
    max_scale : float
        Maximum filtration radius used (for truncation).
    """
    diagram: np.ndarray
    betti: BettiCurve
    total_persistence: float
    max_scale: float


def _compute_ripser_ph0(
    eigs: np.ndarray,
    max_scale: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """
    Internal helper: run ripser on 1D eigenvalues and return PH₀ diagram.

    Parameters
    ----------
    eigs : array_like, shape (N,)
        Eigenvalues (energies).
    max_scale : float, optional
        Maximum filtration radius (Rips threshold). If None, use the range
        of the eigenvalues (max - min) times a small safety factor.

    Returns
    -------
    diagram0 : np.ndarray
        Array of shape (n_bars, 2) with [birth, death] pairs. Infinite deaths
        are kept as np.inf here; truncation is handled later.
    max_scale : float
        Filtration radius actually used.
    """
    if ripser is None:
        raise ImportError(
            "ripser is not installed. Please `pip install ripser` "
            "to use compute_ph0_eigs."
        )

    eigs = np.asarray(eigs, dtype=float).ravel()
    if eigs.size == 0:
        raise ValueError("compute_ph0_eigs: received empty eigenvalue array.")

    if max_scale is None:
        # Rips threshold in the same units as energies.
        L = float(eigs.max() - eigs.min())
        if L == 0.0:
            L = 1.0
        max_scale = 1.05 * L

    # ripser expects a point cloud of shape (N, d); here d = 1
    X = eigs.reshape(-1, 1)

    out = ripser(
        X,
        maxdim=0,       # only H0
        thresh=max_scale,
        distance_matrix=False,
    )
    diagram0 = out["dgms"][0]  # H0 diagram [birth, death]

    return np.asarray(diagram0, dtype=float), float(max_scale)


def betti_curve_from_diagram(
    diagram: np.ndarray,
    max_scale: float,
    n_grid: int = 200,
) -> BettiCurve:
    """
    Compute β₀(ε) from a PH₀ diagram by sampling on a regular grid.

    Parameters
    ----------
    diagram : np.ndarray, shape (n_bars, 2)
        [birth, death] pairs. Deaths may be np.inf (will be truncated).
    max_scale : float
        Maximum ε to consider; infinite deaths are truncated to this value.
    n_grid : int
        Number of grid points between 0 and max_scale.

    Returns
    -------
    BettiCurve
    """
    diag = np.asarray(diagram, dtype=float)
    births = diag[:, 0]
    deaths = diag[:, 1]

    # Truncate infinite deaths for the purpose of β₀.
    deaths = np.where(np.isfinite(deaths), deaths, max_scale)

    eps_grid = np.linspace(0.0, max_scale, n_grid)
    # β₀(ε) = number of intervals [b_i, d_i) with b_i <= ε < d_i
    beta = np.zeros_like(eps_grid)
    for i, eps in enumerate(eps_grid):
        beta[i] = np.sum((births <= eps) & (eps < deaths))

    return BettiCurve(eps_grid=eps_grid, beta0=beta)


def total_persistence_from_diagram(
    diagram: np.ndarray,
    max_scale: float,
    alpha: float = 1.0,
    include_infinite: bool = False,
) -> float:
    """
    Compute α-total persistence from a PH₀ diagram.

    Parameters
    ----------
    diagram : np.ndarray, shape (n_bars, 2)
        [birth, death] pairs. Deaths may be np.inf.
    max_scale : float
        Maximum scale; used to truncate infinite bars if include_infinite=True.
    alpha : float
        Exponent α in Σ (death - birth)^α.
    include_infinite : bool
        If True, include infinite bars with death replaced by max_scale.
        If False, infinite bars are ignored.

    Returns
    -------
    float
    """
    diag = np.asarray(diagram, dtype=float)
    births = diag[:, 0]
    deaths = diag[:, 1]

    finite_mask = np.isfinite(deaths)
    finite_lengths = np.maximum(0.0, deaths[finite_mask] - births[finite_mask])

    tp = np.sum(finite_lengths ** alpha)

    if include_infinite:
        inf_mask = ~finite_mask
        if np.any(inf_mask):
            inf_lengths = np.maximum(
                0.0,
                max_scale - births[inf_mask],
            )
            tp += np.sum(inf_lengths ** alpha)

    return float(tp)


def compute_ph0_eigs(
    eigs: np.ndarray,
    max_scale: Optional[float] = None,
    n_grid: int = 200,
    alpha: float = 1.0,
    include_infinite: bool = False,
) -> PH0Result:
    """
    Main user-facing function: compute PH₀ of a set of eigenvalues.

    Parameters
    ----------
    eigs : array_like, shape (N,)
        Eigenvalues (energies).
    max_scale : float, optional
        Maximum filtration radius. If None, set based on eigenvalue range.
    n_grid : int
        Number of samples for the Betti curve.
    alpha : float
        Exponent α for total persistence.
    include_infinite : bool
        Whether to include truncated infinite bars in total persistence.

    Returns
    -------
    PH0Result
        Contains the truncated diagram, Betti curve, total persistence, and
        the max_scale used.
    """
    diagram0, max_scale_used = _compute_ripser_ph0(eigs, max_scale=max_scale)

    # Build Betti curve
    betti = betti_curve_from_diagram(diagram0, max_scale=max_scale_used, n_grid=n_grid)

    # Compute α-total persistence
    tp = total_persistence_from_diagram(
        diagram0,
        max_scale=max_scale_used,
        alpha=alpha,
        include_infinite=include_infinite,
    )

    # For storage, we also truncate infinite deaths
    diag_trunc = np.copy(diagram0)
    diag_trunc[:, 1] = np.where(
        np.isfinite(diag_trunc[:, 1]),
        diag_trunc[:, 1],
        max_scale_used,
    )

    return PH0Result(
        diagram=diag_trunc,
        betti=betti,
        total_persistence=tp,
        max_scale=max_scale_used,
    )



######################################
### PART VIII – PH₀ for TB spectra ###
######################################

# -------------------------------------------------
# --------- Driver: TB Spectra Processing ---------
# -------------------------------------------------

def process_tb_spectra_for_ph0(
    spectra_dir: str | Path = "data/processed/theory_lab",
    out_dir: str | Path = "data/processed/tda/ph0_tb",
    summary_csv: str | Path = "data/processed/tda/tb_ph0_summary.csv",
    max_scale: float | None = None,
    alpha: float = 1.0,
    length_thresholds: Sequence[float] = (0.5, 1.0),
    n_grid: int = 200,
) -> None:
    """
    Loop over all TB eigenvalue files and compute PH₀ diagrams + summary metrics.

    Parameters
    ----------
    spectra_dir : str or Path
        Directory containing eigs_*.npz TB spectra.
    out_dir : str or Path
        Directory to store per-spectrum PH₀ files.
    summary_csv : str or Path
        Path to CSV summarizing PH₀ features across spectra.
    max_scale : float, optional
        Filtration max scale. If None, computed per spectrum based on eigenvalue range.
    alpha : float
        Exponent for total persistence.
    length_thresholds : sequence of float
        List of bar-length thresholds for counting “long bars”.
    n_grid : int
        Number of Betti-curve samples.
    """
    spectra_dir = Path(spectra_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = Path(summary_csv)
    length_thresholds = list(length_thresholds)

    rows = []
    # Adjust glob pattern if your filenames differ
    for spec_path in sorted(spectra_dir.glob("eigs_F*_lam*.npz")):
        data = np.load(spec_path)
        eigs = np.asarray(data["eigenvalues"], dtype=float)
        fib_index = int(data["fib_index"])
        N = int(data["N"])
        lam = float(data["lambda_strength"])
        t = float(data.get("t", 1.0))

        ph0 = compute_ph0_eigs(
            eigs,
            max_scale=max_scale,
            n_grid=n_grid,
            alpha=alpha,
            include_infinite=False,
        )

        births = ph0.diagram[:, 0]
        deaths = ph0.diagram[:, 1]
        lengths = np.maximum(0.0, deaths - births)
        max_len = float(lengths.max())
        mean_len = float(lengths.mean())

        # Count bars above length thresholds
        counts = {}
        for L in length_thresholds:
            key = f"n_bars_len_ge_{L:.2f}"
            counts[key] = int(np.sum(lengths >= L))

        # Save per-spectrum NPZ
        out_name = f"ph0_F{fib_index}_N{N}_lam{lam:.2f}.npz"
        out_path = out_dir / out_name
        np.savez(
            out_path,
            birth=births,
            death=deaths,
            eps_grid=ph0.betti.eps_grid,
            beta0=ph0.betti.beta0,
            total_persistence=ph0.total_persistence,
            max_scale=ph0.max_scale,
            fib_index=fib_index,
            N=N,
            lambda_strength=lam,
            t=t,
        )

        row = {
            "fib_index": fib_index,
            "N": N,
            "lambda_strength": lam,
            "t": t,
            "total_persistence": ph0.total_persistence,
            "max_bar_length": max_len,
            "mean_bar_length": mean_len,
            "ph0_file": str(out_path),
        }
        row.update(counts)
        rows.append(row)

    # Write summary CSV
    if rows:
        fieldnames = list(rows[0].keys())
        summary_csv.parent.mkdir(parents=True, exist_ok=True)
        with summary_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)



#######################################
### PART IX   – PH₀ for BCN spectra ###
#######################################

# -----------------------------------------
# --------- Interface for BCN PH₀ ---------
# -----------------------------------------

def compute_ph0_for_bcn_system(
    system_id: str,
    eigs_dir: str | Path = "data/processed/materials_lab",
    max_scale: float | None = None,
    alpha: float = 1.0,
    n_grid: int = 200,
    include_infinite: bool = False,
) -> PH0Result:
    """
    Compute PH₀ for a BCN system, given its eigenvalues.

    This expects a file named `eigs_bcn_{system_id}.npz` in `eigs_dir`, with
    at least an `eigenvalues` array.

    Parameters
    ----------
    system_id : str
        Identifier of the BCN system (e.g. 'Fibo_seq_2').
    eigs_dir : str or Path
        Directory where BCN eigenvalue NPZ files are stored.
        Expected pattern: eigs_bcn_{system_id}.npz
    max_scale : float, optional
        Maximum filtration radius (Rips threshold). If None, it will be
        chosen automatically from the eigenvalue range.
    alpha : float
        Exponent for α-total persistence.
    n_grid : int
        Number of points in the Betti-curve sampling grid.
    include_infinite : bool
        Whether to include truncated infinite bars in total persistence.

    Returns
    -------
    PH0Result
    """
    eigs_dir = Path(eigs_dir)
    eigs_path = eigs_dir / f"eigs_bcn_{system_id}.npz"

    if not eigs_path.exists():
        raise FileNotFoundError(
            f"BCN eigenvalue file not found for system_id={system_id!r} at {eigs_path}"
        )

    data = np.load(eigs_path)
    if "eigenvalues" not in data:
        raise KeyError(
            f"'eigenvalues' array not found inside {eigs_path}. "
            "BCN eigs NPZ files must store an 'eigenvalues' array."
        )

    eigs = np.asarray(data["eigenvalues"], dtype=float).ravel()

    return compute_ph0_eigs(
        eigs,
        max_scale=max_scale,
        n_grid=n_grid,
        alpha=alpha,
        include_infinite=include_infinite,
    )
