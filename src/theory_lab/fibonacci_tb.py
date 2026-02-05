# src/theory_lab/fibonacci_tb.py

# PART I   – Fibonacci TB Hamiltonian
# PART II  – Spectral computations and storage
# PART III – DOS and IDOS for 1D TB spectra
# PART IV  – Preliminary fractal inspection

# PART V   – Classical descriptors for 1D Fibonacci TB
# PART VI  – Classical descriptors for BCN

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
from pathlib import Path
import numpy as np
import csv


#########################################
### PART I – Fibonacci TB Hamiltonian ###
#########################################

# --------- Fibonacci Utilities ---------

def fibonacci_numbers_up_to_index(k: int) -> np.ndarray:
    """
    Return Fibonacci numbers F_1,...,F_k as a 1D numpy array.
    F_1 = 1, F_2 = 1.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if k == 1:
        return np.array([1], dtype=int)
    F = [1, 1]
    while len(F) < k:
        F.append(F[-1] + F[-2])
    return np.array(F[:k], dtype=int)


def fibonacci_word_iter(n: int,
                        seed: str = "A",
                        subst: dict[str, str] | None = None) -> str:
    """
    Apply the Fibonacci substitution n times to a seed word.
    Default substitution: A -> AB, B -> A.
    """
    if subst is None:
        subst = {"A": "AB", "B": "A"}
    if n < 0:
        raise ValueError("n must be >= 0")
    w = seed
    for _ in range(n):
        w = "".join(subst[ch] for ch in w)
    return w


def fibonacci_word_for_size_index(k: int,
                                  seed: str = "A",
                                  subst: dict[str, str] | None = None) -> str:
    """
    Return a Fibonacci word whose length is exactly F_k, by
    iterating substitutions until the word is long enough and then
    cutting a prefix.

    Parameters
    ----------
    k : int
        Fibonacci index (F_k will be the system size).
    """
    F = fibonacci_numbers_up_to_index(k)
    target_len = int(F[k - 1])  # F_k

    if subst is None:
        subst = {"A": "AB", "B": "A"}

    w = seed
    while len(w) < target_len:
        w = "".join(subst[ch] for ch in w)

    return w[:target_len]



# ----------------------------------------
# --------- Hamiltonian Building ---------
# ----------------------------------------
@dataclass
class FibonacciTBParams:
    """
    Parameters for a 1D Fibonacci tight-binding chain (onsite model).
    """
    fib_index: int           # index k so that N = F_k
    lambda_strength: float   # dimensionless contrast ΔV / t
    t: float = 1.0           # hopping amplitude
    periodic: bool = False   # only affects dense-matrix builder


def build_onsite_potential(word: str, lambda_strength: float, t: float = 1.0) -> np.ndarray:
    """
    Map a Fibonacci word over {A,B} to onsite potentials ε_i.

    ε_i = + (λ t)/2 for A, and - (λ t)/2 for B.
    """
    v_A = +0.5 * lambda_strength * t
    v_B = -0.5 * lambda_strength * t

    eps = np.empty(len(word), dtype=float)
    for i, ch in enumerate(word):
        if ch == "A":
            eps[i] = v_A
        elif ch == "B":
            eps[i] = v_B
        else:
            raise ValueError(f"Unexpected symbol {ch!r} in word; expected 'A' or 'B'")
    return eps


def build_tridiagonal_hamiltonian(params: FibonacciTBParams) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Build the tridiagonal representation (diag, offdiag) of the Fibonacci TB Hamiltonian.

    Returns
    -------
    diag : np.ndarray
        Main diagonal ε_i.
    offdiag : np.ndarray
        Off-diagonal entries (super/sub-diagonal), all equal to -t for open boundaries.
    meta : dict
        Metadata: N, fib_index, lambda_strength, t, periodic, word.
    """
    # Generate Fibonacci word for the requested size
    word = fibonacci_word_for_size_index(params.fib_index)
    N = len(word)

    diag = build_onsite_potential(word, params.lambda_strength, t=params.t)
    offdiag = -params.t * np.ones(N - 1, dtype=float)  # open chain: no wrap-around

    meta = {
        "N": N,
        "fib_index": params.fib_index,
        "lambda_strength": params.lambda_strength,
        "t": params.t,
        "periodic": params.periodic,
        "word": word,
        "model": "onsite",
    }

    return diag, offdiag, meta



# ------------------------------------------
# --------- Diagonalization Helper ---------
# ------------------------------------------
try:
    from scipy.linalg import eigh_tridiagonal
    _HAS_SCIPY = True
except Exception:  # ImportError or others
    _HAS_SCIPY = False


def diagonalize_tridiagonal(diag: np.ndarray,
                            offdiag: np.ndarray,
                            use_scipy: bool | None = None) -> np.ndarray:
    """
    Compute eigenvalues of a real symmetric tridiagonal Hamiltonian.

    Parameters
    ----------
    diag : np.ndarray
        Main diagonal.
    offdiag : np.ndarray
        Offdiagonal (length N-1).
    use_scipy : bool or None
        If True, require scipy.linalg.eigh_tridiagonal.
        If False, build a dense matrix and use np.linalg.eigh.
        If None, use SciPy if available, else dense fallback.

    Returns
    -------
    evals : np.ndarray
        Sorted eigenvalues (ascending).
    """
    diag = np.asarray(diag, dtype=float)
    offdiag = np.asarray(offdiag, dtype=float)

    if use_scipy is None:
        use_scipy = _HAS_SCIPY

    if use_scipy and _HAS_SCIPY:
        evals = eigh_tridiagonal(diag, offdiag, eigvals_only=True)
    else:
        # Dense fallback
        N = diag.size
        H = np.zeros((N, N), dtype=float)
        np.fill_diagonal(H, diag)
        i = np.arange(N - 1)
        H[i, i + 1] = offdiag
        H[i + 1, i] = offdiag
        evals = np.linalg.eigh(H)[0]

    return np.sort(evals)



###################################################
### PART II – Spectral computations and storage ###
###################################################

# ---------------------------
# --------- Helpers ---------
# ---------------------------

def default_size_indices() -> list[int]:
    """
    Default Fibonacci indices for system sizes:
    k = 6,...,12  => N = F_k = 8,...,144
    """
    return list(range(6, 13))  # [6,7,8,9,10,11,12]

def default_lambda_grid() -> np.ndarray:
    """
    Default grid of λ = ΔV / t values for the onsite model.
    """
    return np.linspace(0.5, 3.0, 11)  # 11 values from 0.5 to 3.0


# ----------------------------------
# --------- Storage Scheme ---------
# ----------------------------------

def save_spectrum(evals: np.ndarray,
                  diag: np.ndarray,
                  offdiag: np.ndarray,
                  meta: dict,
                  out_dir: str | Path) -> Path:
    """
    Save eigenvalues and metadata in a compressed .npz file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    k = meta["fib_index"]
    lam = meta["lambda_strength"]

    filename = f"eigs_f{k:02d}_lam{lam:.3f}.npz"
    path = out_dir / filename

    np.savez_compressed(
        path,
        eigenvalues=np.asarray(evals, dtype=float),
        diag=np.asarray(diag, dtype=float),
        offdiag=np.asarray(offdiag, dtype=float),
        N=int(meta["N"]),
        fib_index=int(meta["fib_index"]),
        lambda_strength=float(meta["lambda_strength"]),
        t=float(meta["t"]),
        model=str(meta.get("model", "onsite")),
        word=np.array(list(meta.get("word", "")), dtype="U1"),
    )
    return path

# ---------------------------------------------
# --------- High-level Sweep Function ---------
# ---------------------------------------------

def sweep_spectra_onsite(
    fib_indices: list[int] | None = None,
    lambda_grid: np.ndarray | None = None,
    t: float = 1.0,
    out_dir: str | Path = "data/processed/theory_lab",
    use_scipy: bool | None = None,
) -> list[Path]:
    """
    Compute eigenvalue spectra for a grid of Fibonacci sizes and λ values
    for the onsite Fibonacci TB model, and save results as .npz files.

    Parameters
    ----------
    fib_indices : list[int] or None
        Fibonacci indices k such that N = F_k is the system size.
        If None, defaults to [6,7,8,9,10,11,12].
    lambda_grid : np.ndarray or None
        Array of λ = ΔV/t values to simulate.
        If None, uses default_lambda_grid().
    t : float
        Hopping amplitude.
    out_dir : str or Path
        Directory where the .npz files will be stored.
    use_scipy : bool or None
        Passed to diagonalize_tridiagonal().

    Returns
    -------
    paths : list[Path]
        List of output file paths created.
    """
    if fib_indices is None:
        fib_indices = default_size_indices()
    if lambda_grid is None:
        lambda_grid = default_lambda_grid()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []

    for k in fib_indices:
        for lam in lambda_grid:
            params = FibonacciTBParams(
                fib_index=int(k),
                lambda_strength=float(lam),
                t=float(t),
                periodic=False,
            )
            diag, offdiag, meta = build_tridiagonal_hamiltonian(params)
            evals = diagonalize_tridiagonal(diag, offdiag, use_scipy=use_scipy)
            meta["N"] = diag.size  # ensure N is set
            path = save_spectrum(evals, diag, offdiag, meta, out_dir=out_dir)
            saved_paths.append(path)

    return saved_paths


#################################################
### PART III – DOS and IDOS for 1D TB spectra ###
#################################################

# -------------------------------------------------
# --------- DOS from Discrete Eigenvalues ---------
# -------------------------------------------------

def make_energy_grid(E_min: float = -4.0,
                     E_max: float = 4.0,
                     n_E: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct a fixed energy grid (bin centers and edges) for DOS.

    Returns
    -------
    E_centers : np.ndarray
        Length-n_E array of bin centers.
    edges : np.ndarray
        Length-(n_E+1) array of bin edges.
    """
    edges = np.linspace(E_min, E_max, n_E + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, edges


def eigenvalues_to_dos(evals: np.ndarray,
                       E_centers: np.ndarray,
                       edges: np.ndarray,
                       norm: str = "prob") -> np.ndarray:
    """
    Convert a set of eigenvalues to a DOS histogram on a fixed grid.

    Parameters
    ----------
    evals : np.ndarray
        1D array of eigenvalues.
    E_centers : np.ndarray
        Bin centers (as from make_energy_grid()).
    edges : np.ndarray
        Bin edges (as from make_energy_grid()).
    norm : {"prob", "states"}
        - "prob": DOS integrates to 1.
        - "states": DOS integrates to N (number of eigenvalues).

    Returns
    -------
    dos : np.ndarray
        DOS evaluated at E_centers.
    """
    evals = np.asarray(evals, dtype=float)
    hist, _ = np.histogram(evals, bins=edges)
    dE = edges[1] - edges[0]
    N = evals.size

    if norm == "prob":
        dos = hist.astype(float) / (N * dE)
    elif norm == "states":
        dos = hist.astype(float) / dE
    else:
        raise ValueError("norm must be 'prob' or 'states'")

    # hist is length n_E, same as centers
    if dos.shape[0] != E_centers.shape[0]:
        raise RuntimeError("DOS length mismatch with E_centers")

    return dos


# -------------------------------------------------
# --------- IDOS via Cumulative Summation ---------
# -------------------------------------------------

def dos_to_idos(E_centers: np.ndarray,
                dos: np.ndarray) -> np.ndarray:
    """
    Compute IDOS from DOS on a uniform grid using cumulative summation.

    Parameters
    ----------
    E_centers : np.ndarray
        Energy grid (assumed uniformly spaced).
    dos : np.ndarray
        DOS evaluated at E_centers.

    Returns
    -------
    idos : np.ndarray
        IDOS evaluated at E_centers.
    """
    E_centers = np.asarray(E_centers, dtype=float)
    dos = np.asarray(dos, dtype=float)

    if E_centers.size < 2:
        raise ValueError("Need at least 2 grid points to compute IDOS")

    dE = E_centers[1] - E_centers[0]
    if not np.allclose(np.diff(E_centers), dE):
        raise ValueError("E_centers must be uniformly spaced")

    idos = np.cumsum(dos) * dE
    return idos


# -----------------------------------------------------------
# --------- Building DOS/IDOS for All Saved Spectra ---------
# -----------------------------------------------------------

def iter_spectrum_files(spectra_dir: str | Path = "data/processed/theory_lab"
                        ) -> Iterable[Path]:
    """
    Yield all .npz spectrum files in spectra_dir.
    """
    spectra_dir = Path(spectra_dir)
    yield from sorted(spectra_dir.glob("eigs_f*_lam*.npz"))


def build_all_dos_idos(
    spectra_dir: str | Path = "data/processed/theory_lab",
    dos_dir: str | Path = "data/processed/theory_lab/dos",
    E_min: float = -4.0,
    E_max: float = 4.0,
    n_E: int = 2000,
    norm: str = "prob",
) -> list[Path]:
    """
    For each saved spectrum (.npz) compute DOS and IDOS on a fixed
    energy grid and save them as .npz files.

    Returns
    -------
    paths : list[Path]
        Paths to the DOS/IDOS .npz files created.
    """
    spectra_dir = Path(spectra_dir)
    dos_dir = Path(dos_dir)
    dos_dir.mkdir(parents=True, exist_ok=True)

    E_centers, edges = make_energy_grid(E_min=E_min, E_max=E_max, n_E=n_E)
    saved: list[Path] = []

    for spec_path in iter_spectrum_files(spectra_dir):
        data = np.load(spec_path)
        evals = data["eigenvalues"]
        fib_index = int(data["fib_index"])
        lam = float(data["lambda_strength"])
        N = int(data["N"])
        t = float(data["t"])
        model = str(data["model"])

        dos = eigenvalues_to_dos(evals, E_centers, edges, norm=norm)
        idos = dos_to_idos(E_centers, dos)

        out_name = f"dos_f{fib_index:02d}_lam{lam:.3f}.npz"
        out_path = dos_dir / out_name

        np.savez_compressed(
            out_path,
            E=E_centers,
            dos=dos,
            idos=idos,
            N=N,
            fib_index=fib_index,
            lambda_strength=lam,
            t=t,
            model=model,
            norm=norm,
            spectra_file=str(spec_path),
        )
        saved.append(out_path)

    return saved


# ---------------------------------------------
# --------- Spectral “Butterfly” Plot ---------
# ---------------------------------------------

def collect_butterfly_data(
    fib_index: int,
    spectra_dir: str | Path = "data/processed/theory_lab",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Collect (lambda, eigenvalue) pairs for a fixed Fibonacci index,
    suitable for a spectral 'butterfly' plot.

    Returns
    -------
    lambdas_all : np.ndarray
        1D array of λ values repeated for each eigenvalue.
    evals_all : np.ndarray
        Corresponding eigenvalues.
    """
    spectra_dir = Path(spectra_dir)
    lambdas_list = []
    evals_list = []

    for path in sorted(spectra_dir.glob(f"eigs_f{fib_index:02d}_lam*.npz")):
        data = np.load(path)
        lam = float(data["lambda_strength"])
        evals = np.asarray(data["eigenvalues"], dtype=float)
        lambdas_list.append(np.full_like(evals, lam, dtype=float))
        evals_list.append(evals)

    if not lambdas_list:
        raise RuntimeError(f"No spectra found for fib_index={fib_index}")

    lambdas_all = np.concatenate(lambdas_list)
    evals_all = np.concatenate(evals_list)
    return lambdas_all, evals_all


# ----------------------------------------------
# --------- Box-counting for a Fixed λ ---------
# ----------------------------------------------

def box_count_spectrum(
    evals: np.ndarray,
    E_min: float,
    E_max: float,
    epsilons: np.ndarray,
) -> np.ndarray:
    """
    Perform box counting on a 1D spectrum (set of eigenvalues).

    Parameters
    ----------
    evals : np.ndarray
        Eigenvalues (1D).
    E_min, E_max : float
        Energy window for box counting.
    epsilons : np.ndarray
        Array of box sizes ε.

    Returns
    -------
    N_boxes : np.ndarray
        Number of occupied boxes for each ε.
    """
    evals = np.asarray(evals, dtype=float)
    # restrict to [E_min, E_max]
    mask = (evals >= E_min) & (evals <= E_max)
    E = evals[mask]
    if E.size == 0:
        raise ValueError("No eigenvalues in the specified energy window")

    N_boxes = []
    for eps in epsilons:
        if eps <= 0:
            raise ValueError("epsilons must be > 0")
        idx = np.floor((E - E_min) / eps).astype(int)
        N_boxes.append(np.unique(idx).size)
    return np.asarray(N_boxes, dtype=float)


def estimate_boxcount_dimension(
    evals: np.ndarray,
    E_min: float,
    E_max: float,
    epsilons: np.ndarray,
) -> tuple[float, float]:
    """
    Estimate an effective box-counting dimension from log-log regression.

    Returns
    -------
    D_eff : float
        Estimated slope of log N(ε) vs log(1/ε).
    intercept : float
        Intercept of the fitted line.
    """
    N_boxes = box_count_spectrum(evals, E_min, E_max, epsilons)
    x = np.log(1.0 / epsilons)
    y = np.log(N_boxes)
    slope, intercept = np.polyfit(x, y, 1)
    return slope, intercept


##########################################################
### PART v – Classical descriptors for 1D Fibonacci TB ###
##########################################################

# ------------------------------------------------------------------
# --------- Band Gap Computation for TB (Eigenvalue-based) ---------
# ------------------------------------------------------------------

def compute_band_gaps_from_eigenvalues(
    evals: np.ndarray,
    E_min_window: float = -3.2,
    E_max_window: float = 3.2,
) -> dict:
    """
    Compute band-gap-related quantities from sorted eigenvalues.

    Returns
    -------
    result : dict
        Keys:
        - E_v_around_0
        - E_c_around_0
        - gap_around_0
        - largest_gap_width_window
        - largest_gap_center_window
    """
    evals = np.sort(np.asarray(evals, dtype=float))
    # Filter to window
    mask = (evals >= E_min_window) & (evals <= E_max_window)
    E = evals[mask]

    if E.size == 0:
        raise ValueError("No eigenvalues in the specified window")

    # Internal gaps
    gaps = np.diff(E)
    gap_left_edges = E[:-1]
    gap_right_edges = E[1:]

    # Include edges of window as potential gaps
    # Left edge
    gaps_all = []
    lefts = []
    rights = []

    # window left edge to first eigenvalue
    gaps_all.append(E[0] - E_min_window)
    lefts.append(E_min_window)
    rights.append(E[0])

    # internal
    gaps_all.extend(gaps)
    lefts.extend(gap_left_edges)
    rights.extend(gap_right_edges)

    # window right edge to last eigenvalue
    gaps_all.append(E_max_window - E[-1])
    lefts.append(E[-1])
    rights.append(E_max_window)

    gaps_all = np.asarray(gaps_all)
    lefts = np.asarray(lefts)
    rights = np.asarray(rights)
    centers = 0.5 * (lefts + rights)

    # Largest gap anywhere in window
    idx_max = np.argmax(gaps_all)
    largest_gap_width = float(gaps_all[idx_max])
    largest_gap_center = float(centers[idx_max])

    # Gap around E_F = 0: choose the largest gap whose interval contains 0
    mask_around_0 = (lefts <= 0.0) & (rights >= 0.0)
    if np.any(mask_around_0):
        idxs = np.where(mask_around_0)[0]
        # Among them, take the largest gap
        sub_gaps = gaps_all[idxs]
        j = idxs[np.argmax(sub_gaps)]
        E_v = float(lefts[j])
        E_c = float(rights[j])
        gap_around_0 = float(E_c - E_v)
    else:
        # No actual gap crossing 0. Use nearest occupied/unoccupied levels.
        # Valence: largest E <= 0, conduction: smallest E >= 0
        E_below = E[E <= 0.0]
        E_above = E[E >= 0.0]
        if E_below.size == 0:
            E_v = float(E_min_window)
        else:
            E_v = float(E_below.max())
        if E_above.size == 0:
            E_c = float(E_max_window)
        else:
            E_c = float(E_above.min())
        gap_around_0 = max(0.0, float(E_c - E_v))

    return {
        "E_v_around_0": E_v,
        "E_c_around_0": E_c,
        "gap_around_0": gap_around_0,
        "largest_gap_width_window": largest_gap_width,
        "largest_gap_center_window": largest_gap_center,
    }


# -----------------------------------------------------------
# --------- Fractal Dimension via Box-counting (TB) ---------
# -----------------------------------------------------------

def compute_effective_box_dimension_for_spectrum(
    evals: np.ndarray,
    E_min_window: float = -3.2,
    E_max_window: float = 3.2,
    n_eps: int = 15,
    eps_min_frac: float = 0.01,
    eps_max_frac: float = 0.25,
) -> dict:
    """
    Convenience wrapper: choose epsilons based on window size, then compute
    effective box-counting dimension.

    eps_min = eps_min_frac * (E_max_window - E_min_window)
    eps_max = eps_max_frac * (E_max_window - E_min_window)
    """
    L = E_max_window - E_min_window
    eps_min = eps_min_frac * L
    eps_max = eps_max_frac * L
    epsilons = np.logspace(np.log10(eps_max), np.log10(eps_min), n_eps)

    D_eff, intercept = estimate_boxcount_dimension(
        np.asarray(evals, dtype=float),
        E_min_window,
        E_max_window,
        epsilons,
    )

    return {
        "D_eff_boxcount": float(D_eff),
        "eps_min": float(eps_min),
        "eps_max": float(eps_max),
        "n_eps_used": int(n_eps),
    }


# --------------------------
# --------- Driver ---------
# --------------------------

def build_tb_spectral_summary(
    spectra_dir: str | Path = "data/processed/theory_lab",
    out_csv: str | Path = "data/processed/tb_spectral_summary.csv",
    E_min_window: float = -3.2,
    E_max_window: float = 3.2,
    lambda_for_boxdim: tuple[float, ...] = (1.0, 1.5, 2.0),
) -> None:
    """
    Scan all TB spectra, compute band-gap descriptors and (optionally) box-count
    dimensions, and write tb_spectral_summary.csv.
    """
    spectra_dir = Path(spectra_dir)
    out_csv = Path(out_csv)

    rows = []
    for spec_path in sorted(spectra_dir.glob("eigs_f*_lam*.npz")):
        data = np.load(spec_path)
        evals = np.sort(data["eigenvalues"])
        fib_index = int(data["fib_index"])
        lam = float(data["lambda_strength"])
        N = int(data["N"])
        t = float(data["t"])

        gap_info = compute_band_gaps_from_eigenvalues(
            evals,
            E_min_window=E_min_window,
            E_max_window=E_max_window,
        )

        # Default: no fractal dimension
        D_eff = np.nan
        eps_min = np.nan
        eps_max = np.nan
        n_eps = 0

        if any(abs(lam - lam0) < 1e-8 for lam0 in lambda_for_boxdim):
            dim_info = compute_effective_box_dimension_for_spectrum(
                evals,
                E_min_window=E_min_window,
                E_max_window=E_max_window,
            )
            D_eff = dim_info["D_eff_boxcount"]
            eps_min = dim_info["eps_min"]
            eps_max = dim_info["eps_max"]
            n_eps = dim_info["n_eps_used"]

        row = {
            "fib_index": fib_index,
            "N": N,
            "lambda_strength": lam,
            "t": t,
            "E_min_window": E_min_window,
            "E_max_window": E_max_window,
            "E_v_around_0": gap_info["E_v_around_0"],
            "E_c_around_0": gap_info["E_c_around_0"],
            "gap_around_0": gap_info["gap_around_0"],
            "largest_gap_width_window": gap_info["largest_gap_width_window"],
            "largest_gap_center_window": gap_info["largest_gap_center_window"],
            "D_eff_boxcount": D_eff,
            "eps_min": eps_min,
            "eps_max": eps_max,
            "n_eps_used": n_eps,
            "spectrum_file": str(spec_path),
            "notes": "",
        }
        rows.append(row)

    # Write CSV
    fieldnames = list(rows[0].keys())
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------
# --------- Robust Loader for TB Eigenvalues ---------
# ----------------------------------------------------

def load_tb_eigs(fib_index: int,
                 lam: float,
                 spectra_dir: str | Path = "data/processed/theory_lab") -> np.ndarray:
    """
    Load eigenvalues for a Fibonacci TB system from NPZ.

    Expected filename pattern:
        eigs_f{fib_index:02d}_lam{lam:.3f}.npz

    And the NPZ should contain either an array "eigenvalues" or "eigs".
    """
    spectra_dir = Path(spectra_dir)
    fname = f"eigs_f{fib_index:02d}_lam{lam:.3f}.npz"
    path = spectra_dir / fname
    if not path.exists():
        raise FileNotFoundError(f"TB eigs file not found: {path}")

    data = np.load(path)
    if "eigenvalues" in data:
        eigs = data["eigenvalues"]
    elif "eigs" in data:
        eigs = data["eigs"]
    else:
        raise KeyError(
            f"No 'eigenvalues' or 'eigs' array in {path}. "
            "Please check your TB eigenvalue NPZ files."
        )

    return np.asarray(eigs, float).ravel()
