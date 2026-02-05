# src/materials_lab/bcn_spectral.py

# PART VI  – Classical descriptors for BCN

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from .load_dos import load_eig2dos  

from theory_lab.fibonacci_tb import (
    box_count_spectrum,
    estimate_boxcount_dimension,
)


###############################################
### PART VI – Classical descriptors for BCN ###
###############################################

# -------------------------------------------------
# --------- Band Gap Computation from DOS ---------
# -------------------------------------------------

def compute_band_gap_from_dos(
    energies: np.ndarray,
    N_tot: np.ndarray,
    E_min_window: float = -5.0,
    E_max_window: float = 5.0,
    tau_factor: float = 1e-3,
) -> dict:
    """
    Compute band gap around E_F=0 from DOS.

    Parameters
    ----------
    energies : np.ndarray
        Energy grid (already shifted so that E_F=0).
    N_tot : np.ndarray
        Total DOS (spin-summed).
    """
    energies = np.asarray(energies)
    N_tot = np.asarray(N_tot)

    # Restrict to window
    mask = (energies >= E_min_window) & (energies <= E_max_window)
    E = energies[mask]
    dos = N_tot[mask]

    if E.size == 0:
        raise ValueError("No energy points in specified window")

    tau = tau_factor * dos.max()

    # Identify occupied/unoccupied regions
    mask_occ = (E < 0.0) & (dos > tau)
    mask_con = (E > 0.0) & (dos > tau)

    if np.any(mask_occ):
        E_v = float(E[mask_occ].max())
    else:
        E_v = float(np.nan)

    if np.any(mask_con):
        E_c = float(E[mask_con].min())
    else:
        E_c = float(np.nan)

    if np.isfinite(E_v) and np.isfinite(E_c):
        gap = max(0.0, E_c - E_v)
    else:
        gap = 0.0  # treat as effectively gapless / metallic

    return {
        "E_v_around_0": E_v,
        "E_c_around_0": E_c,
        "gap_around_0": gap,
    }

# ----------------------------------------------------------------
# --------- Box-counting Fractal Dimension from DOS/IDOS ---------
# ----------------------------------------------------------------

def compute_box_dimension_from_dos(
    energies: np.ndarray,
    N_tot: np.ndarray,
    E_min_window: float = -5.0,
    E_max_window: float = 5.0,
    tau_factor: float = 1e-3,
    n_eps: int = 12,
    eps_min_frac: float = 0.01,
    eps_max_frac: float = 0.3,
) -> dict:
    """
    Approximate box-counting dimension of BCN spectrum from DOS.

    We treat energy points where DOS > tau as an approximation of the 
    spectral support.
    """
    energies = np.asarray(energies)
    N_tot = np.asarray(N_tot)

    mask = (energies >= E_min_window) & (energies <= E_max_window)
    E = energies[mask]
    dos = N_tot[mask]

    if E.size == 0:
        raise ValueError("No data in window")

    tau = tau_factor * dos.max()
    support = E[dos > tau]

    if support.size < 2:
        return {
            "D_eff_boxcount": np.nan,
            "eps_min": np.nan,
            "eps_max": np.nan,
            "n_eps_used": 0,
        }

    L = E_max_window - E_min_window
    eps_min = eps_min_frac * L
    eps_max = eps_max_frac * L
    epsilons = np.logspace(np.log10(eps_max), np.log10(eps_min), n_eps)

    D_eff, intercept = estimate_boxcount_dimension(
        support,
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

def build_bcn_spectral_summary(
    metadata_csv: str | Path = "data/processed/metadata_dos.csv",
    dos_dir: str | Path = "data/processed/theory_lab/",
    out_csv: str | Path = "data/processed/bcn_spectral_summary.csv",
    E_min_window: float = -5.0,
    E_max_window: float = 5.0,
    tau_factor: float = 1e-3,
    systems_for_boxdim: tuple[str, ...] = (),
) -> None:
    """
    For each BCN system, compute band-gap descriptors (and optionally
    box-count dimension from DOS), then write bcn_spectral_summary.csv.
    """
    metadata_csv = Path(metadata_csv)
    dos_dir = Path(dos_dir)
    out_csv = Path(out_csv)

    meta_df = pd.read_csv(metadata_csv)

    rows = []
    for _, rowm in meta_df.iterrows():
        system_id = rowm["system_id"]
        eigfile = rowm["raw_file"]
        formation_energy = rowm.get("formation_energy_eV_per_atom", np.nan)

        energies, N_up, N_down, N_tot, meta = load_eig2dos(eigfile)

        gap_info = compute_band_gap_from_dos(
            energies,
            N_tot,
            E_min_window=E_min_window,
            E_max_window=E_max_window,
            tau_factor=tau_factor,
        )

        # default: no box dimension
        D_eff = np.nan
        eps_min = np.nan
        eps_max = np.nan
        n_eps = 0

        if (len(systems_for_boxdim) == 0) or (system_id in systems_for_boxdim):
            dim_info = compute_box_dimension_from_dos(
                energies,
                N_tot,
                E_min_window=E_min_window,
                E_max_window=E_max_window,
                tau_factor=tau_factor,
            )
            D_eff = dim_info["D_eff_boxcount"]
            eps_min = dim_info["eps_min"]
            eps_max = dim_info["eps_max"]
            n_eps = dim_info["n_eps_used"]

        row_out = {
            "system_id": system_id,
            "Fibonacci_generation": rowm.get("Fibonacci_generation", np.nan),
            "geometry_tag": rowm.get("geometry_tag", ""),
            "composition": rowm.get("composition", ""),
            "E_min_window": E_min_window,
            "E_max_window": E_max_window,
            "E_v_around_0": gap_info["E_v_around_0"],
            "E_c_around_0": gap_info["E_c_around_0"],
            "gap_around_0": gap_info["gap_around_0"],
            "formation_energy_eV_per_atom": formation_energy,
            "D_eff_boxcount": D_eff,
            "eps_min": eps_min,
            "eps_max": eps_max,
            "n_eps_used": n_eps,
            "EIG2DOS_filename": eigfile,
        }
        rows.append(row_out)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False)
