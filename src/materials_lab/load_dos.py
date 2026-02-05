from pathlib import Path
from typing import Tuple
from typing import Union
import re

import pandas as pd
import numpy as np


def load_eig2dos(path):
    """
    Load an EIG2DOS .dat file and return energies, DOS arrays, and metadata.
    
    Parameters
    ----------
    path : str or Path
    Path to the .dat file produced by EIG2DOS.

    Returns
    -------
    energies : np.ndarray
        1D array of energy values (in eV, with Fermi level shifted to 0).
    N_up : np.ndarray
        Spin-up DOS.
    N_down : np.ndarray
        Spin-down DOS (equals N_up for Nspin=1, but we keep it general).
    N_tot : np.ndarray
        Total DOS.
    meta : dict
        Parsed metadata from the file header.
    """
    path = Path(path)
    meta = {
        "system_id": path.stem,
        "raw_file": str(path),
    }

    energies = []
    N_up = []
    N_down = []
    N_tot = []

    with path.open() as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                # Header / metadata
                if "Using smearing parameter" in stripped:
                    # e.g. "# Using smearing parameter: 0.0800"
                    meta["smearing_param"] = float(stripped.split()[-1])
                elif "points in the energy range" in stripped:
                    # e.g. "# Using 1000 points in the energy range"
                    parts = stripped.split()
                    # parts = ["#", "Using", "1000", "points", "in", ...]
                    meta["energy_points"] = int(parts[2])
                elif stripped.startswith("# Emin, Emax"):
                    parts = stripped.split()
                    meta["Emin_eV"] = float(parts[-2])
                    meta["Emax_eV"] = float(parts[-1])
                elif stripped.startswith("# Nbands, Nspin, Nk"):
                    parts = stripped.replace("=", " ").split()
                    # last three tokens are Nbands, Nspin, Nk
                    meta["Nbands"] = int(parts[-3])
                    meta["Nspin"] = int(parts[-2])
                    meta["Nk"] = int(parts[-1])
                elif stripped.startswith("# E_F"):
                    # extract the numeric value before "eV"
                    float_val = None
                    for token in stripped.replace("=", " ").split():
                        try:
                            float_val = float(token)
                            break
                        except ValueError:
                            continue
                    if float_val is not None:
                        meta["E_Fermi_original_eV"] = float_val
                continue

            # Data line: E, N(up), N(down), Ntot
            parts = stripped.split()
            if len(parts) != 4:
                # If the format ever changes, you can add more robust handling
                continue
            E, up, down, tot = map(float, parts)
            energies.append(E)
            N_up.append(up)
            N_down.append(down)
            N_tot.append(tot)

    energies = np.array(energies)
    N_up = np.array(N_up)
    N_down = np.array(N_down)
    N_tot = np.array(N_tot)


    # Sanity checks
    if len(energies) == 0:
        raise ValueError(f"No data lines parsed from {path}")


    return energies, N_up, N_down, N_tot, meta


def compute_idos(energies, N_tot, normalize=False):
    """
    Compute the integrated DOS (IDOS) from a discrete DOS.

    Parameters
    ----------
    energies : np.ndarray
        1D array of energy values (sorted ascending; if not, they will be sorted).
    N_tot : np.ndarray
        1D array of total DOS evaluated at `energies`.
    normalize : bool, default False
        If True, the IDOS is rescaled to lie in [0, 1] by dividing by its maximum.

    Returns
    -------
    energies_sorted : np.ndarray
        Sorted energy grid.
    idos : np.ndarray
        Integrated DOS evaluated at the sorted grid.
    """
    energies = np.asarray(energies)
    N_tot = np.asarray(N_tot)

    # Sort by energy just in case
    idx = np.argsort(energies)
    E = energies[idx]
    D = N_tot[idx]

    # Trapezoidal integration
    idos = np.zeros_like(E)
    dE = np.diff(E)
    # idos[k+1] = idos[k] + 0.5*(D[k] + D[k+1])*dE[k]
    increments = 0.5 * (D[:-1] + D[1:]) * dE
    idos[1:] = np.cumsum(increments)

    if normalize and idos[-1] > 0:
        idos = idos / idos[-1]

    return E, idos


# ----------------------------------
# --------- BCN DOS Loader ---------
# ----------------------------------

def _resolve_metadata_path(
    metadata_path: Union[str, Path] = "data/processed/metadata_bcn_with_structure.csv",
) -> Path:
    """
    Try a couple of sensible locations for the metadata file so that the
    function works both when called from the repo root and from notebooks/.
    """
    meta_path = Path(metadata_path)

    if meta_path.is_file():
        return meta_path

    # Try ../data/... (typical when current working dir is notebooks/)
    alt = Path("..") / metadata_path
    if alt.is_file():
        return alt

    raise FileNotFoundError(
        f"Could not find metadata file at '{metadata_path}' or '../{metadata_path}'."
    )


def load_dos(
    system_id: str,
    metadata_path: Union[str, Path] = "data/processed/metadata_bcn_with_structure.csv",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience loader for BCN DOS curves.

    Parameters
    ----------
    system_id : str
        Identifier of the BCN system (e.g. 'Fibo_seq_2', 'Fibo_seq_10', ...).
        Must match the 'system_id' column in the metadata CSV.
    metadata_path : str or Path, optional
        Path to 'metadata_bcn_with_structure.csv' (or equivalent).  This file
        must contain columns:
            - 'system_id'
            - 'raw_file'  (path to the DOS .dat file produced by EIG2DOS)

    Returns
    -------
    E : (n,) ndarray
        Energy grid (eV).
    N_tot : (n,) ndarray
        Total DOS at each energy.
    """
    meta_path = _resolve_metadata_path(metadata_path)
    meta = pd.read_csv(meta_path)

    rows = meta.loc[meta["system_id"] == system_id]
    if rows.empty:
        raise ValueError(
            f"System id {system_id!r} not found in metadata file {meta_path}."
        )

    raw_file = str(rows.iloc[0]["raw_file"])  # e.g. '..\\data\\raw\\Fibo_seq_10.dat'
    dos_path = Path(raw_file)

    # If the path from the CSV does not exist as written, try to interpret it
    # relative to the 'data/raw' directory next to the metadata file.
    if not dos_path.is_file():
        data_root = meta_path.parent.parent / "raw"  # .../data/raw
        candidate = data_root / Path(raw_file).name
        if candidate.is_file():
            dos_path = candidate

    if not dos_path.is_file():
        raise FileNotFoundError(
            f"DOS file for {system_id!r} not found.\n"
            f"  raw_file entry  : {raw_file}\n"
            f"  resolved path   : {dos_path}"
        )

    # Use your existing low-level reader
    E, N_up, N_down, N_tot, info = load_eig2dos(dos_path)
    return E, N_tot
