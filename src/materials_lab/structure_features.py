from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np


@dataclass
class Structure:
    """Simple container for atomic positions and species."""
    positions: np.ndarray  # shape (N_atoms, 3), in Angstrom
    species: list[str]     # list of chemical symbols, e.g. ["B","C","N",...]


def load_structure(
    system_id: str,
    struct_dir: Union[str, Path] = "data/raw/DOS/xyz",
) -> Structure:
    """
    Load a BCN structure from an XYZ file.

    The file is assumed to be named '{system_id}.xyz' inside struct_dir,
    with standard XYZ format:

        N_atoms
        comment line
        Elem x y z
        Elem x y z
        ...

    Returns
    -------
    Structure
        positions (N_atoms, 3) and species list of length N_atoms.
    """
    struct_dir = Path(struct_dir)
    xyz_path = struct_dir / f"{system_id}.xyz"

    if not xyz_path.exists():
        raise FileNotFoundError(f"Could not find XYZ file for {system_id} at {xyz_path}")

    with xyz_path.open("r") as f:
        first_line = f.readline()
        try:
            n_atoms = int(first_line.strip())
        except ValueError as exc:
            raise ValueError(
                f"First line of {xyz_path} should be an integer (number of atoms), "
                f"got: {first_line!r}"
            ) from exc

        # comment line (we ignore contents)
        _comment = f.readline()

        species: list[str] = []
        positions = []

        for i in range(n_atoms):
            line = f.readline()
            if not line:
                break
            parts = line.split()
            if len(parts) < 4:
                # skip malformed lines
                continue
            elem = parts[0]
            x, y, z = map(float, parts[1:4])
            species.append(elem)
            positions.append([x, y, z])

    positions = np.asarray(positions, dtype=float)

    if positions.shape[0] != n_atoms:
        # Not fatal, just a warning.
        print(
            f"[structure_features] Warning: read {positions.shape[0]} atoms "
            f"from {xyz_path}, but header says {n_atoms}."
        )

    return Structure(positions=positions, species=species)


def count_bonds(
    structure: Structure,
    cutoff_dict: dict[tuple[str, str], float],
) -> dict:
    """
    Count bonds of each type using simple distance cutoffs.

    cutoff_dict maps unordered pairs (elem_i, elem_j) to maximum bond length,
    e.g. {("B","C"): 1.8, ("C","C"): 1.7, ...} in Angstrom.
    """
    pos = structure.positions
    species = structure.species
    N = pos.shape[0]

    bond_counts = {
        ("B", "B"): 0,
        ("C", "C"): 0,
        ("N", "N"): 0,
        ("B", "C"): 0,
        ("B", "N"): 0,
        ("C", "N"): 0,
    }

    for i in range(N):
        for j in range(i + 1, N):
            s_i = species[i]
            s_j = species[j]
            pair = tuple(sorted((s_i, s_j)))  # e.g. ("B","C"), ("C","N")

            cutoff = cutoff_dict.get(pair)
            if cutoff is None:
                continue

            d_ij = float(np.linalg.norm(pos[i] - pos[j]))
            if d_ij <= cutoff:
                bond_counts[pair] += 1

    return bond_counts


def structural_descriptors_for_system(
    system_id: str,
    cutoff_dict: dict[tuple[str, str], float],
    struct_dir: Union[str, Path] = "data/raw/DOS/xyz",
) -> dict:
    """
    Compute basic structural descriptors (composition + bond counts) for a BCN system.

    Returns a dict with keys:
        system_id, n_B, n_C, n_N, N_atoms,
        x_B, x_C, x_N,
        n_BC, n_CC, n_BN, n_CN, n_BB, n_NN, total_bonds.

    If the XYZ file cannot be found, returns the same keys filled with NaN
    (so that downstream code does not crash).
    """
    try:
        structure = load_structure(system_id, struct_dir=struct_dir)
    except FileNotFoundError:
        # Graceful fallback: no structure available for this system
        nan = float("nan")
        return {
            "system_id": system_id,
            "n_B": nan,
            "n_C": nan,
            "n_N": nan,
            "N_atoms": nan,
            "x_B": nan,
            "x_C": nan,
            "x_N": nan,
            "n_BC": nan,
            "n_CC": nan,
            "n_BN": nan,
            "n_CN": nan,
            "n_BB": nan,
            "n_NN": nan,
            "total_bonds": nan,
        }

    species = np.array(structure.species)
    n_B = int((species == "B").sum())
    n_C = int((species == "C").sum())
    n_N = int((species == "N").sum())
    N_atoms = n_B + n_C + n_N

    bonds = count_bonds(structure, cutoff_dict=cutoff_dict)
    total_bonds = sum(bonds.values())

    # Composition ratios
    if N_atoms > 0:
        x_B = n_B / N_atoms
        x_C = n_C / N_atoms
        x_N = n_N / N_atoms
    else:
        x_B = x_C = x_N = float("nan")

    return {
        "system_id": system_id,
        "n_B": n_B,
        "n_C": n_C,
        "n_N": n_N,
        "N_atoms": N_atoms,
        "x_B": x_B,
        "x_C": x_C,
        "x_N": x_N,
        "n_BC": bonds[("B", "C")],
        "n_CC": bonds[("C", "C")],
        "n_BN": bonds[("B", "N")],
        "n_CN": bonds[("C", "N")],
        "n_BB": bonds[("B", "B")],
        "n_NN": bonds[("N", "N")],
        "total_bonds": total_bonds,
    }
