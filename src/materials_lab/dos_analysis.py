import numpy as np

def estimate_gap_around_fermi(energies, N_tot, tau_factor=1e-3):
    """
    Estimate a band gap around E=0 using a simple DOS threshold.

    Parameters
    ----------
    energies : np.ndarray
        Energy grid (eV), assumed sorted.
    N_tot : np.ndarray
        Total DOS at each energy point.
    tau_factor : float
        Threshold factor; the threshold is tau_factor * max(N_tot).

    Returns
    -------
    gap_edges : tuple or None
        (E_v, E_c) giving approximate valence and conduction band edges.
        Returns None if no clear gap is detected around E=0.
    """
    energies = np.asarray(energies)
    N_tot = np.asarray(N_tot)

    # Sort by energy just in case
    idx = np.argsort(energies)
    E = energies[idx]
    D = N_tot[idx]

    tau = tau_factor * D.max()

    # Indices where DOS is below threshold
    low_dos = D < tau

    # Find indices closest to E=0
    i0 = np.argmin(np.abs(E))

    if not low_dos[i0]:
        # No clear gap exactly at Fermi level according to threshold
        return None

    # Extend to left while DOS remains low
    left = i0
    while left > 0 and low_dos[left - 1]:
        left -= 1

    # Extend to right while DOS remains low
    right = i0
    while right < len(E) - 1 and low_dos[right + 1]:
        right += 1

    E_v = E[left]    # Approximate valence edge
    E_c = E[right]   # Approximate conduction edge

    return (E_v, E_c)