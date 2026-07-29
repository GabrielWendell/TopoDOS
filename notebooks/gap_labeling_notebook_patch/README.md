
Gap-labeling notebook patch
===========================

This package contains a corrected version of `09_gap_labeling_idos_ph.ipynb` and
reference CSV outputs computed with the empirical staircase IDOS convention.

Convention used
---------------
For the gap between `eigs[i]` and `eigs[i+1]`, the manuscript gap index is
`j = i + 1` and the empirical IDOS inside the gap is

    idos_gap = j / N = (i + 1) / N.

This replaces the inconsistent earlier use of `i/N` and `(i+0.5)/N`.

Main changes
------------
- `find_gaps_from_eigs` now writes `gap_index` and `idos_gap=(i+1)/N`.
- `label_gap_idos` uses `omega_F` and circle distance on R/Z.
- The PH-selected gap is the largest nearest-neighbour gap, equivalent to the
  longest finite PH0 bar in 1D under the manuscript convention.
- The notebook avoids the old factor-of-two/half-gap statement.
- Fig. 6 scatter/histogram should use `idos_gap` and corrected `label_error`.
