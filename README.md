# TopoDOS

TopoDOS studies how electronic energy levels form clusters separated by gaps
across multiple scales. It combines spectral analysis and zero-dimensional
persistent homology ($H_0$) for finite Fibonacci tight-binding chains and
electronic density-of-states (DOS) curves from Fibonacci boron–carbon–nitrogen
(BCN) systems.

**Manuscript status.** *The Topology of Spectral Gaps: Persistent Homology of
Spectral Gaps and Fractal Structure in Quasiperiodic Systems*, by Gabriel
Wendell C. Rocha, Sérgio Azevedo, Gandhimohan M. Viswanathan, and Claudionor G.
Bezerra, was submitted to **Physical Review E** (PRE). See [Citation](#citation)
for manuscript and repository references.

## Reproduce the manuscript figures

[Notebook 11](notebooks/11_pre_article_figures.ipynb) generates Figures 1–12 of
the submitted main manuscript in order. It redraws the workflow schematic
and rebuilds the numerical panels from tracked spectra, stored persistence
outputs, and the raw DOS array for BCN system 12. It runs independently of
Notebooks 01–10 and the manuscript PDF.

Clone the repository, create a Python virtual environment, and install the
figure dependencies.

```bash
git clone https://github.com/GabrielWendell/TopoDOS.git
cd TopoDOS
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab numpy scipy "matplotlib>=3.6"
jupyter lab
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` for activation.
Open Notebook 11 and run all cells. It displays each figure inline and saves
`figure_01` through `figure_12` as PDF and PNG in `reports/figs/pre/`.
Set `EXPORT_FIGURES = False` in the setup cell for inline display only.

## Scientific scope

| Setting | Representation and methods | Interpretation |
| --- | --- | --- |
| **Theory lab** | Open Fibonacci chains with seven sizes ($N=8$ to $144$) and eleven onsite contrasts ($\lambda=\Delta V/t$ from $0.50$ to $3.00$). The workflow uses eigenvalues, DOS and integrated DOS (IDOS), spectral butterflies, effective box counting, and $H_0$ persistence. | Under the Vietoris–Rips diameter convention, finite $H_0$ lifetimes equal adjacent eigenvalue spacings. Betti curves count spectral clusters at a chosen energy resolution, and persistence moments summarize the distribution of gap widths. Gap labeling also requires the rank of the selected gap. |
| **Materials lab** | Stored electronic DOS curves for 13 Fibonacci BCN architectures, with companion structural, compositional, and spectral descriptors. The manuscript illustrates sublevel persistence on BCN system 12. | Sublevel lifetimes measure DOS-amplitude barriers between valleys. The example retains the stored energy grid and raw DOS amplitude for persistence. |

The manuscript compares the finite-size persistence slopes with an effective
box-counting estimate averaged over the seven chain sizes. For $\alpha=1$,
total finite persistence equals the spectral width. Exact eigenvalue-counting
IDOS values at the widest eligible gaps approach the Fibonacci label
$\varphi^{-2}$. At fixed positive energy resolution, bounded spectral width
forces the size-normalized Betti count to vanish as $N$ grows. The
exploratory notebooks also cover architecture embeddings, persistence on
parameter–energy and DOS point clouds, and machine-learning comparisons.

## Repository contents

| Path | Contents |
| --- | --- |
| [data/raw/](data/raw/) | Source DOS files and structural inputs for the materials analyses. |
| [data/processed/](data/processed/) | Stored tight-binding spectra and DOS/IDOS arrays, persistence diagrams and summaries, structural and spectral descriptors, and machine-learning tables. |
| [notebooks/](notebooks/) | Original research workflow and the independent manuscript-figure notebook. |
| [src/theory_lab/](src/theory_lab/) | Fibonacci words, tight-binding Hamiltonians and spectra, DOS/IDOS, and classical spectral descriptors. |
| [src/materials_lab/](src/materials_lab/) | BCN DOS loading, electronic spectral descriptors, and structural features. |
| [src/tda/](src/tda/) | Eigenvalue and DOS persistence, Betti curves, and distances. |
| [reports/](reports/) | Project reports and exploratory figures. |
| [TopoDOS_Presentation.pdf](TopoDOS_Presentation.pdf) | Extended project presentation. |

## Exploratory notebook workflow

Notebooks 01–10 document the original research workflow. Some read intermediates
from earlier stages under `data/` or `notebooks/data/`, so launch Jupyter
from `notebooks/` and run these notebooks in numerical order. Use Notebook
11 for the reviewed figure protocols and numerical conventions in the PRE
submission.

| Notebook | Purpose |
| --- | --- |
| [01 — BCN DOS exploration](notebooks/01_exploratory_bcn_dos.ipynb) | Explore the materials DOS/IDOS inputs and assemble descriptive summaries. |
| [02 — Fibonacci tight-binding spectra](notebooks/02_fibonacci_tb_spectra.ipynb) | Generate spectra, DOS/IDOS curves, and parameter–energy diagrams. |
| [03 — Classical spectral descriptors](notebooks/03_classical_spectral_descriptors_tb.ipynb) | Estimate gap and box-counting descriptors and assemble structural features. |
| [04 — Spectral persistence](notebooks/04_ph0_tb_spectra.ipynb) | Compute $H_0$ diagrams and Betti curves for finite spectra. |
| [05 — DOS and butterfly persistence](notebooks/05_ph_dos_and_butterflies.ipynb) | Apply sublevel and Rips analyses to DOS curves and parameter–energy point clouds. |
| [06 — Scaling and architecture comparison](notebooks/06_scaling_and_architecture_comparison.ipynb) | Explore scaling, persistence distances, clustering, and embeddings. |
| [07 — Persistence versus band gaps](notebooks/07_ph_vs_bandgaps.ipynb) | Compare persistence descriptors with gap widths. |
| [08 — Persistence versus effective dimension](notebooks/08_ph_vs_fractal_dimension.ipynb) | Compare persistence-moment scaling with effective box-counting estimates. |
| [09 — Gap labeling](notebooks/09_gap_labeling_idos_ph.ipynb) | Relate selected Fibonacci gaps to IDOS labels. |
| [10 — Topological machine learning](notebooks/10_topo_ml_d4_tests.ipynb) | Compare classical, persistence-based, and combined feature sets. |

The exploratory workflow was developed with Python 3.9 and also uses Pandas,
Seaborn, smplotlib, Ripser, Persim, scikit-learn, statsmodels, and SHAP. Some
exploratory plot cells use an external LaTeX installation through
Matplotlib's `text.usetex`. Notebook 11 uses Matplotlib's built-in math rendering.

## Citation

**If you use any data generated by TopoDOS and distributed under [data/](data/),
you must cite the repository, the associated article, or both.** For a
repository citation accompanying data reuse, record the file path(s) and
commit SHA so readers can recover the version used. See [data provenance and
reuse](data/README.md) for the source and generated data directories.

**Repository** · GitHub citation metadata is available in
[`CITATION.cff`](CITATION.cff).

```bibtex
@misc{rocha_topodos,
  author = {Celestino Rocha, Gabriel Wendell and Viswanathan, Gandhimohan Madras},
  title  = {{TopoDOS}: Code and Data for Quasiperiodic Spectral Analysis},
  url    = {https://github.com/GabrielWendell/TopoDOS}
}
```

**Manuscript submitted to Physical Review E**

```bibtex
@unpublished{rocha2026spectralgaps,
  author = {Rocha, Gabriel Wendell C. and Azevedo, Sérgio and
            Viswanathan, Gandhimohan M. and Bezerra, Claudionor G.},
  title  = {The Topology of Spectral Gaps: Persistent Homology of Spectral
            Gaps and Fractal Structure in Quasiperiodic Systems},
  note   = {Manuscript submitted to Physical Review E},
  year   = {2026}
}
```

## License

No software or data license is currently included in this repository. Until a
license is added, no permission for reuse, modification, or redistribution is
granted beyond what is allowed by applicable law.

For questions or reproduction reports, open a [GitHub issue](https://github.com/GabrielWendell/TopoDOS/issues).
