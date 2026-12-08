# AdaptiveVec conference manuscript

Build `main.pdf` from this directory with `tectonic main.tex`. A LaTeX installation with IEEEtran, TikZ, and BibTeX can also build it using `pdflatex main`, `bibtex main`, and two more `pdflatex main` passes. The repository copy of the reviewed PDF is `pdf/AdaptiveVec_Research_Paper.pdf` at the root of the AdaptiveVec checkout.

Use `python make_figures.py` with NumPy and Matplotlib to regenerate the vector figures, precision table, and numeric macros. The script uses only the archived JSON in `evidence/`. The architecture diagram is drawn directly in LaTeX. `evidence_sha256.json` records the archived input checksums.

To rerun the fresh experiments on Windows with an AVX2/FMA-capable CPU and GCC with OpenMP, run the following command. Use the revision, source checksums, and local SIFT input checksums in `evidence/run_manifest.json` to confirm the inputs. The command creates a new results directory and leaves the archived measurements intact.

```powershell
python rerun_measurements.py --repo <adaptivevec-checkout> --out <new-results-directory> --compiler <g++.exe>
```

The archival manifest expresses output paths relative to `{run_output}`. The original experiment records and fresh reruns have different timings and protocols. The paper explains the scope of each comparison. This bundle includes the artifacts for the displayed values and excludes raw vector datasets and compiled programs.
