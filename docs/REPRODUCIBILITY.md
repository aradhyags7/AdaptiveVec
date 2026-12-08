# Reproducibility & Verification Guide

This guide covers source builds, C++ and Python tests, benchmark evidence, and the preprint. The [verification results](release/verification-results.json) record the isolated Windows checks.

---

## 1. Prerequisites

- **C++ Toolchain:** CMake $\ge 3.16$, C++17 compiler (GCC, Clang, or MSVC) with AVX2/FMA and OpenMP (`Ninja` optional)
- **Python Environment:** Python $\ge 3.10$ (tested on Python 3.11+ / 3.14), `pip install -r requirements.txt` (`numpy`, `fastapi`, `uvicorn`, `pydantic`, `pytest`, `httpx`, `pybind11`)
- **Frontend (Optional):** Node.js $\ge 20$ & `npm` for `frontend-react/`
- **Paper Build (Optional):**
  - Local HTML/KaTeX $\to$ PDF script uses Python + Microsoft Edge (`research/paper/build_paper_pdf.py`) + `matplotlib` (`research/paper/generate_figures.py`), OR
  - Standard TeX distribution (`pdflatex`, `bibtex`, IEEEtran + TikZ) on Linux/macOS/Windows

---

## 2. Build Native C++ Engine, Python Extension & Test Suites

```bash
git clone https://github.com/aradhyags7/AdaptiveVec.git
cd AdaptiveVec

# 1. Python dependencies
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux / macOS:     source venv/bin/activate
pip install -r requirements.txt

# 2. Configure & compile C++ engine, tests, benchmark_runner, and pybind11 module
cmake -S . -B build -G Ninja -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" -DPYBIND11_FINDPYTHON=ON
cmake --build build

# 3. Run all 7 CTest suites (includes concurrency, numerical safety, SQ4, AutoCalibrator)
ctest --test-dir build --output-on-failure

# 4. Run all 37 Python unit, FastAPI, and C++/Python parity tests
pytest -q
```

> **Note on `test_runtime_safety`:** CTest target `test_runtime_safety` writes runtime validation telemetry into `experiments/phase_4_1_safety_tests.json` upon execution. Check `git status` if keeping working-tree experiment artifacts clean.

---

## 3. Minimal Python & C++-Backed Smoke Test

Once built (`adaptivevec/_adaptivevec_cpp*.pyd` or `.so`), verify the Python interface:

```python
import numpy as np
from adaptivevec import AdaptiveVec

rng = np.random.default_rng(42)
vectors = rng.normal(size=(1000, 64)).astype(np.float32)
queries = rng.normal(size=(10, 64)).astype(np.float32)

index = AdaptiveVec(dimension=64, space="l2", auto_optimize=False)
index.build(vectors)

neighbors = index.search(queries[0], k=5, ef=32)
print("Top-5 (id, dist):", neighbors)
print("Memory breakdown:", index.get_memory_breakdown())
```

---

## 4. Datasets & Evidence Runners

Raw benchmark datasets (e.g., SIFT-100K/500K `.fvecs` and Sentence-Transformer 384D embeddings) are excluded from Git tracking via `.gitignore` (`/data/`, `*.fvecs`, `*.hdf5`). Prepare datasets using scripts in `benchmarks/`:

```bash
python benchmarks/prepare_datasets.py
python benchmarks/prepare_transformer_384d.py
```

Primary native evidence executables can be compiled from `cpp/`:
- **Geometry & Quantization Cache Audit:** `cpp/phase6_1_evidence_runner.cpp` $\to$ `experiments/phase_6_1_*.json`
- **Phase 6.4 Closure & `hnswlib` Sweep:** `cpp/phase6_4_runner.cpp` $\to$ `experiments/phase_6_4_*.json`
- **Isolated Fresh-Process RAM:** `cpp/benchmark_fresh_precision.cpp` $\to$ `experiments/phase_6_4_fresh_precision_memory.json`
- **Dynamic Maintenance Lifecycle:** `cpp/benchmark_dynamic_maintenance.cpp` $\to$ `experiments/phase_6_4_dynamic_maintenance_investigation.json`

Verify primary artifact integrity against recorded checksums:
- See [`../experiments/manifest.json`](../experiments/manifest.json) and [`../experiments/README.md`](../experiments/README.md).

---

## 5. Interactive Studio & API Verification

```bash
# Terminal 1: FastAPI backend (http://127.0.0.1:8000)
python -m uvicorn server:app --host 127.0.0.1 --port 8000

# Terminal 2: React 19 + TypeScript Workbench (http://localhost:5173)
npm --prefix frontend-react run dev
```

Or run the integrated repository health audit (`pytest`, C++ engine checks, evidence JSONs, paper PDF, and frontend dist check):
```bash
python verify_all.py
```

---

## 6. Rebuilding the Preprint

```bash
cd research/paper/conference
tectonic main.tex
```
This creates `main.pdf` from the [conference sources](../research/paper/conference/). The canonical repository copy is [the preprint PDF](../pdf/AdaptiveVec_Research_Paper.pdf). The legacy [V4.1 PDF](../research/paper/adaptivevec_paper.pdf) has its own build path and different content. The production frontend build emits `frontend-react/dist/THIRD_PARTY_LICENSES.md`.
