# AdaptiveVec

**Geometry-Aware and Resource-Constrained Approximate Nearest Neighbor Search with Dynamic Graph Maintenance**

**Author and owner of the original AdaptiveVec work:** Aradhya Shinde.
**Repository:** [github.com/aradhyags7/AdaptiveVec](https://github.com/aradhyags7/AdaptiveVec) · **Research Checkpoint:** `7936c61` · **Status:** Research Prototype (Release Preparation — Licensing Pending Approval)

[![C++17](https://img.shields.io/badge/C%2B%2B-17_AVX2%2FFMA-00599C?style=flat-square)](cpp/README.md)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square)](adaptivevec/)
[![CTest](https://img.shields.io/badge/CTest-7_Suites-2EA44F?style=flat-square)](CMakeLists.txt)
[![Pytest](https://img.shields.io/badge/Pytest-37_Tests-2EA44F?style=flat-square)](tests/)
[![Manuscript](https://img.shields.io/badge/Preprint-10_Pages-1F2937?style=flat-square)](pdf/AdaptiveVec_Research_Paper.pdf)

> **Start here:** [Interactive workbench](https://aradhyags7.github.io/AdaptiveVec/workbench/) · [Research preprint](pdf/AdaptiveVec_Research_Paper.pdf) · [Conference LaTeX sources](research/paper/conference/) · [Methods and limitations](docs/README.md) · [Reproduction results](docs/release/verification-results.json).

---

## Overview & Research Thesis

Graph-based approximate nearest neighbor (ANN) indexes commonly assign uniform out-degree limits (`M`), keep uncompressed FP32 vector copies alongside quantized codes, suffer recall decay or full-rebuild pauses under vector churn, and depend on manual parameter tuning without statistical guarantees. **AdaptiveVec** moves structural intelligence out of the latency-sensitive query inner loop—where runtime feedback controllers previously caused synchronization and up to `18%` telemetry CPU overhead—and into **graph construction**, **explicit FP32 purging**, **dual-residency maintenance**, and **offline SLA verification**.

Historical comparisons in this README use the [scientific evidence at checkpoint `7936c61`](experiments/manifest.json). The current preprint also includes replicated precision and disjoint-query calibration runs at `7a7cd33`. See the [measurement records](research/paper/conference/evidence/) and the build audit for the separate environments and protocols.

---

## Four Core Research Contributions

| Contribution | Mechanism & Implementation | Verified Empirical Outcome & Trade-Offs | Evidence Source |
| :--- | :--- | :--- | :--- |
| **1. Geometry-Aware Construction** | `k1=15` strided probes $\to$ Levina–Bickel MLE LID & `ln(d_bar)` sparsity z-scores ($\alpha_{\text{lid}}=0.5, \beta_{\text{spars}}=0.5$); Layer Decoupling ($\beta_0=1.0, \beta_{\text{upper}}=0.0$); Hare–Niemeyer quota conservation (`cpp/budget_allocator.hpp`) | **SIFT-100K (`efC=120`):** `+24.01%` QPS (`3,091.0` vs `2,492.5`) & `-37.62%` P95 (`0.486` vs `0.780 ms`) at similar recorded recall (`0.9926` vs `0.9929`). **SIFT-500K:** `+15.43%` QPS (`12,901.6` vs `11,176.6`). **384D Limit:** QPS drops `-27.89%` (`11,525.1` vs `15,982.2`) for `+0.35 pp` recall. | [`phase_6_1_geometry_reproduction.json`](experiments/phase_6_1_geometry_reproduction.json)<br>[`phase_5_3_cross_dataset_validation.json`](experiments/phase_5_3_cross_dataset_validation.json) |
| **2. Pure SQ8 ADC & Vector Purging** | AVX2 uniform SQ8 Asymmetric Distance Computation (`ScalarQuantizer`) paired with `drop_raw_vectors()` to free raw FP32 vectors (`cpp/adaptive_hnsw.hpp`) | **SIFT-100K (isolated subprocess):** `-46.66%` index-owned RAM (`78.47 -> 41.85 MB`) & `-39.31%` working set (`93.42 -> 56.70 MB`) at `0.9770` R@10. Avoids `9.45x` QPS collapse seen with `2x` FP32 re-ranking on SIFT-10K. Pure SQ4 collapses to `0.8810` R@10. | [`phase_6_4_fresh_precision_memory.json`](experiments/phase_6_4_fresh_precision_memory.json)<br>[`phase_6_1_quantization_memory_audit.json`](experiments/phase_6_1_quantization_memory_audit.json) |
| **3. Self-Healing & 6-Gate Serving** | Soft Transit Bridges over tombstones, Multi-Layer Strict RNG replenishment, `ServingIndexManager` dual-residency 6-gate admission, and append-only mutation replay (`cpp/adaptive_hnsw.hpp`) | Recovers 25% churn recall (`0.9280 -> 0.9786` / `0.9865`). Under `120 MB` peak SLA, 10% churn triggers `COMPACTION_DEFERRED` (`143.98 MB > 120 MB`); the evaluated 50% rebuild candidate reaches `0.9878` recall in `3.952 s`. `350`-op journal replay locks for `11.68 ms` (`0` lost ops); no-replay swaps pause `281.5–360.9 us`. | [`phase_6_4_dynamic_maintenance_investigation.json`](experiments/phase_6_4_dynamic_maintenance_investigation.json)<br>[`phase_6_4_concurrency_validation.json`](experiments/phase_6_4_concurrency_validation.json) |
| **4. Offline `AutoCalibrator`** | 3-stage solver (analytic RAM filter, build sweep, `efSearch` sweep) with 1,000-sample Efron bootstrap CI across 6 feasibility states (`cpp/auto_calibrator.hpp`) | **SIFT-10K disjoint evaluation:** `0.9366` Recall@10, `3.365 MiB` owned memory, and `0.087 ms` P99 on 500 held-out queries. **Transformer-384D (`N=57,893`):** post-compaction `efS=96` SQ8 reaches `R=0.9720`, `56.61 MB`, `7.38 ms` P99. Rejects tight `3.2 MB` SIFT-10K SLA cleanly (`5.68 s`). | [Disjoint rerun](research/paper/conference/evidence/calibration.json)<br> [`phase_6_4_exact_calibrator_regression.json`](experiments/phase_6_4_exact_calibrator_regression.json)<br>[`phase_6_4_sla_integrity.json`](experiments/phase_6_4_sla_integrity.json) |

---

## Audited Empirical Results

See the [preprint figures](pdf/AdaptiveVec_Research_Paper.pdf) for the allocation controls, external sweep, precision results, deletion outcomes and held-out calibration. The [historical overview figure](docs/images/adaptivevec_verified_benchmarks.png) remains available for traceability.

### Internal Geometry Controls (SIFT-100K, `N=100,000`, `D=128`)

| Configuration (`efC=120`, `efS=64`, `k=10` unless noted) | Recall@10 | QPS | P95 (ms) | Dist. Evals | Nominal Fwd Quota | Graph RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Strict RNG Uniform (`M=16`) | 0.9929 | 2,492.5 | 0.780 | 1,200.5 | 1,600,000 | 27.89 MB |
| **Normalized Exponential (`alpha=0.5, beta=0.5, beta_u=0`)** | **0.9926** | **3,091.0 (+24.01%)** | **0.486 (-37.62%)** | **1,169.1** | **1,600,000** | **27.50 MB** |
| Normalized Quantile (Quintiles) | 0.9924 | 2,796.4 | 0.763 | 1,141.9 | 1,600,000 | 27.19 MB |
| Shuffled Degree Control (Random Permutation) | 0.9939 | 2,379.8 (-23.01%) | 0.801 | 1,204.4 | 1,600,000 | — |
| Reversed Geometry Control (`M_sparse=24, M_hub=8`) | 0.9948 | 2,933.4 (-5.10%) | 0.570 | 1,234.6 | 1,600,000 | — |

The [external sweep](experiments/phase_6_4_external_comparisons.json) compares uniform AdaptiveVec and hnswlib at equal search widths. It does not share the internal geometry-control protocol. The table below reports measured results, with no memory estimate from the historical runner's constants.

| Search width | AdaptiveVec recall / queries per second | hnswlib recall / queries per second |
| --- | --- | --- |
| 64 | 0.9826 / 4,284.25 | 0.9774 / 5,420.11 |
| 128 | 0.9914 / 2,546.54 | 0.9934 / 2,586.01 |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Build ["1. Construction & Storage"]
        A["k1=15 Strided Probes<br/>LID & ln(d_bar) Signals"] --> B["Exp Weighting (0.5 / 0.5)<br/>Hare-Niemeyer Apportionment"]
        B --> C["Layer Decoupling<br/>L0: geometric | Skip: uniform + Strict RNG"]
        C --> D["Pure SQ8 ADC (AVX2)<br/>drop_raw_vectors() frees FP32 payload"]
    end

    subgraph Serve ["2. Online Serving & Mutation Journal"]
        D --> S["Active Serving Index<br/>Soft Transit Bridges on Tombstones"]
        S -- "Write ops" --> J["Append-Only Journal<br/><seq, op, id, vec>"]
    end

    subgraph Maintain ["3. Background Maintenance & 6-Gate Swap"]
        S -- "Snapshot active IDs" --> BG["Compaction / Rebuild<br/>Multi-Layer 2-Hop Strict RNG"]
        BG --> G{"6 Gates: R, CI_low,<br/>Peak RAM, P99, Invariants, Delta R"}
        G -- "PASS" --> SW["Write-Lock Replay (11.68 ms / 350 ops)<br/>Atomic Pointer Swap (~0.014 ms)"]
        J -. "seq > T_snap" .-> SW
        G -- "FAIL" --> FB["COMPACTION_DEFERRED (10%)<br/>REBUILD_REQUIRED (50%)"]
    end

    subgraph Opt ["4. Offline AutoCalibrator"]
        AC["Analytic RAM Filter -> Build & Search Sweeps<br/>1,000-Sample Efron Bootstrap -> 6 States"] -. "Validates config" .-> Build
    end
```

---

## Quickstart & Verification

### 1. Build Native C++ Engine & Run Test Suites (`CTest` + `Pytest`)

```bash
git clone https://github.com/aradhyags7/AdaptiveVec.git
cd AdaptiveVec

python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux / macOS:     source venv/bin/activate
pip install -r requirements.txt

# Configure and build C++17 core, AVX2/FMA kernels, tests, and pybind11 bindings
cmake -S . -B build -G Ninja
cmake --build build

# Execute all 7 native C++ verification suites & 37 Python unit/parity tests
ctest --test-dir build --output-on-failure
pytest -q
```

### 2. Minimal Python Usage Example

```python
import numpy as np
from adaptivevec import AdaptiveVec

rng = np.random.default_rng(42)
vectors = rng.normal(size=(1000, 64)).astype(np.float32)
query = rng.normal(size=(64,)).astype(np.float32)

index = AdaptiveVec(dimension=64, space="l2", auto_optimize=False)
index.build(vectors)
results = index.search(query, k=5, ef=32)
print("Top-5 (id, dist):", results)
```

### 3. Interactive Workbench & Paper Rebuild

```bash
# FastAPI backend + static studio (http://127.0.0.1:8000)
python -m uvicorn server:app --host 127.0.0.1 --port 8000

# Canonical React 19 + TypeScript Research Workbench (http://localhost:5173)
npm --prefix frontend-react run dev

# Check the repository or regenerate the current preprint from its source
python verify_all.py
cd research/paper/conference
tectonic main.tex
```

---

## Documentation & Repository Navigation

| Path | Contents |
| :--- | :--- |
| [`cpp/`](cpp/README.md) | Core headers (`adaptive_hnsw.hpp`, `budget_allocator.hpp`, `auto_calibrator.hpp`), `pybind11` bindings, 7 CTest suites, and evidence runners |
| [`adaptivevec/`](adaptivevec/) | Python package (`AdaptiveVec`, pure-Python HNSW reference, quantizers, signals, FastAPI helpers) |
| [`experiments/`](experiments/README.md) | Raw JSON artifacts (Phases 0–6.4), [`manifest.json`](experiments/manifest.json) SHA-256 index, and negative findings |
| [`docs/`](docs/README.md) | [`ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`METHODOLOGY.md`](docs/METHODOLOGY.md), [`REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), [`LIMITATIONS.md`](docs/LIMITATIONS.md), [`DEVELOPMENT_HISTORY.md`](docs/DEVELOPMENT_HISTORY.md) |
| [`research/paper/`](research/paper/README.md) | Current IEEEtran preprint, nine monochrome benchmark figures, 20 references, and the historical edition |
| **Academic citation** | [`CITATION.cff`](CITATION.cff) and BibTeX below |
| [`pdf/`](pdf/README.md) | Compiled manuscript [`AdaptiveVec_Research_Paper.pdf`](pdf/AdaptiveVec_Research_Paper.pdf) and slide/UI figures |
| [`frontend-react/`](frontend-react/) & [`frontend/`](frontend/) | React 19 research workbench and static demo, both deployed via GitHub Pages |
| [`tests/`](tests/) & [`benchmarks/`](benchmarks/) | Pytest suite (`37` tests) & dataset preparation / external baseline scripts |

---

## Honest Limitations & Negative Findings

AdaptiveVec preserves all negative empirical boundaries transparently ([`docs/LIMITATIONS.md`](docs/LIMITATIONS.md)):
- **Transformer-384D Trade-off:** Normalized Exponential drops QPS by `-27.89%` (`11,525.1` vs `15,982.2`) on `Transformer-384D` for only `+0.35 pp` recall (`0.9453` vs `0.9418`).
- **SQ4 Collapse:** Pure SQ4 compresses vector memory by `87.5%` but suffers an `-11.00 pp` recall collapse on SIFT-100K (`0.8810` R@10).
- **Rejected Runtime Controllers:** Query-time `Ada-ef`, GCP pruning (`-13.63%` QPS), uncertainty early exit (`-31.75%` QPS), and per-node mixed precision (`18%` recall collapse on 384D) failed controlled ablations and were removed from the default query path.
- **Maintenance Dual Residency & Lock Pause:** Preserving zero-downtime swaps doubles candidate RAM during background churn (`143.98 MB > 120.0 MB` triggers `COMPACTION_DEFERRED` at 10% churn without establishing Gate 2 CI compliance), and synchronous `350`-op replay pauses readers for `11.68 ms` without re-running offline gates on post-snapshot deltas.

---

## Licensing status

Licensing review for the original AdaptiveVec work is pending. Upstream terms still apply to the [vendored hnswlib](third_party/hnswlib/LICENSE) and the [Vite scaffold assets](frontend-react/public/VITE_TEMPLATE_LICENSE.txt).

## Citation

[CITATION.cff](CITATION.cff) identifies the code checkpoint and the current preprint. Use the citation that matches the artifact consulted.

```bibtex
@misc{shinde2026adaptivevec_code,
  title        = {AdaptiveVec: Geometry-Aware and Resource-Constrained Approximate Nearest Neighbor Search with Dynamic Graph Maintenance},
  author       = {Shinde, Aradhya},
  year         = {2026},
  howpublished = {Research software},
  url          = {https://github.com/aradhyags7/AdaptiveVec/tree/7936c612587c92215d0d77ef33148217fbb12e06},
  note         = {Scientific checkpoint 7936c61}
}

@unpublished{shinde2026adaptivevec,
  title  = {AdaptiveVec: Geometry-Aware and Resource-Constrained Approximate Nearest Neighbor Search with Dynamic Graph Maintenance},
  author = {Shinde, Aradhya},
  year   = {2026},
  note   = {Unpublished conference-format preprint},
  url    = {https://github.com/aradhyags7/AdaptiveVec/blob/release/academic-research-artifact/pdf/AdaptiveVec_Research_Paper.pdf}
}
```

This citation links to the current preprint on the academic release branch.
