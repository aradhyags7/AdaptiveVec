# AdaptiveVec C++17 Engine & Benchmark Runners

This directory holds the native C++17 / AVX2 / FMA engine headers, pybind11 Python bindings, CTest verification suites, primary benchmark/evidence runners, and archived/diagnostic C++ prototypes.

> Notice on Layout: All headers and `CMakeLists.txt`-registered C++ files remain in `cpp/` so `#include` directives, standalone compilation commands, and historical audit reports remain 100% intact.

---

## 1. Core Library Headers (Production Engine Surface)

| File | Component | Responsibility |
| :--- | :--- | :--- |
| [`adaptive_hnsw.hpp`](adaptive_hnsw.hpp) | Graph Engine, ADC, Dynamic Maintenance & Serving | Hierarchical proximity graph, Strict RNG pruning, pure SQ8/SQ4 AVX2 ADC kernels (`drop_raw_vectors()`), Soft Transit Bridges, Multi-Layer replenishment, `ServingIndexManager`, and 6-gate admission control |
| [`budget_allocator.hpp`](budget_allocator.hpp) | Geometry Signal & Degree Apportionment | `k1=15` strided neighbor probes, Levina-Bickel MLE LID, `ln(d_bar)` sparsity, population z-score standardization (`alpha_lid=0.5, beta_spars=0.5`), and Hare-Niemeyer largest-remainder quota allocation |
| [`auto_calibrator.hpp`](auto_calibrator.hpp) | Offline SLA Solver & Feasibility Engine | 3-stage offline calibrator (analytic RAM filter, build sweep, `efSearch` sweep), 1,000-sample Efron bootstrap CI validation, and 6-state feasibility classifier |
| [`bindings.cpp`](bindings.cpp) | Python C-Extension | `pybind11` bindings building module `adaptivevec._adaptivevec_cpp` (`AdaptiveHNSWIndex`, `PolicyConfig`, `AllocationStrategy`, `CalibrationConstraints`, `calibrate_index`) |
| [`dataset_loader.hpp`](dataset_loader.hpp) / [`groundtruth_generator.hpp`](groundtruth_generator.hpp) | Data & Exact Ground Truth | `.fvecs` / `.ivecs` / `.bvecs` loaders and exact L2 ground-truth verification utilities |
| [`telemetry.hpp`](telemetry.hpp) / [`lightweight_controller.hpp`](lightweight_controller.hpp) / [`uncertainty_aware_search.hpp`](uncertainty_aware_search.hpp) / [`workload_controller.hpp`](workload_controller.hpp) | Auxiliary & Prototype Controllers | Telemetry & experimental query-time adaptive/uncertainty controllers retained for reference and regression ablation tests (disabled on the default hot path; see [`../docs/LIMITATIONS.md`](../docs/LIMITATIONS.md)) |

---

## 2. Active CTest Verification Suites (`CMakeLists.txt`)

All seven targets compile cleanly via `cmake -S . -B build` and execute with `ctest --test-dir build`:

| CTest Target | Source File | Verification Scope |
| :--- | :--- | :--- |
| `NativeTestSuite` | [`tests/test_main.cpp`](tests/test_main.cpp) | 16 native tests covering geometry allocation, distance kernels, SQ8/SQ4 invariants, dynamic deletion/compaction |
| `test_auto_calibrator` | [`tests/test_auto_calibrator.cpp`](tests/test_auto_calibrator.cpp) | Feasibility classification (`VERIFIED_FEASIBLE` vs `INFEASIBLE_WITHIN_SEARCH_SPACE`) and held-out validation |
| `test_numerical_correctness` | [`tests/test_numerical_correctness.cpp`](tests/test_numerical_correctness.cpp) | L2/Cosine distance invariants, NaN/Inf guards, AVX2/scalar parity |
| `test_runtime_safety` | [`tests/test_runtime_safety.cpp`](tests/test_runtime_safety.cpp) | Edge bounds, safety fallbacks, tombstone handling (writes `experiments/phase_4_1_safety_tests.json`) |
| `test_concurrent_mutation_preservation` | [`test_concurrent_mutation_preservation.cpp`](test_concurrent_mutation_preservation.cpp) | 350 concurrent insertions/deletions/updates replayed under swap write lock (`max|Delta v|=0.0`) |
| `test_serving_manager_concurrency` | [`test_serving_manager_concurrency.cpp`](test_serving_manager_concurrency.cpp) | 4R/2W/1 Replacer non-blocking pointer swap pauses (`281.5–360.9 us`) |
| `test_sq4_correctness` | [`test_sq4_correctness.cpp`](test_sq4_correctness.cpp) | 4-bit symmetric/asymmetric packing & distance accuracy bounds |

---

## 3. Primary Manuscript Evidence Runners

- [`phase6_1_evidence_runner.cpp`](phase6_1_evidence_runner.cpp) — Milestone I geometry controls, `k1=15` probing, SQ8/FP32 rerank cache audit
- [`phase6_4_runner.cpp`](phase6_4_runner.cpp) — Phase 6.4 final closure comparisons (`hnswlib` single-threaded `k=10` sweep, exact AutoCalibrator regression, SLA integrity)
- [`benchmark_fresh_precision.cpp`](benchmark_fresh_precision.cpp) — Isolated fresh-subprocess working-set and index-owned RAM profiler
- [`benchmark_dynamic_maintenance.cpp`](benchmark_dynamic_maintenance.cpp) — Dynamic churn (10%/25%/50%), 6-gate admission, compaction vs. rebuild benchmarks
- [`benchmark_compaction_quality.cpp`](benchmark_compaction_quality.cpp) & [`benchmark_streaming_budget.cpp`](benchmark_streaming_budget.cpp) — Multi-Layer Strict RNG compaction recovery & streaming degree quota parity
- [`phase5_3_experiment_runner.cpp`](phase5_3_experiment_runner.cpp) — SIFT-500K and Transformer-384D cross-dataset evaluations

---

## 4. Historical Phase Runners & Profiling Utilities

Remaining `phase1_*`..`phase6_3_*`, `run_*`, `sift500k_isolated.cpp`, `hnswlib_baseline.cpp`, `profiling/*`, and standalone `test_*` / `tests/debug_sq8.cpp` files represent sequential phase investigations and isolated microbenchmarks from Phases 0–6.3, documented in [`../experiments/README.md`](../experiments/README.md).
