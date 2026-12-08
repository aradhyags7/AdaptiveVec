# AdaptiveVec System Architecture

**AdaptiveVec** is a C++17 / AVX2 / Python proximity-graph vector index built for **geometry-aware**, **memory-bounded**, and **SLA-verified** approximate nearest neighbor retrieval under dynamic corpus churn. Rather than embedding heavy control loops inside the latency-sensitive query inner loop, structural adaptation is placed in graph construction, quantization storage management, background maintenance, and offline calibration.

---

## 1. End-to-End Pipeline

```mermaid
flowchart LR
    subgraph Build ["1. Construction & Storage"]
        A["k1=15 Strided Probes<br/>LID & ln(d_bar) Signals"] --> B["Exp Weighting (0.5 / 0.5)<br/>Hare-Niemeyer Apportionment"]
        B --> C["Layer Decoupling<br/>L0: geometric | Skip: uniform + Strict RNG"]
        C --> D["Pure SQ8 Quantization (AVX2 ADC)<br/>drop_raw_vectors() frees FP32 payload"]
    end

    subgraph Serve ["2. Online Serving & Mutation Journal"]
        D --> S["Active Serving Index<br/>Soft Transit Bridges on Tombstones"]
        S -- "Write ops" --> J["Append-Only Mutation Journal<br/><seq, op, id, vector>"]
    end

    subgraph Maintain ["3. Background Maintenance & 6-Gate Replacement"]
        S -- "Snapshot active IDs" --> BG["Background Compaction / Rebuild<br/>Multi-Layer 2-Hop Strict RNG"]
        BG --> G{"6 Acceptance Gates<br/>G1 Mean R | G2 CI_low | G3 Peak RAM<br/>G4 P99 | G5 Invariants | G6 Delta R <= 0.002"}
        G -- "PASS (all 6)" --> SW["Write Lock Replay + Atomic Pointer Swap"]
        J -. "seq > T_snapshot" .-> SW
        G -- "FAIL (G3 / G1 / G6)" --> FB["Policy Fallback<br/>COMPACTION_DEFERRED or REBUILD_REQUIRED"]
    end

    subgraph Opt ["4. Offline AutoCalibrator"]
        AC["Stage 1 RAM Filter -> Build Sweep -> Search Sweep<br/>1,000-Sample Efron Bootstrap CI -> 6 States"] -. "Selects config" .-> Build
    end
```

---

## 2. Core Native Modules (`cpp/`)

### A. Geometry Allocation (`cpp/budget_allocator.hpp`)
- **`GeometrySignal` & `BudgetAllocator`:** Computes per-vertex Levina–Bickel Maximum Likelihood Intrinsic Dimensionality ($\text{LID}_i$) and mean probe sparsity ($\text{sparsity}_i = \ln(\max(10^{-6}, \bar{d}_i))$) from `k1 = 15` strided neighbor probes during batch index construction.
- Standardizes both signals with population variance floor ($\sigma^2 \ge 10^{-8}$) clamped to $[-3.0, +3.0]$, combines them using production weights $\alpha_{\text{lid}} = 0.5$ and $\beta_{\text{spars}} = 0.5$, applies exponential scaling, and discretizes integer Layer-0 budgets via **Hare–Niemeyer largest-remainder apportionment** bounded within $[M_{\min}, M_{\max}]$.
- Layer Decoupling restricts geometric degree scaling to **Layer 0** ($\beta_0 = 1.0$) while keeping upper skip layers ($\beta_{\text{upper}} = 0.0$) at uniform nominal out-degree $M_{\text{base}}$ and pruning exclusively via **Strict RNG** (`keep_pruned_connections = false`).

### B. Proximity Graph, AVX2 ADC & Memory Purging (`cpp/adaptive_hnsw.hpp`)
- **`AdaptiveHNSWIndex`:** Core hierarchical graph supporting L2 and Cosine distances, strict RNG edge pruning, per-node degree bounds, `VisitedTagPool`, and tombstone masking (`mark_deleted`).
- **`ScalarQuantizer` (SQ8) & `ScalarQuantizer4Bit` (SQ4):** Quantizes stored vectors per dimension into uniform 8-bit (`uint8_t`) or packed 4-bit codes with AVX2 Asymmetric Distance Computation (`_mm256_maddubs_epi16`, `_mm256_madd_epi16`) against unquantized FP32 queries.
- **`drop_raw_vectors()`:** Explicitly deallocates raw FP32 vector payloads once pure SQ8/SQ4 ADC mode is engaged, preventing silent dual vector residency (removing `48.83 MB` of `78.47 MB` index-owned RAM on SIFT-100K FP32).
- **`MemoryBreakdown` & `ProcessMemoryMetrics`:** Reports exact byte-level accounting separately for graph adjacency, vector buffers, and auxiliary metadata, distinct from OS-level process working set (`GetProcessMemoryInfo` / `getrusage`).

### C. Dynamic Maintenance & Dual-Residency Serving (`cpp/adaptive_hnsw.hpp`)
- **Soft Transit Bridges:** Search traverses through tombstoned nodes (`mark_deleted`) to preserve graph reachability without returning deleted IDs in top-$k$ results.
- **Multi-Layer Strict RNG Compaction:** Rewires active neighbors across two-hop neighborhoods on all layers using Strict RNG pruning rather than leaving orphan pockets.
- **`ServingIndexManager`:** Holds dual-residency active and candidate index pointers (`evaluate_and_replace`), evaluates candidate quality across **6 admission gates** (mean recall `G1`, bootstrap lower bound `G2`, candidate + active dual peak RAM `G3`, P99 latency `G4`, graph structural invariants `G5`, non-regression delta `G6 <= 0.0020`), replays sequence-numbered `MutationRecord` deltas under an exclusive write lock, and performs an atomic pointer swap.

### D. Offline SLA Optimizer (`cpp/auto_calibrator.hpp`)
- **`AutoCalibrator`:** Executes a 3-stage offline solver:
  1. **Analytic RAM Pruning:** Filters `(M, efConstruction, Precision)` candidates exceeding `CalibrationConstraints::max_memory_mb` analytically before allocating indices.
  2. **Empirical Build & Search Sweeps:** Builds surviving configurations and evaluates held-out/calibration query workloads with non-parametric **1,000-sample Efron bootstrap** confidence intervals.
  3. **6-State Classification (`FeasibilityStatus`):** Emits `VERIFIED_FEASIBLE`, `PROVISIONALLY_FEASIBLE`, `VALIDATION_FAILED`, `INFEASIBLE_WITHIN_SEARCH_SPACE`, `INVALID_REQUIREMENTS`, or `EVALUATION_ERROR`.

---

## 3. Python Package, REST API & Frontend Workbench

- **Python Package (`adaptivevec/`):**
  - `_adaptivevec_cpp` (`cpp/bindings.cpp` via `pybind11`): Exposes `AdaptiveHNSWIndex`, `PolicyConfig`, `AllocationStrategy`, `CalibrationConstraints`, `CalibrationReport`, `ServingIndexManager`, and `calibrate_index` directly to Python.
  - High-level wrappers: [`adaptivevec/adaptive_vec.py`](../adaptivevec/adaptive_vec.py) (`AdaptiveVec`), pure-Python reference & visualization helpers ([`adaptive_hnsw.py`](../adaptivevec/adaptive_hnsw.py), [`hnsw_base.py`](../adaptivevec/hnsw_base.py), [`signals.py`](../adaptivevec/signals.py), [`policy.py`](../adaptivevec/policy.py), [`quantization.py`](../adaptivevec/quantization.py), [`semantic_search.py`](../adaptivevec/semantic_search.py)).
- **FastAPI Backend (`server.py`):** Exposes `/api/status`, `/api/dataset/generate`, `/api/index/build`, `/api/graph/projection`, `/api/search`, `/api/benchmark/run`, and `/api/semantic/*`, and serves the static studio bundle in `frontend/` (also deployed by `.github/workflows/deploy-pages.yml`).
- **Interactive Workbench (`frontend-react/`):** React 19 + Vite + TypeScript visualization studio displaying verified benchmark matrices, query traversal inspection, and manifold diagnostics.
