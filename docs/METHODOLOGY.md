# Experimental Methodology & Verification Protocol

This document summarizes the experimental design, mathematical definitions, measurement boundaries, and control conditions underlying AdaptiveVec at checkpoint `7936c61`.

---

## 1. Standardized Benchmark Platform & Compiler Configuration

Unless noted otherwise in a specific JSON artifact, native C++ benchmarks were collected on:

- **CPU:** Intel Core 5 210H (8 physical cores, 12 logical threads, AVX2/FMA)
- **Memory & OS:** 16 GB DDR5 RAM, Windows 11 Build 26100
- **Compiler Flags:** `g++ -O3 -mavx2 -mfma -fopenmp -std=c++17` (GCC 14.2.0 for primary manuscript benchmarks; CMake supports GCC/Clang/MSVC)

---

## 2. Geometry Signal Estimation & Quota Conservation

### A. Probing & Standardization
For each vector $x_i$ during batch graph construction, `phase6_1_evidence_runner.cpp` and `BudgetAllocator` (`cpp/budget_allocator.hpp`) compute $k_1 = 15$ strided neighbor probes to evaluate:

1. **Levina–Bickel MLE LID:**
   $$\widehat{\text{LID}}_i = \left( \frac{1}{k_1 - 1} \sum_{j=1}^{k_1 - 1} \ln \frac{d_{i, k_1}}{d_{i, j}} \right)^{-1}$$
2. **Logarithmic Mean Probe Distance (Sparsity):**
   $$s_i = \ln(\max(10^{-6}, \bar{d}_i))$$

Both signals undergo population z-score standardization (variance floor $\sigma^2 \ge 10^{-8}$) clamped to $[-3.0, +3.0]$ and combine linearly with production defaults:

$$\alpha_{\text{lid}} = 0.5, \quad \beta_{\text{spars}} = 0.5, \quad S_i = \alpha_{\text{lid}} \, \tilde{\ell}_i + \beta_{\text{spars}} \, \tilde{s}_i$$

### B. Layer Decoupling & Four-Quantity Accounting
- **Layer Decoupling:** $\beta_0 = 1.0$ modulates Layer-0 forward degree budgets exponentially; upper skip layers keep $\beta_{\text{upper}} = 0.0$ (uniform $M_{\text{base}}$).
- **Hare–Niemeyer Largest-Remainder Discretization:** Continuous target budgets are clipped to $[M_{\min}, M_{\max}]$ and discretized into integer quotas $M_i$ such that nominal assigned forward budgets conserve $\sum_i M_i = N \cdot M_{\text{base}}$ whenever single-pass feasibility ($|\text{deficit}| \le |U_{\pm}|$) holds.
- **Explicit Memory vs. Edge Separation:** AdaptiveVec separates:
  1. Nominal forward Layer-0 quota (`1,600,000` on SIFT-100K, $M=16$),
  2. Reserved Layer-0 reciprocal slot capacity (`3,200,000` for $2 M_i$ slots),
  3. Realized bidirectional edges after Strict RNG pruning (e.g., `257,370` vs `160,000` quota on SIFT-10K in `experiments/phase_6_4_streaming_budget_audit.json`), and
  4. Physical graph RAM (`27.50 MB` at `efC=120`; `25.70 MB` at `efC=64` on SIFT-100K).

### C. Causal Controls (SIFT-100K Fixed Budget)
To isolate topological benefit from degree budget inflation, Milestone I evaluates five fixed-budget controls (`experiments/phase_6_1_geometry_reproduction.json`):
1. **Strict RNG Uniform ($M=16$)**
2. **Normalized Exponential** ($\beta_0=1.0, \beta_u=0.0$)
3. **Normalized Quantile** (discrete quintile mapping)
4. **Shuffled Degree Control** (same degree histogram randomly permuted across vertices — proves vertex-to-geometry alignment matters: QPS drops `-23.01%`)
5. **Reversed Geometry Control** (assigns $M_{\max}=24$ to sparse outliers and $M_{\min}=8$ to hubs — raises recall `+0.22 pp` at `-5.10%` QPS and `+5.60%` distance evaluations)

---

## 3. Isolated Memory Accounting & Quantization Audits

Earlier cumulative in-process runs suffered heap-fragmentation carry-over across sequential index builds. Milestone II separates:
- **Isolated Fresh Subprocess Runs (`cpp/benchmark_fresh_precision.cpp`):** Each precision mode (Pure FP32, Pure SQ8 ADC, Pure SQ4 ADC) executes in a fresh OS process on SIFT-100K (`experiments/phase_6_4_fresh_precision_memory.json`), logging both **Index-Owned RAM** (vector storage + graph adjacency + metadata) and **OS Process Working Set** (`GetProcessMemoryInfo`).
- **Sequential CRT / Cache Audits (`experiments/phase_6_1_quantization_memory_audit.json`):** Contrasts Pure SQ8 (`47,576.0 QPS`) against two-stage SQ8 + $2\times$ FP32 re-ranking (`5,036.5 QPS`, a `-9.45x` penalty on cached SIFT-10K) to explain random FP32 vector dereferencing overhead.

---

## 4. Dynamic Maintenance, Bootstrap Confidence Intervals & Concurrency

- **Statistical Acceptance (`G2`):** Rather than relying on point-estimate mean recall alone, `AutoCalibrator` and `ServingIndexManager` apply **1,000-sample Efron percentile bootstrap** resampling across per-query recall observations to compute 95% confidence bounds (`[CI_low, CI_high]`). `PROVISIONALLY_FEASIBLE` vs. `VERIFIED_FEASIBLE` explicitly flags cases where mean recall exceeds SLA but `CI_low < R_target`.
- **Dual-Residency Peak Budget (`G3`):** During background compaction or fresh rebuild under active serving, Gate 3 evaluates combined peak RAM (`active + candidate`), preventing silent SLA breaches (e.g., `143.98 MB > 120.0 MB` triggers `COMPACTION_DEFERRED` under 10% churn).
- **Concurrency & Mutation Preservation (`cpp/test_concurrent_mutation_preservation.cpp`, `cpp/test_serving_manager_concurrency.cpp`):** Evaluates concurrent readers (`4R`), writers (`2W`), and background replacer (`1`) under both no-replay swaps (`281.5–360.9 us` max pause, `~0.014 ms` pointer swap) and full 350-operation (`200I / 100D / 50U`) journal replay (`11.68 ms` total exclusive write-lock pause, `0` lost mutations).
