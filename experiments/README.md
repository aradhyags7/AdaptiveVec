# AdaptiveVec Experimental Artifacts Index

This directory preserves **raw experimental outputs and phase audit reports** across AdaptiveVec's development phases (Phases 0–6.4), ending at research checkpoint `7936c61`. [The manifest](manifest.json) preserves original CRLF SHA-256 values and adds the equivalent LF Git-blob hashes for other checkouts. The [current preprint's separate measurement bundle](../research/paper/conference/evidence/) contains the precision and independent calibration reruns.

> **Scientific Integrity Policy:** Raw JSON artifacts, including negative results, failed ablations, and deferred/infeasible SLA trials, are preserved verbatim and never edited for presentation.

---

## Primary Evidence Artifacts (Referenced in V4.1 Manuscript)

### 1. Geometry-Aware Graph Intelligence & Controls (`Milestone I`)

| Artifact | Dataset (`N`, `D`) | Precision | Focus / Configuration | Key Measured Result & Bounds |
| :--- | :--- | :--- | :--- | :--- |
| [`phase_6_1_geometry_reproduction.json`](phase_6_1_geometry_reproduction.json) | SIFT-100K (`100K`, `128`) | FP32 | Fixed Layer-0 quota (`B0 = 1,600,000`), `efC=120`, `efS=64`, `beta_0=1.0`, `beta_u=0.0` | Normalized Exponential reaches `3,091.0 QPS` (`+24.01%`) & `0.486 ms` P95 (`-37.62%`) at `0.9926` R@10; Shuffled drops `-23.01%` QPS; Reversed gets `+0.22 pp` R@10 at `+5.60%` dist evals |
| [`phase_6_4_geometry_implementation_audit.json`](phase_6_4_geometry_implementation_audit.json) | SIFT-100K (`100K`, `128`) | FP32 | Production code weight & quota verification | Confirms `alpha_lid=0.5, beta_spars=0.5`, Hare-Niemeyer Layer-0 conservation, `3,200,000` reserved reciprocal slots |
| [`phase_6_4_streaming_budget_audit.json`](phase_6_4_streaming_budget_audit.json) | SIFT-10K (`10K`, `128`) | FP32 | Streaming vs batch quota parity | Starts at `160,000` assigned and `254,738` directed edges. After compaction it records `180,780` assigned, `340,486` directed edges and a `180,000` nominal target. |
| [`phase_5_3_cross_dataset_validation.json`](phase_5_3_cross_dataset_validation.json) | SIFT-500K (`500K`, `128`) & Transformer-384D (`57,893`, `384`) | FP32 | Scale & dense embedding generalization | SIFT-500K: `+15.43% QPS` (`12,901.6` vs `11,176.6`), `-42.01% P95`. **Limitation on 384D:** QPS drops (`11,525.1` vs `15,982.2`) for `+0.35 pp` recall |
| [`phase_6_4_external_comparisons.json`](phase_6_4_external_comparisons.json) | SIFT-100K (`100K`, `128`) | FP32 | Single-thread `k=10` sweep against hnswlib at equal search widths | At width 64: AdaptiveVec `0.9826` recall, `4,284.25` QPS; hnswlib `0.9774` recall, `5,420.11` QPS. The runner does not measure external index memory. |

### 2. Pure SQ8 Quantization & Memory Ownership (`Milestone II`)

| Artifact | Dataset (`N`, `D`) | Precision | Focus / Configuration | Key Measured Result & Bounds |
| :--- | :--- | :--- | :--- | :--- |
| [`phase_6_4_fresh_precision_memory.json`](phase_6_4_fresh_precision_memory.json) | SIFT-100K (`100K`, `128`) | FP32, SQ8, SQ4 | Fresh isolated subprocess RAM & working set | Pure SQ8 ADC cuts owned RAM `-46.66%` (`78.47 -> 41.85 MB`) & WS `-39.31%` (`93.42 -> 56.70 MB`) at `0.9770` R@10; SQ4 collapses to `0.8810` R@10 |
| [`phase_6_1_quantization_memory_audit.json`](phase_6_1_quantization_memory_audit.json) | SIFT-10K (`10K`, `128`) | FP32, SQ8, SQ8+FP32 | Sequential CRT cache audit & rerank cost | Pure SQ8 reaches `47,576.0 QPS` (`+70.1%` over FP32 `27,965.0`); `2x` FP32 rerank collapses QPS `-9.45x` to `5,036.5` |
| [`phase_6_4_quantization_reproduction.json`](phase_6_4_quantization_reproduction.json) | SIFT-10K (`10K`, `128`) | FP32, SQ8, SQ4 | Isolated quantization recall & memory verification | Confirms `0.9974` SQ4 recall on sparse SIFT-10K vs collapse on dense SIFT-100K |

### 3. Dynamic Self-Healing, Admission Control & Concurrency (`Milestone III`)

| Artifact | Dataset / Workload | Precision | Focus / Configuration | Key Measured Result & Bounds |
| :--- | :--- | :--- | :--- | :--- |
| [`phase_6_4_dynamic_maintenance_investigation.json`](phase_6_4_dynamic_maintenance_investigation.json) | SIFT-100K (`100K`, `128`) | FP32 / SQ8 | 10%, 25%, 50% churn lifecycle under `120.0 MB` peak budget, `R >= 0.9800` | 10% triggers `COMPACTION_DEFERRED` (`143.98 MB > 120 MB`, `CI_low=0.9794`); 25% compacted (`0.9786`/`0.9865`); the evaluated 50% rebuild reaches `0.9878` recall (`113.00 MiB` two-index ownership, `3.952 s`) |
| [`phase_6_4_compaction_quality_audit.json`](phase_6_4_compaction_quality_audit.json) | SIFT-100K (`100K`, `128`) | FP32 | Multi-Layer 2-hop Strict RNG replenishment | Recovers 25% churn recall from `0.9280` to `0.9786` (`ef=64`) / `0.9865` (`ef=96`) |
| [`phase_6_4_concurrency_validation.json`](phase_6_4_concurrency_validation.json) | 4R / 2W / 1 Replacer | FP32 | Dual-residency pointer swap & mutation journal replay | `350` concurrent mutations (`200I/100D/50U`) replayed (`11.68 ms` lock pause, `0` lost); non-replay swap pause `281.5–360.9 us` (`~0.014 ms` pointer swap) |

### 4. AutoCalibrator & Formal SLA Feasibility (`Milestone IV`)

| Artifact | Dataset (`N`, `D`) | SLA Target | Key Measured Result & Bounds |
| :--- | :--- | :--- | :--- |
| [`phase_6_4_exact_calibrator_regression.json`](phase_6_4_exact_calibrator_regression.json) | SIFT-10K (`10K`, `128`) | `R>=0.92`, `RAM<=4.5 MB`, `P99<=5 ms` | Trial 10 (`M=8, efC=30, efS=64, SQ8`) reports `R=0.9416`, `3.38 MiB` owned memory, and `0.33 ms` P99 in the historical overlapping-query protocol. The [disjoint rerun](../research/paper/conference/evidence/calibration.json) records `0.9366` recall. |
| [`phase_6_4_sla_integrity.json`](phase_6_4_sla_integrity.json) | Transformer-384D (`57,893`, `384`) | `R>=0.95`, `RAM<=150 MB`, `P99<=15 ms` | Pre-build 5K returns `VALIDATION_FAILED`; post-compaction recalibration (`efS=96`, SQ8) achieves `R=0.9720`, `56.61 MB`, `7.38 ms` P99 (`VERIFIED_FEASIBLE`) |
| [`phase_6_2_constraint_validation.json`](phase_6_2_constraint_validation.json) | SIFT-100K / Synthetic | Tight feasibility regimes | Exercises all 6 formal feasibility states including `INFEASIBLE_WITHIN_SEARCH_SPACE` (`5.68 s` sweep on SIFT-10K `M<=3.2 MB`) |

### 5. Documented Negative Findings & Rejected Prototypes

| Artifact | Mechanism Evaluated | Measured Failure Mode |
| :--- | :--- | :--- |
| [`phase_5_0_architectural_changes.json`](phase_5_0_architectural_changes.json) | Runtime `Ada-ef` PID controllers & per-node mixed precision (`CHG-05`) | Telemetry added up to `18%` CPU overhead; mixed precision collapsed Transformer-384D recall to `18%` |
| [`phase_4_3_patience_ablation.json`](phase_4_3_patience_ablation.json) | Uncertainty-aware early termination & fixed patience `p=4` | Predictor latency (`321 us` vs `15 us` saved) cut QPS `-31.75%`; fixed `p=4` dropped recall `-2.25 pp` |
| [`phase_5_1_pruning_ablation.json`](phase_5_1_pruning_ablation.json) | Geometry-Conditioned Pruning (`GCP`) | Trimmed `-1.63%` edges while reducing QPS `-13.63%` and recall `-0.26 pp` vs Strict RNG |
| [`phase_5_2_layer_allocation_ablation.json`](phase_5_2_layer_allocation_ablation.json) | Uniform & upper-layer geometric pruning | Severed cross-cluster skip highways on levels `l >= 1`, validating Layer Decoupling (`beta_u = 0.0`) |

---

## Historical Phase & Utility Files

All remaining `phase_0_*` through `phase_6_3_*`, `*_500k.json`, and Python sweep helper files in this directory record the sequential experimental history and earlier regression audits referenced by `phase_*_report.md` files and [`../docs/DEVELOPMENT_HISTORY.md`](../docs/DEVELOPMENT_HISTORY.md). Note that `phase_4_1_safety_tests.json` is also the output path written by CTest target `test_runtime_safety`.
