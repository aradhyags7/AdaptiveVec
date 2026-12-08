# AdaptiveVec Development History & Empirical Evolution (Phases 0–6.4)

AdaptiveVec evolved across nine sequential research and engineering audits, documented transparently from prototype failures through final scientific closure at checkpoint `7936c61`.

---

## Phase Timeline

1. **Phases 0–0.5 (Correctness & SIMD Baseline):** Validated exact L2/Cosine distance invariants, `.fvecs` / ground-truth integrity against Faiss `IndexFlatL2`, and AVX2/FMA SIMD inner kernels (`experiments/phase_0_verification_report.md`, `experiments/phase_0_5_performance_report.md`).
2. **Phase 1 (Bridge-Aware Connectivity):** Investigated routing stagnation and hub bottlenecks (`experiments/phase_1_bridge_aware_report.md`).
3. **Phases 2–2.1 (Mixed Precision Failure & Numerical Recovery):** Evaluated per-node heterogeneous precision (`FP32/SQ8/SQ4`), discovered `CHG-05` recall collapse (`18%` on Transformer-384D) due to distance scale distortion, and restored correctness via uniform SQ8 Asymmetric Distance Computation (`experiments/phase_2_1_root_cause_report.md`).
4. **Phase 3 (Offline AutoCalibration Prototype):** Built initial constraint-guided search optimizer and held-out validation splits (`experiments/phase_3_calibration_report.md`).
5. **Phases 4–4.3 (Runtime Controllers Rejected):** Implemented and ablated query-time `Ada-ef` PID feedback, safety envelopes, and uncertainty-based early exit. Root-cause audits showed runtime predictor cost (`321 us`) exceeded distance computation savings (`15 us`), cutting throughput by `-31.75%`, while telemetry overhead consumed up to `18%` CPU (`experiments/phase_4_3_final_report.md`). Query-time adaptation was removed from the hot path.
6. **Phases 5.0–5.3 (Architectural Recovery & Geometry Isolation):** Replaced runtime controllers with construction-time **Normalized Exponential Geometry Allocation** ($\alpha_{\text{lid}}=0.5, \beta_{\text{spars}}=0.5$), **Layer Decoupling** ($\beta_0=1.0, \beta_u=0.0$), **Hare–Niemeyer quota conservation**, and **Strict RNG pruning** (`keep_pruned_connections=false`), validated across fixed-budget shuffled/reversed controls and cross-dataset bounds (`SIFT-500K` vs `Transformer-384D`) (`experiments/phase_5_3_final_report.md`).
7. **Phases 6.0–6.2 (Integration & Root-Cause Closure):** Integrated dual-residency `ServingIndexManager`, 6-gate admission control, append-only mutation replay, and isolated fresh-process RAM auditing (`benchmark_fresh_precision.cpp`) after identifying heap fragmentation carry-over in sequential CRT measurements (`docs/phase_6_2_root_cause_analysis.md`).
8. **Phases 6.3–6.4 (`7936c61`, Final Scientific Integrity Closure):**
   - Verified production signal weights (`0.5 / 0.5`) in `cpp/budget_allocator.hpp` and production runners.
   - Separated four quantities previously conflated (`1.6M` nominal quota vs. `3.2M` reserved slots vs. realized bidirectional edge counts vs. graph RAM).
   - Removed dual FP32+SQ8 retention via `drop_raw_vectors()` after measuring the `-9.45x` re-rank throughput cliff.
   - Corrected held-out split hygiene in `phase6_4_runner.cpp` and reconciled concurrent mutation replay (`11.68 ms` / `350` ops) against non-replay swap latency (`281.5–360.9 us`) and 10% churn `COMPACTION_DEFERRED` statistical limits (`experiments/phase_6_4_final_report.md`).
9. **Manuscript V4.1 & Repository Release Cleanup (`release/academic-research-artifact`):** Corrected `hnswlib` v0.8.0 API characterization and all 20 BibTeX citations `[1]–[20]`, consolidated active frontend (`frontend-react/`) and canonical paper PDF (`pdf/AdaptiveVec_Research_Paper.pdf` / `research/paper/`), scrubbed local machine paths from documentation, and indexed primary artifacts in `experiments/manifest.json`.
