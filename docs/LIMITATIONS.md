# Known Limitations, Negative Results & Scope Boundaries

AdaptiveVec is a **research prototype**, not production database middleware. In accordance with rigorous scientific reporting, documented failures, boundary regimes, and methodological caveats are preserved openly alongside positive results.

---

## 1. Empirical Negative Utility Boundaries

### A. Dense 384D Embeddings (`Transformer-384D`)
- **Observation (`experiments/phase_5_3_cross_dataset_validation.json`):** Whereas Normalized Exponential geometry allocation boosts SIFT-100K throughput (`+24.01%`) and SIFT-500K throughput (`+15.43%`), on `57,893`-vector `Transformer-384D` embeddings (`B_0 = 926,288`) it **decreases QPS by `-27.89%`** (`11,525.1` vs `15,982.2`) and increases P95 latency (`1.930` vs `1.188 ms`) in exchange for only `+0.35 pp` recall (`0.9453` vs `0.9418`).
- **Implication:** High-dimensional semantic embeddings with flatter intrinsic distance variance benefit less from uneven Layer-0 degree concentration than multi-manifold SIFT distributions.

### B. 4-Bit Scalar Quantization (`SQ4`) Recall Collapse
- **Observation (`experiments/phase_6_4_fresh_precision_memory.json`):** Although Pure SQ4 compresses vector memory by `87.5%` (`6.10 MB` on SIFT-100K) and reaches `0.9974` recall on sparse SIFT-10K, recall **collapses by `-11.00 pp` to `0.8810`** on denser SIFT-100K, disqualifying it from high-recall (`>= 0.95`) SLAs.

### C. Two-Stage FP32 Re-Ranking Penalty
- **Observation (`experiments/phase_6_1_quantization_memory_audit.json`):** Re-ranking SQ8 candidates against retained FP32 vectors at $2\times$ shortlist size forces random memory dereferences across uncompressed 512-byte vectors (`8` cache lines per 128D vector), collapsing SIFT-10K QPS by **`9.45x`** (`47,576.0 -> 5,036.5 QPS`). Notice: hardware PMU L3 cache miss counters were not directly profiled; the cache-line explanation is an analytical memory-access model paired with measured throughput.

---

## 2. Rejected Prototypes (Preserved in Codebase & History)

1. **Query-Time `Ada-ef` & PID Telemetry Controllers (`experiments/phase_5_0_architectural_changes.json`):** Runtime parameter adjustment introduced atomic synchronization contention, P99 tail latency regressions, and up to `18%` CPU overhead from reference telemetry.
2. **Uncertainty-Aware Early Exit & Fixed `p=4` Patience (`experiments/phase_4_3_patience_ablation.json`):** Predictor inference latency (`321 us` per query vs `15 us` saved) reduced QPS by **`-31.75%`**; naive fixed patience `p=4` dropped recall by **`-2.25 pp`**.
3. **Geometry-Conditioned Pruning (`GCP`) (`experiments/phase_5_1_pruning_ablation.json`):** Trimmed `-1.63%` edges while reducing QPS `-13.63%` (`22,483` vs `26,032`) and recall `-0.26 pp` relative to Strict RNG.
4. **Per-Node Mixed Precision (`FP32/SQ8/SQ4`) (`CHG-05`):** Stride and quantization-scale mismatches across mixed neighbor types collapsed Transformer-384D recall to `18%`.
5. **Upper-Layer Geometric Scaling (`experiments/phase_5_2_layer_allocation_ablation.json`):** Constraining peripheral node degrees on hierarchy levels $l \ge 1$ fragmented long-range skip highways, proving Layer Decoupling ($\beta_{\text{upper}} = 0.0$) necessary.

---

## 3. Concurrency, Dual Residency & Scope Constraints

- **Dual-Residency Memory Spike Under Churn (`Gate 3`):** Keeping the active serving index immutable during background rebuild/compaction requires peak RAM for both active and candidate graphs (`143.98 MB > 120.0 MB` at 10% SIFT-100K churn), forcing `COMPACTION_DEFERRED`. Preserving availability under `COMPACTION_DEFERRED` also leaves conservative statistical compliance unestablished when `CI_low < R_target` (`0.9794 < 0.9800`).
- **Mutation Journal Replay Pause vs. Post-Replay Mutations:** Pointer-only background swaps pause readers for `281.5–360.9 us` (`~0.014 ms` pointer assignment), whereas replaying 350 concurrent buffered mutations (`200I/100D/50U`) under an exclusive write lock incurs an **`11.68 ms` lock pause** due to inline re-indexing of 200 insertions. Concurrent writes replayed *under swap lock* are not re-evaluated by offline recall/latency gates prior to visibility.
- **External baseline comparison.** The recorded SIFT-100K sweep compares uniform AdaptiveVec and hnswlib with equal search widths and different achieved recall. It contains no measured external memory values. Other experiments use different query counts or requested output sizes. See the [external run](../experiments/phase_6_4_external_comparisons.json) and the [current preprint](../pdf/AdaptiveVec_Research_Paper.pdf).
- **Scope & Hardware Boundaries:** Experiments cover datasets up to `500,000` vectors (`128D` and `384D`) on a single commodity x86-64 laptop (`AVX2/FMA`). Billion-scale sharding, disk-backed ANN (`DiskANN`), distributed consensus, WAL durability across crashes, and GPU kernels are outside the current scope. Also see [`production_readiness_limitations.md`](production_readiness_limitations.md) and [`streaming_allocation_limitations.md`](streaming_allocation_limitations.md).
