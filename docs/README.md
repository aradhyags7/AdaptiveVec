# AdaptiveVec Documentation Index

## Canonical Technical Guides (Recommended Entry Points)

| Document | Audience & Scope |
| :--- | :--- |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | System overview: construction-time geometry allocation (`BudgetAllocator`), pure SQ8 ADC (`drop_raw_vectors()`), `ServingIndexManager` dual-residency & 6-gate swap protocol, offline `AutoCalibrator`, Python bindings, and FastAPI/React workbench |
| [`METHODOLOGY.md`](METHODOLOGY.md) | Mathematical formulations, standardization & Hare-Niemeyer discretization (`alpha_lid=0.5, beta_spars=0.5`), isolated subprocess RAM accounting, 1,000-sample Efron bootstrap CIs, and control designs |
| [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | Build toolchain, native and Python checks, evidence runners, and preprint build instructions |
| [Verification results](release/verification-results.json) | Isolated Windows build, tests, and benchmark and preprint checksum checks |
| [`LIMITATIONS.md`](LIMITATIONS.md) | Measured negative findings, rejected prototypes (`Ada-ef`, GCP, per-node mixed precision, uncertainty exit), concurrency lock/post-replay caveats, and scope bounds |
| [`DEVELOPMENT_HISTORY.md`](DEVELOPMENT_HISTORY.md) | Chronological evolution across Phases 0–6.4, root causes of historical contradictions, and architectural consolidation at research checkpoint `7936c61` |

---

## Detailed Phase & Milestone Reports (Historical & Closure Records)

- **Milestone Evidence Ledgers:** [`milestone_1_geometry_intelligence.md`](milestone_1_geometry_intelligence.md), [`milestone_2_resource_efficient_retrieval.md`](milestone_2_resource_efficient_retrieval.md), [`milestone_3_dynamic_self_healing_index.md`](milestone_3_dynamic_self_healing_index.md), [`milestone_4_automatic_resource_optimization.md`](milestone_4_automatic_resource_optimization.md), [`verified_contribution_ledger.md`](verified_contribution_ledger.md), [`final_four_milestone_evidence.md`](final_four_milestone_evidence.md), [`final_benchmark_claim_ledger.md`](final_benchmark_claim_ledger.md)
- **Phase Closure & Defect Audits:** [`phase_6_2_root_cause_analysis.md`](phase_6_2_root_cause_analysis.md), [`phase_6_2_corrective_engineering_log.md`](phase_6_2_corrective_engineering_log.md), [`phase_6_3_corrective_engineering_log.md`](phase_6_3_corrective_engineering_log.md), [`phase_6_4_corrective_engineering_log.md`](phase_6_4_corrective_engineering_log.md), [`phase_6_4_dynamic_maintenance_investigation_report.md`](phase_6_4_dynamic_maintenance_investigation_report.md), [`phase_6_4_targeted_closure_report.md`](phase_6_4_targeted_closure_report.md)
- **Contracts & Prior-Art Analyses:** [`numerical_correctness_contract.md`](numerical_correctness_contract.md), [`runtime_safety_contract.md`](runtime_safety_contract.md), [`production_readiness_limitations.md`](production_readiness_limitations.md), [`streaming_allocation_limitations.md`](streaming_allocation_limitations.md), [`research_novelty_and_prior_art.md`](research_novelty_and_prior_art.md), [`academic_defense_questions.md`](academic_defense_questions.md), [`manuscript_errata.md`](manuscript_errata.md)
