/* Corpus Registry & Dimensionality Matrix Stage */
import React from 'react';
import { useBenchmark } from '../context/useBenchmark';
import { motion, useReducedMotion } from 'framer-motion';
import type { Transition } from 'framer-motion';
import { CheckCircle2 } from 'lucide-react';
import styles from './CanvasShared.module.css';

export const DatasetCanvas: React.FC = () => {
  const { hardware } = useBenchmark();
  const shouldReduceMotion = useReducedMotion();

  const getEntranceProps = (idx: number) => ({
    initial: shouldReduceMotion ? false : { opacity: 0, y: 8 },
    animate: { opacity: 1, y: 0 },
    transition: (shouldReduceMotion
      ? { duration: 0 }
      : { type: 'spring', stiffness: 480, damping: 38, delay: idx * 0.035 }) as Transition
  });

  return (
    <div className={styles.canvasContainer}>
      {/* Precision Workspace Bar */}
      <div className={styles.workspaceBar}>
        <div className={styles.barLeft}>
          <span className="text-xs font-semibold text-primary">Corpus Registry & Dimensionality Matrix</span>
          <span className={styles.barSep}>/</span>
          <span className="badge-pill emerald">
            <CheckCircle2 size={11} />
            <span>4 / 4 Corpora Evaluated (100% Real Empirical Data)</span>
          </span>
          <span className="badge-pill accent">SIFT-500K • 64-D Topology • 384-D NLP • Dynamic Churn</span>
        </div>

        <div className={styles.barRight}>
          <span className="text-xs text-muted tabular-nums">
            Evaluated Hardware: {hardware.model} ({hardware.cores}C/{hardware.threads}T)
          </span>
        </div>
      </div>

      {/* 4-Quadrant Corpus Matrix */}
      <div className={styles.datasetMatrixStage}>
        {/* Quadrant 1: SIFT-100K, SIFT-250K & SIFT-500K (Active Scale Testbed) */}
        <motion.div
          {...getEntranceProps(0)}
          className={`${styles.datasetQuad} ${styles.datasetQuadActive}`}
        >
          <div className={styles.datasetQuadHeader}>
            <div className="flex items-center gap-2">
              <span className={styles.datasetQuadTitle}>SIFT-100K, 250K & 500K Scale Expansion</span>
            </div>
            <span className="badge-pill emerald">
              <CheckCircle2 size={11} />
              <span>Active • Evaluated to 500K</span>
            </span>
          </div>

          <p className="text-xs text-secondary">
            Standard computer-vision local image feature descriptors (128-D FP32). Scaled 5.0× from 100K up to 500,000 base vectors on local Intel Core 5 210H hardware to validate algorithm scaling properties.
          </p>

          <div className={styles.datasetSpecGrid}>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>Evaluated Scales:</span>
              <span className={styles.specVal}>100K, 250K & 500,000 Vectors</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>Dimensionality:</span>
              <span className={styles.specVal}>128-D FP32 (Euclidean L2)</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>500K Realized Edges:</span>
              <span className={`${styles.specVal} text-emerald`}>12,506,570 (B0=8.0M quota)</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>500K Throughput (QPS):</span>
              <span className={`${styles.specVal} text-accent-glow`}>12,901.6 (+15.43% vs Uniform)</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>500K P95 / Graph RAM:</span>
              <span className={`${styles.specVal} text-emerald`}>1.270 ms (-42.0%) &bull; 178.42 MB</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>500K Recall@10:</span>
              <span className={`${styles.specVal} text-accent-glow`}>0.9848 (vs 0.9842 Uniform)</span>
            </div>
          </div>

          <div className="text-xs text-muted font-mono" style={{ fontSize: '10px' }}>
            Empirical Scaling Sweep: 100K &rarr; 250K &rarr; 500K complete &bull; Hardware: {hardware.model} (12 Threads, AVX2/FMA)
          </div>
        </motion.div>

        {/* Quadrant 2: Synthetic-Multi-Cluster */}
        <motion.div
          {...getEntranceProps(1)}
          className={styles.datasetQuad}
        >
          <div className={styles.datasetQuadHeader}>
            <span className={styles.datasetQuadTitle}>Synthetic-Multi-Cluster</span>
            <span className="badge-pill emerald">
              <CheckCircle2 size={11} />
              <span>Evaluated</span>
            </span>
          </div>

          <p className="text-xs text-secondary">
            Controlled Gaussian mixture manifold with 8 dense clusters connected by sparse bridge regions to stress adaptive degree allocation and hubness avoidance.
          </p>

          <div className={styles.datasetSpecGrid}>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>Base Vectors / Queries:</span>
              <span className={styles.specVal}>50,000 / 1,000</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>Dimensionality:</span>
              <span className={styles.specVal}>64-D FP32</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>Geometry Model:</span>
              <span className={styles.specVal}>8 Gaussian Centroids + Bridge Noise</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>Local LID Spread:</span>
              <span className={`${styles.specVal} text-accent`}>8.4 &ndash; 28.6</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>Peak Throughput:</span>
              <span className={`${styles.specVal} text-accent-glow`}>7,420.7 QPS (+50.45%)</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>RAM Footprint:</span>
              <span className={`${styles.specVal} text-emerald`}>8.37 MB (Step 6 SQ8)</span>
            </div>
          </div>

          <div className="text-xs text-muted font-mono" style={{ fontSize: '10px' }}>
            Validation: Confirms hubness mitigation prevents premature disconnectivity.
          </div>
        </motion.div>

        {/* Quadrant 3: MiniLM-50K-MultiDomain (Sentence Transformers, 384D) */}
        <motion.div
          {...getEntranceProps(2)}
          className={styles.datasetQuad}
        >
          <div className={styles.datasetQuadHeader}>
            <span className={styles.datasetQuadTitle}>MiniLM-50K-MultiDomain (Sentence Transformers)</span>
            <span className="badge-pill emerald">
              <CheckCircle2 size={11} />
              <span>Active • Frontier 4 Evaluated</span>
            </span>
          </div>

          <p className="text-xs text-secondary">
            Dense 384-D semantic text embeddings (all-MiniLM-L6-v2) across 5 domains: SciFact, NFCorpus, ArguAna, Webmasters, and Android. Evaluated with 4-bit sub-byte quantization (SQ4) and dynamic ef.
          </p>

          <div className={styles.datasetSpecGrid}>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>Base Vectors / Queries:</span>
              <span className={styles.specVal}>57,893 / 1,000</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>Dimensionality:</span>
              <span className={styles.specVal}>384-D FP32 (L2 Metric Space)</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>SQ8 AutoCalibrator SLA:</span>
              <span className={`${styles.specVal} text-emerald`}>56.61 MB Owned (VERIFIED_FEASIBLE)</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>Geometry Bound (384D):</span>
              <span className={`${styles.specVal} text-accent-glow`}>11,525 vs 15,982 QPS (-27.89%)</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>SLA Tail Latency (P99):</span>
              <span className={styles.specVal}>7.38 ms @ 487.2 QPS (efS=96 SQ8)</span>
            </div>
            <div className={styles.datasetSpecItem}>
              <span className={styles.specKey}>Verified SLA Recall@10:</span>
              <span className={`${styles.specVal} text-emerald`}>0.9720 SLA &bull; +0.35 pp Geo</span>
            </div>
          </div>

          <div className="text-xs text-muted font-mono" style={{ fontSize: '10px' }}>
            Empirical 384D NLP benchmark complete &bull; Hardware: {hardware.model} (AVX2 SIMD nibble interleaving)
          </div>
        </motion.div>

        {/* Quadrant 4: SIFT-50K Dynamic Streaming Deletions & Healing */}
        <motion.div
          {...getEntranceProps(3)}
          className={styles.datasetQuad}
        >
            <div className={styles.datasetQuadHeader}>
              <span className={styles.datasetQuadTitle}>SIFT-100K Dynamic Churn, 6-Gate Serving &amp; Replay</span>
              <span className="badge-pill emerald">
                <CheckCircle2 size={11} />
                <span>Checkpoint 7936c61 Verified</span>
              </span>
            </div>

            <p className="text-xs text-secondary">
              Continuous churn evaluation on SIFT-100K (10%, 25%, 50%) under 120.0 MB peak dual-residency SLA and R&ge;0.9800 target with sequence-numbered mutation replay.
            </p>

            <div className={styles.datasetSpecGrid}>
              <div className={styles.datasetSpecItem}>
                <span className={styles.specKey}>10% Churn Policy:</span>
                <span className={styles.specVal}>COMPACTION_DEFERRED (143.98 MB peak)</span>
              </div>
              <div className={styles.datasetSpecItem}>
                <span className={styles.specKey}>25% Churn Compacted:</span>
                <span className={styles.specVal}>0.9786 (ef=64) / 0.9865 (ef=96)</span>
              </div>
              <div className={styles.datasetSpecItem}>
                <span className={styles.specKey}>50% Churn Rebuild Candidate:</span>
                <span className={`${styles.specVal} text-emerald`}>0.9878 Recall [0.9844, 0.9912] · Rebuild required</span>
              </div>
              <div className={styles.datasetSpecItem}>
                <span className={styles.specKey}>Two-index Memory / Build Time:</span>
                <span className={`${styles.specVal} text-accent-glow`}>113.00 MiB (&le;120 MiB) in 3.952 s</span>
              </div>
              <div className={styles.datasetSpecItem}>
                <span className={styles.specKey}>350-Op Journal Replay:</span>
                <span className={`${styles.specVal} text-emerald`}>11.68 ms write-lock (0 lost ops)</span>
              </div>
              <div className={styles.datasetSpecItem}>
                <span className={styles.specKey}>No-Replay Swap Pause:</span>
                <span className={`${styles.specVal} text-accent-glow`}>281.5 &ndash; 360.9 &mu;s (~14 &mu;s swap)</span>
              </div>
            </div>

          <div className="text-xs text-muted font-mono" style={{ fontSize: '10px' }}>
            Empirical Dynamic Churn Sweep complete &bull; Hardware: {hardware.model} (Striped Mutex Healing)
          </div>
        </motion.div>
      </div>
    </div>
  );
};
