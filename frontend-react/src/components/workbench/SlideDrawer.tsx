import React, { useState } from 'react';
import { useBenchmark } from '../../context/useBenchmark';
import { motion, AnimatePresence } from 'framer-motion';
import { X, Download, FileText, CheckCircle2 } from 'lucide-react';
import styles from './SlideDrawer.module.css';

export const SlideDrawer: React.FC = () => {
  const { activeDrawer, closeDrawer, results, hardware, theme, toggleTheme } = useBenchmark();
  const isOpen = activeDrawer !== null;

  // Local state for index builder parameters
  const [degreeM, setDegreeM] = useState(16);
  const [efConstruction, setEfConstruction] = useState(100);
  const [alphaLID, setAlphaLID] = useState(0.50);
  const [betaDensity, setBetaDensity] = useState(0.50);

  const renderContent = () => {
    switch (activeDrawer) {
      case 'data-export':
        return (
          <div className={styles.drawerSection}>
            <div className={styles.sectionNotice}>
              Verified empirical benchmark data sourced directly from <span className="tabular-nums font-semibold">benchmark_results.json</span>. Every figure is evaluated on real hardware (<span className="tabular-nums">{hardware.model}</span>).
            </div>

            <div className={styles.exportButtonGroup}>
              <button
                className={styles.exportBtn}
                onClick={() => {
                  const blob = new Blob([JSON.stringify(results, null, 2)], { type: 'application/json' });
                  const url = URL.createObjectURL(blob);
                  const a = document.createElement('a');
                  a.href = url;
                  a.download = 'adaptivevec_benchmarks.json';
                  document.body.appendChild(a);
                  a.click();
                  document.body.removeChild(a);
                  URL.revokeObjectURL(url);
                }}
              >
                <Download size={13} />
                <span>Export JSON</span>
              </button>

              <button
                className={styles.exportBtn}
                onClick={() => {
                  const headers = "dataset,configuration,n_samples,dim,qps,recall_at_10,total_edges,nominal_l0_quota,memory_mib,memory_scope,build_time_sec\n";
                  const rows = results.map(r => [
                    `"${r.dataset}"`, `"${r.configuration}"`, r.n_samples, r.dim, r.qps, r.recall_at_10,
                    r.total_edges, r.nominal_l0_quota, r.memory_mb, r.memory_scope, r.build_time_sec,
                  ].join(',')).join('\n');
                  const blob = new Blob([headers + rows], { type: 'text/csv' });
                  const url = URL.createObjectURL(blob);
                  const a = document.createElement('a');
                  a.href = url;
                  a.download = 'adaptivevec_benchmarks.csv';
                  document.body.appendChild(a);
                  a.click();
                  document.body.removeChild(a);
                  URL.revokeObjectURL(url);
                }}
              >
                <FileText size={13} />
                <span>Export CSV</span>
              </button>
            </div>

            <div className={styles.snippetBlock}>
              <div className={styles.snippetTitle}>Verified LaTeX Table Output (Checkpoint 7936c61)</div>
              <pre className={styles.codeSnippet}>
{`\\begin{table}[t]
\\centering
\\small
\\begin{tabular}{lrrrr}
\\toprule
Configuration (SIFT-100K, B0=1.6M) & Recall@10 & QPS & P95 (ms) & RAM (MB) \\\\
\\midrule
Strict RNG Uniform (M=16)       & 0.9929 & 2,492.5 & 0.780 & 27.89 (Graph) \\\\
Normalized Exponential (0.5/0.5)& 0.9926 & 3,091.0 & 0.486 & 27.50 (Graph) \\\\
Normalized Quantile (Quintiles) & 0.9924 & 2,796.4 & 0.763 & 27.19 (Graph) \\\\
Shuffled Degree Control         & 0.9939 & 2,379.8 & 0.801 & --- \\\\
Reversed Geometry Control       & 0.9948 & 2,933.4 & 0.570 & --- \\\\
Pure SQ8 ADC (Isolated Purged)  & 0.9770 & 12,437.2 & ---  & 41.85 (Owned) \\\\
\\bottomrule
\\end{tabular}
\\caption{Audited SIFT-100K results on ${hardware.model} (${hardware.cores}C/${hardware.threads}T, AVX2/FMA, 16GB RAM).}
\\label{tab:adaptivevec_audited}
\\end{table}`}
              </pre>
            </div>
          </div>
        );

      case 'inspector':
        return (
          <div className={styles.drawerSection}>
            <div className={styles.nodeHeader}>
              <span className={styles.nodeTitle}>Node Telemetry #48,219</span>
              <span className="badge-pill emerald">
                <CheckCircle2 size={11} />
                <span>Active Anchor</span>
              </span>
            </div>
            <div className={styles.propertyList}>
              <div className={styles.propRow}>
                <span className={styles.propKey}>Local Intrinsic Dim (MLE):</span>
                <span className="tabular-nums font-semibold text-accent-glow">26.4</span>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propKey}>k-NN Density (k=20):</span>
                <span className="tabular-nums font-medium">0.041</span>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propKey}>Allocated Degree Capacity:</span>
                <span className="tabular-nums text-emerald font-semibold">M = 22 / 24</span>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propKey}>efConstruction Budget:</span>
                <span className="tabular-nums font-medium">192</span>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propKey}>Hierarchy Layer:</span>
                <span className="tabular-nums">Layer 0 (Ground Plane)</span>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propKey}>Hubness Multiplier:</span>
                <span className="tabular-nums">1.04x</span>
              </div>
            </div>
            <div className={styles.subNote}>
              High-LID frontier cluster: dynamic budget allocation prevents premature disconnectivity across sparse manifold ridges.
            </div>
          </div>
        );

      case 'index-builder':
        return (
          <div className={styles.drawerSection}>
            <div className={styles.sectionNotice}>
              Index Policy Reference Inspector. Interactive exploration of adaptive neighborhood bounds and traversal budget parameters.
            </div>

            <div className={styles.paramGroup}>
              <div className={styles.paramRow}>
                <div className={styles.paramHeader}>
                  <span className={styles.paramLabel}>Base Degree Target (M):</span>
                  <span className={styles.paramVal}>{degreeM}</span>
                </div>
                <input
                  type="range"
                  min="8"
                  max="28"
                  value={degreeM}
                  onChange={(e) => setDegreeM(Number(e.target.value))}
                  className={styles.rangeInput}
                />
                <div className={styles.instrumentScale}>
                  <span>M=8 (Fast)</span>
                  <span>M=16 (Ref)</span>
                  <span>M=28 (Dense)</span>
                </div>
              </div>

              <div className={styles.paramRow}>
                <div className={styles.paramHeader}>
                  <span className={styles.paramLabel}>efConstruction Budget:</span>
                  <span className={styles.paramVal}>{efConstruction}</span>
                </div>
                <input
                  type="range"
                  min="35"
                  max="200"
                  value={efConstruction}
                  onChange={(e) => setEfConstruction(Number(e.target.value))}
                  className={styles.rangeInput}
                />
                <div className={styles.instrumentScale}>
                  <span>efC=35</span>
                  <span>efC=100</span>
                  <span>efC=200</span>
                </div>
              </div>

              <div className={styles.paramRow}>
                <div className={styles.paramHeader}>
                  <span className={styles.paramLabel}>LID Sensitivity Weight (α):</span>
                  <span className={styles.paramVal}>{alphaLID.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min="0.10"
                  max="0.90"
                  step="0.05"
                  value={alphaLID}
                  onChange={(e) => setAlphaLID(Number(e.target.value))}
                  className={styles.rangeInput}
                />
                <div className={styles.instrumentScale}>
                  <span>α=0.10</span>
                  <span>α=0.45</span>
                  <span>α=0.90</span>
                </div>
              </div>

              <div className={styles.paramRow}>
                <div className={styles.paramHeader}>
                  <span className={styles.paramLabel}>Density Scaling Factor (β):</span>
                  <span className={styles.paramVal}>{betaDensity.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min="0.10"
                  max="0.90"
                  step="0.05"
                  value={betaDensity}
                  onChange={(e) => setBetaDensity(Number(e.target.value))}
                  className={styles.rangeInput}
                />
                <div className={styles.instrumentScale}>
                  <span>β=0.10</span>
                  <span>β=0.35</span>
                  <span>β=0.90</span>
                </div>
              </div>
            </div>

            <div className={styles.subNote}>
              Parameters shown for reference; live recompilation is not yet available in this interface. Benchmarks reflect offline verified runs on SIFT-100K.
            </div>
          </div>
        );

      case 'settings':
        return (
          <div className={styles.drawerSection}>
            <div className={styles.propertyList}>
              <div className={styles.propRow}>
                <span className={styles.propKey}>Instrument Appearance:</span>
                <button
                  className="badge-pill accent"
                  onClick={toggleTheme}
                  title="Switch between Dark Chassis and Archival Paper"
                >
                  {theme === 'dark' ? 'Dark Chassis (Primary)' : 'Archival Paper (Light)'}
                </button>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propKey}>Telemetry Endpoint:</span>
                <span className="tabular-nums font-mono text-xs">http://127.0.0.1:8000</span>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propKey}>Hardware Platform:</span>
                <span className="tabular-nums font-mono text-xs">{hardware.model}</span>
              </div>
              <div className={styles.propRow}>
                <span className={styles.propKey}>Vector Instructions:</span>
                <span className="badge-pill">AVX2 / FMA Active</span>
              </div>
            </div>
            <div className={styles.subNotice}>
              Theme preference is persisted to local browser storage.
            </div>
          </div>
        );

      default:
        return null;
    }
  };

  const getDrawerTitle = () => {
    switch (activeDrawer) {
      case 'data-export': return 'Raw Data & LaTeX Exporters';
      case 'inspector': return 'Element Inspector';
      case 'index-builder': return 'Index Construction Policy';
      case 'settings': return 'Instrument Settings';
      default: return 'Inspector';
    }
  };

  return (
    <AnimatePresence>
      {isOpen && (
        <>
          {/* Backdrop overlay */}
          <motion.div
            key="drawer-backdrop"
            className={styles.backdrop}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
            onClick={closeDrawer}
            aria-hidden={!isOpen}
          />

          {/* Slide Drawer with calibrated spring physics */}
          <motion.aside
            key="drawer-panel"
            className={styles.drawer}
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            transition={{ type: 'spring', stiffness: 320, damping: 32, mass: 0.8 }}
            aria-label="Workbench Drawer"
            aria-hidden={!isOpen}
          >
            <div className={styles.drawerHeader}>
              <div className={styles.headerLeft}>
                <div className={styles.instrumentDot} />
                <h3 className={styles.drawerTitle}>{getDrawerTitle()}</h3>
              </div>
              <button
                className={styles.closeBtn}
                onClick={closeDrawer}
                title="Close Drawer (Esc)"
                aria-label="Close"
              >
                <X size={14} />
                <kbd className={styles.kbd}>Esc</kbd>
              </button>
            </div>

            <div className={styles.drawerBody}>
              {renderContent()}
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
};
