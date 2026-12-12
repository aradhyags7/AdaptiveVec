import { useBenchmark } from '../../context/useBenchmark';
import styles from './StatusStrip.module.css';

export function StatusStrip() {
  const { serverStatus, hardware } = useBenchmark();
  const status = serverStatus === 'online' ? 'Live API' : serverStatus === 'checking' ? 'Checking API' : 'Static data';

  return (
    <footer className={styles.statusStrip} aria-label="Workbench Status Strip">
      <span className={styles.item} role="status">
        <span className={styles.dot} data-online={serverStatus === 'online'} />
        {status}
      </span>
      <span className="tabular-nums">Checkpoint 7936c61</span>
      <span className={styles.hardware}>{hardware.model} · {hardware.ramGb} GB RAM</span>
    </footer>
  );
}
