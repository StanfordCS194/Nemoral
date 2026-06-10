import type { LogEntry } from '../types';
import Tooltip from './Tooltip';

interface Props {
  logs: LogEntry[];
}

const typeColor: Record<LogEntry['type'], string> = {
  success: 'var(--success)',
  warning: 'var(--warning)',
  error: 'var(--danger)',
  default: 'var(--text-muted)',
};

function logKey(entry: LogEntry, index: number): string {
  return [entry.time, entry.component, entry.type, entry.message, index].join('|');
}

export default function ActivityLog({ logs }: Props) {
  return (
    <section style={{ marginBottom: '1.5rem' }}>
      <div style={{ display: 'flex', alignItems: 'center', marginBottom: '0.5rem' }}>
        <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Activity Log</p>
        <Tooltip
          label="System Activity Log"
          body="A real-time feed of useful run milestones. It highlights what data was found, what dataset was finalized, and when the trained checkpoint is ready."
          placement="bottom"
        />
      </div>
      <div
        style={{
          background: 'var(--bg-surface)',
          border: '0.5px solid var(--border)',
          borderRadius: 'var(--radius)',
          padding: '0.75rem',
          maxHeight: '360px',
          overflowY: 'auto',
          fontFamily: 'inherit',
          fontSize: '12px',
          lineHeight: 1.5,
          display: 'flex',
          flexDirection: 'column',
          gap: '0.35rem',
        }}
        role="log"
        aria-label="Activity log"
        aria-live="polite"
        aria-relevant="additions"
      >
        {logs.length === 0 && (
          <span style={{ color: 'var(--text-muted)' }}>Waiting for pipeline to start…</span>
        )}
        {logs.map((entry, i) => (
          <div
            key={logKey(entry, i)}
            style={{
              display: 'grid',
              gridTemplateColumns: '72px 112px 1fr',
              gap: '0.75rem',
              alignItems: 'start',
              padding: '0.2rem 0',
            }}
          >
            <span style={{ color: 'var(--text-muted)', flexShrink: 0, fontVariantNumeric: 'tabular-nums' }}>
              {entry.time}
            </span>
            <span
              style={{
                color: 'var(--accent)',
                flexShrink: 0,
                fontSize: '11px',
                letterSpacing: '0.04em',
                textTransform: 'uppercase',
              }}
            >
              {entry.component}
            </span>
            <span style={{ color: entry.type === 'warning' || entry.type === 'error' ? typeColor[entry.type] : 'var(--text-primary)' }}>
              {entry.message}
            </span>
          </div>
        ))}
      </div>
    </section>
  );
}
