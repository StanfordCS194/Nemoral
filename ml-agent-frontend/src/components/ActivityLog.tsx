import { useEffect, useRef } from 'react';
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
  const logRef = useRef<HTMLDivElement | null>(null);
  const latestLog = logs[logs.length - 1];
  const latestLogKey = latestLog
    ? [logs.length, latestLog.timestamp, latestLog.message].join('|')
    : String(logs.length);

  useEffect(() => {
    if (!logRef.current) return;
    logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [latestLogKey]);

  return (
    <section style={{ marginBottom: '1.5rem' }}>
      <div style={{ display: 'flex', alignItems: 'center', marginBottom: '0.5rem' }}>
        <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Activity Log</p>
        <Tooltip
          label="System Activity Log"
          body="A real-time feed of events from each pipeline component, shown oldest first with the newest entry at the bottom."
          placement="bottom"
        />
      </div>
      <div
        ref={logRef}
        style={{
          background: 'var(--bg-surface)',
          border: '0.5px solid var(--border)',
          borderRadius: 'var(--radius)',
          padding: '0.625rem 0.75rem',
          maxHeight: '300px',
          overflowY: 'auto',
          fontFamily: 'ui-monospace, Consolas, monospace',
          fontSize: '11px',
          lineHeight: 1.6,
          display: 'flex',
          flexDirection: 'column',
          gap: '1px',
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
          <div key={logKey(entry, i)} style={{ display: 'flex', gap: '0.625rem', minWidth: 0 }}>
            <span style={{ color: 'var(--text-muted)', flexShrink: 0 }}>[{entry.time}]</span>
            <span style={{ color: 'var(--accent)', flexShrink: 0 }}>{entry.component}:</span>
            <span style={{ color: typeColor[entry.type], minWidth: 0, overflowWrap: 'anywhere' }}>{entry.message}</span>
          </div>
        ))}
      </div>
    </section>
  );
}
