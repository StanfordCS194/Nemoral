import type { Iteration, MetricRun, RunStatus, TrainingProgress } from '../types';
import { formatPrimaryMetric, iterationMetricValue } from '../utils/metricDisplay';
import Tooltip from './Tooltip';

interface Props {
  iterations: Iteration[];
  status?: RunStatus;
  trainingProgress?: TrainingProgress | null;
  metricRuns?: MetricRun[];
  selectedRunId?: string | null;
  onSelectRun?: (runId: string) => void;
}

function StatusBadge({ status }: { status: Iteration['status'] | 'BASELINE' }) {
  if (status === 'BASELINE') {
    return (
      <span
        style={{
          fontSize: '10px',
          fontWeight: 600,
          letterSpacing: '0.06em',
          padding: '2px 7px',
          borderRadius: '4px',
          background: 'var(--accent-dim)',
          color: 'var(--accent)',
          border: '0.5px solid var(--accent)',
          flexShrink: 0,
        }}
      >
        BASELINE
      </span>
    );
  }
  const isPending = status === 'PENDING';
  const kept = status === 'KEPT';

  const color = kept ? 'var(--success)' : isPending ? 'var(--accent)' : 'var(--warning)';
  const bg    = kept ? 'var(--success-dim)' : isPending ? 'var(--accent-dim)' : 'var(--warning-dim)';
  const tip = isPending
    ? { label: 'Evaluating', body: 'This experiment is currently running. The agent is waiting for the training job to finish before deciding to keep or revert.' }
    : kept
    ? { label: 'Configuration Kept', body: 'This experiment produced a measurable improvement and was permanently applied to the model.' }
    : { label: 'Configuration Reverted', body: 'This experiment did not improve the model and was rolled back. The previous best configuration is still active.' };

  return (
    <span
      style={{
        fontSize: '10px',
        fontWeight: 600,
        letterSpacing: '0.06em',
        padding: '2px 7px',
        borderRadius: '4px',
        background: bg,
        color,
        border: `0.5px solid ${color}`,
        opacity: isPending ? 0.85 : 1,
        flexShrink: 0,
      }}
      aria-label={`Status: ${status}. ${tip.body}`}
      title={`${tip.label}: ${tip.body}`}
    >
      {isPending ? 'RUNNING' : status}
    </span>
  );
}

function iterationNumber(iteration: Iteration): number {
  const value = Number(iteration.id.replace(/\D+/g, ''));
  return Number.isFinite(value) ? value : 0;
}

function metricRunForIteration(metricRuns: MetricRun[], index: number): MetricRun | null {
  return metricRuns.find(run => run.runIndex === index) ?? null;
}

function EmptyIterations({ status, trainingProgress }: { status?: RunStatus; trainingProgress?: TrainingProgress | null }) {
  const stepText = trainingProgress?.currentStep
    ? trainingProgress.maxSteps
      ? `${trainingProgress.currentStep} / ${trainingProgress.maxSteps}`
      : String(trainingProgress.currentStep)
    : '—';
  const message = status === 'complete'
    ? 'Baseline Tinker SFT completed; no candidate iterations configured.'
    : status === 'running'
      ? 'Baseline Tinker SFT is running; no AutoResearch candidate iterations reported yet.'
      : 'No AutoResearch candidate iterations reported yet.';

  return (
    <div style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center', gap: '0.75rem' }}>
      <span style={{ fontSize: '13px', color: 'var(--text-muted)', lineHeight: 1.5 }}>{message}</span>
      <div style={{ display: 'grid', gap: '0.35rem', fontSize: '12px', color: 'var(--text-secondary)' }}>
        <span>AutoResearch candidate iterations: <code style={{ color: 'var(--text-primary)' }}>0</code></span>
        <span>Tinker training steps: <code style={{ color: 'var(--text-primary)' }}>{stepText}</code></span>
      </div>
    </div>
  );
}

export default function IterationsList({
  iterations,
  status,
  trainingProgress,
  metricRuns = [],
  selectedRunId,
  onSelectRun,
}: Props) {
  const baselineRun = metricRunForIteration(metricRuns, 0);
  const displayedIterations = [...iterations].sort((left, right) => {
    const leftNumber = iterationNumber(left);
    const rightNumber = iterationNumber(right);
    if (Number.isFinite(leftNumber) && Number.isFinite(rightNumber)) {
      return leftNumber - rightNumber;
    }
    return 0;
  });

  return (
    <div
      style={{
        background: 'var(--bg-surface)',
        border: '0.5px solid var(--border)',
        borderRadius: 'var(--radius)',
        padding: '1rem',
        minHeight: '420px',
        display: 'flex',
        flexDirection: 'column',
        minWidth: 0,
      }}
      aria-label="AutoResearch iterations"
    >
      <div style={{ display: 'flex', alignItems: 'center', marginBottom: '0.75rem', flexShrink: 0 }}>
        <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>AutoResearch Iterations</p>
        <Tooltip
          label="AutoResearch Experiments"
          body="Each row is one hyperparameter configuration the agent tested automatically. KEPT means it improved the model; REVERTED means it was discarded."
        />
      </div>

      {iterations.length === 0 && !baselineRun ? (
        <EmptyIterations status={status} trainingProgress={trainingProgress} />
      ) : (
        <div
          style={{
            flex: 1,
            overflowY: 'auto',
            display: 'flex',
            flexDirection: 'column',
            gap: '6px',
          }}
          role="list"
        >
          {baselineRun ? (
            <button
              type="button"
              onClick={() => onSelectRun?.(baselineRun.id)}
              role="listitem"
              aria-current={selectedRunId === baselineRun.id ? 'true' : undefined}
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '4px',
                padding: '0.5rem 0.625rem',
                background: selectedRunId === baselineRun.id ? 'var(--accent-dim)' : 'var(--bg-elevated)',
                borderRadius: '6px',
                border: `0.5px solid ${selectedRunId === baselineRun.id ? 'var(--accent)' : 'var(--border-subtle)'}`,
                minWidth: 0,
                textAlign: 'left',
                cursor: onSelectRun ? 'pointer' : 'default',
                fontFamily: 'inherit',
              }}
            >
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'auto minmax(0, 1fr) auto auto auto',
                  alignItems: 'center',
                  gap: '0.625rem',
                  minWidth: 0,
                }}
              >
                <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--accent)', minWidth: '1.5rem' }}>
                  #0
                </span>
                <span style={{ fontSize: '12px', color: 'var(--text-secondary)', overflowWrap: 'anywhere', minWidth: 0, lineHeight: 1.45 }}>
                  Unmodified baseline training run
                </span>
                <span style={{ fontSize: '11px', color: 'var(--text-muted)', fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap' }}>
                  Best validation {formatPrimaryMetric(baselineRun.bestValidationScore ?? baselineRun.finalPrimaryMetric, baselineRun.primaryMetricLabel)}
                </span>
                <StatusBadge status="BASELINE" />
              </div>
            </button>
          ) : null}
          {displayedIterations.map((iter, idx) => (
            <button
              key={`${iter.id}:${idx}`}
              type="button"
              onClick={() => {
                const run = metricRunForIteration(metricRuns, iterationNumber(iter));
                if (run) onSelectRun?.(run.id);
              }}
              role="listitem"
              aria-current={selectedRunId === metricRunForIteration(metricRuns, iterationNumber(iter))?.id ? 'true' : undefined}
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '4px',
                padding: '0.5rem 0.625rem',
                background: selectedRunId === metricRunForIteration(metricRuns, iterationNumber(iter))?.id ? 'var(--accent-dim)' : 'var(--bg-elevated)',
                borderRadius: '6px',
                border: `0.5px solid ${selectedRunId === metricRunForIteration(metricRuns, iterationNumber(iter))?.id ? 'var(--accent)' : 'var(--border-subtle)'}`,
                minWidth: 0,
                textAlign: 'left',
                cursor: metricRunForIteration(metricRuns, iterationNumber(iter)) && onSelectRun ? 'pointer' : 'default',
                fontFamily: 'inherit',
              }}
            >
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'auto minmax(0, 1fr) auto auto auto',
                  alignItems: 'center',
                  gap: '0.625rem',
                  minWidth: 0,
                }}
              >
                <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--accent)', minWidth: '1.5rem' }}>
                  #{iterationNumber(iter) || idx + 1}
                </span>
                <span style={{ fontSize: '12px', color: 'var(--text-secondary)', overflowWrap: 'anywhere', minWidth: 0, lineHeight: 1.45 }}>
                  {iter.experiment}
                </span>
                <span style={{ fontSize: '11px', color: 'var(--text-muted)', fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap' }}>
                  Validation {formatPrimaryMetric(iterationMetricValue(iter), iter.primaryMetricLabel)}
                </span>
                <StatusBadge status={iter.status} />
              </div>
              {iter.diff && (
                <pre
                  aria-label="Config diff"
                  style={{
                    margin: 0,
                    marginLeft: '1.75rem',
                    fontSize: '10px',
                    lineHeight: 1.5,
                    fontFamily: 'monospace',
                    color: 'var(--text-muted)',
                    whiteSpace: 'pre-wrap',
                    overflowWrap: 'anywhere',
                    overflow: 'hidden',
                  }}
                >
                  {iter.diff.split('\n').map((line, li) => (
                    <span
                      key={li}
                      style={{
                        display: 'block',
                        color: line.startsWith('+') ? 'var(--success)' : line.startsWith('-') ? 'var(--danger)' : 'var(--text-muted)',
                      }}
                    >
                      {line}
                    </span>
                  ))}
                </pre>
              )}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
