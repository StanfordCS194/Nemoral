import { useMemo, useState } from 'react';
import type { TrainingState } from '../types';
import PipelineProgress from './PipelineProgress';
import AutoResearchExplorer from './AutoResearchExplorer';
import ActivityLog from './ActivityLog';
import FinalResults from './FinalResults';
import FinalizedDataPanel from './FinalizedDataPanel';
import RunArtifactsPanel from './RunArtifactsPanel';
import { formatPrimaryMetric, primaryMetricLabel } from '../utils/metricDisplay';

interface Props {
  state: TrainingState;
  onReset: () => void;
  onCancel: () => void;
  onApprove: () => void;
  onRefresh: () => void | Promise<void>;
}

const headerStyle: React.CSSProperties = {
  position: 'sticky',
  top: 0,
  zIndex: 10,
  background: 'var(--bg-base)',
  borderBottom: '0.5px solid var(--border)',
  padding: '0.75rem 1.5rem',
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
};

function StatusDot({ status }: { status: TrainingState['status'] }) {
  const color =
    status === 'complete'
      ? 'var(--success)'
      : status === 'failed'
        ? 'var(--danger)'
        : status === 'awaiting_approval'
          ? 'var(--warning)'
          : status === 'running' || status === 'cancelling'
            ? 'var(--accent)'
            : 'var(--text-muted)';
  const label =
    status === 'complete'
      ? 'COMPLETE'
      : status === 'failed'
        ? 'FAILED'
        : status === 'cancelled'
          ? 'CANCELLED'
          : status === 'cancelling'
            ? 'CANCELLING'
            : status === 'awaiting_approval'
              ? 'AWAITING APPROVAL'
              : status === 'running'
                ? 'RUNNING'
                : 'IDLE';

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
      <span
        style={{
          width: 7,
          height: 7,
          borderRadius: '50%',
          background: color,
          display: 'inline-block',
          animation: status === 'running' || status === 'cancelling' ? 'pulse 1.5s ease-in-out infinite' : 'none',
        }}
      />
      <span style={{ fontSize: '11px', fontWeight: 600, letterSpacing: '0.1em', color }}>
        {label}
      </span>
    </div>
  );
}

function titleCaseToken(value: string) {
  return value
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, char => char.toUpperCase());
}

function spendModeLabel(value?: string | null) {
  switch (value) {
    case 'no_spend':
      return 'NO_SPEND';
    case 'dry_run':
      return 'Dry-run';
    case 'budget_skipped':
      return 'Budget skipped';
    case 'live':
      return 'Live services';
    case 'local':
      return 'Local';
    default:
      return value ? titleCaseToken(value) : null;
  }
}

function backendLabel(value?: string | null) {
  const normalized = value?.replace('-', '_').toLowerCase();
  if (normalized === 'dry_run') return 'Tinker dry-run';
  if (normalized === 'tinker' || normalized === 'tinker_sft') return 'Live Tinker';
  return value ? titleCaseToken(value) : null;
}

function confirmStartNewRun(onReset: () => void) {
  const confirmed = window.confirm(
    'This will clear the current dashboard view. You will not be able to return to this run from the UI unless you saved the run id/artifacts. Continue?'
  );
  if (confirmed) onReset();
}

function exportRunSnapshot(state: TrainingState) {
  const snapshot = {
    prompt: state.prompt,
    budget: state.budget,
    taskType: state.taskType,
    dataPath: state.dataPath ?? null,
    costSpent: state.costSpent,
    iterations: state.iterations,
    metrics: state.metrics,
    logs: state.logs,
    artifacts: state.artifacts ?? null,
    metricRuns: state.metricRuns ?? [],
    result: state.result ?? null,
    provenance: state.provenance ?? null,
  };
  const blob = new Blob([JSON.stringify(snapshot, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'run-snapshot.json';
  a.click();
  URL.revokeObjectURL(url);
}

function isTerminalRunStatus(status?: string | null) {
  const normalized = (status ?? '').toUpperCase();
  return normalized === 'CANCELLED' || normalized === 'FAILED';
}

function isPendingRunStatus(status?: string | null) {
  const normalized = (status ?? '').toUpperCase();
  return normalized === 'RUNNING' || normalized === 'PENDING';
}

function preferredTerminalMetricRunId(metricRuns: TrainingState['metricRuns']) {
  const ordered = [...(metricRuns ?? [])].reverse();
  const latestKept = ordered.find(run => (run.status ?? '').toUpperCase() === 'KEPT');
  if (latestKept) return latestKept.id;
  const baseline = ordered.find(run => run.kind === 'baseline');
  if (baseline) return baseline.id;
  return ordered.find(run => !isTerminalRunStatus(run.status) && !isPendingRunStatus(run.status))?.id ?? ordered[0]?.id ?? null;
}

function ProvenanceBadges({ state }: { state: TrainingState }) {
  const provenance = state.provenance;
  if (!provenance) return null;

  const badges = Array.from(new Set([
    spendModeLabel(provenance.spendMode),
    backendLabel(provenance.trainingBackend),
    provenance.dataMode ? `Mode ${provenance.dataMode}` : null,
    provenance.modeCFallback ? `${titleCaseToken(provenance.modeCFallback)} fallback` : null,
    provenance.budgetPreflightSkipped ? 'Budget skipped' : null,
    provenance.liveServices.length > 0 ? `Live: ${provenance.liveServices.join(', ')}` : null,
  ].filter((label): label is string => Boolean(label))));

  if (badges.length === 0) return null;

  return (
    <div
      aria-label="Run provenance"
      style={{
        display: 'flex',
        flexWrap: 'wrap',
        gap: '0.4rem',
        marginTop: '-0.75rem',
        marginBottom: '1.25rem',
      }}
    >
      {badges.map(label => (
        <span
          key={label}
          style={{
            fontSize: '11px',
            color: 'var(--text-secondary)',
            background: 'var(--bg-elevated)',
            border: '0.5px solid var(--border)',
            borderRadius: '4px',
            padding: '2px 8px',
            lineHeight: 1.6,
          }}
        >
          {label}
        </span>
      ))}
    </div>
  );
}

function formatUpdateTime(value?: string | null) {
  if (!value) return '—';
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function formatPreviewCell(value: unknown): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
    return String(value);
  }
  if (typeof value === 'object') {
    const record = value as Record<string, unknown>;
    const mode = typeof record.mode === 'string' ? record.mode : null;
    const sourcePath = typeof record.source_path === 'string'
      ? record.source_path.split('/').filter(Boolean).pop()
      : null;
    const source = typeof record.source === 'string' ? record.source : null;
    const summary = [
      mode ? `mode=${mode}` : null,
      sourcePath ? `source=${sourcePath}` : source ? `source=${source}` : null,
    ].filter(Boolean);
    if (summary.length) return summary.join('; ');
  }
  try {
    const json = JSON.stringify(value);
    return json.length > 180 ? `${json.slice(0, 177)}...` : json;
  } catch {
    return String(value);
  }
}

function formatPreviewCellTitle(value: unknown): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
    return String(value);
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function TinkerTrainingProgress({ state }: { state: TrainingState }) {
  const progress = state.trainingProgress;
  if (!progress || progress.currentStep <= 0) return null;

  const maxSteps = progress.maxSteps ?? null;
  const pct = typeof progress.percentComplete === 'number'
    ? progress.percentComplete
    : maxSteps
      ? Math.min(100, (progress.currentStep / maxSteps) * 100)
      : null;
  const scoreLabel = primaryMetricLabel(progress.latestPrimaryMetricLabel);
  const scoreText = formatPrimaryMetric(progress.latestPrimaryMetric, scoreLabel);
  const stepText = maxSteps ? `${progress.currentStep} / ${maxSteps}` : String(progress.currentStep);

  return (
    <section
      style={{
        background: 'var(--bg-surface)',
        border: '0.5px solid var(--border)',
        borderRadius: 'var(--radius)',
        padding: '0.875rem 1rem',
        marginBottom: '1.5rem',
      }}
      aria-label="Tinker training progress"
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '1rem', marginBottom: '0.625rem' }}>
        <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Tinker training steps</span>
        <span style={{ fontSize: '12px', color: 'var(--text-secondary)', fontVariantNumeric: 'tabular-nums' }}>
          {stepText}
          {pct !== null ? ` (${pct.toFixed(0)}%)` : ''}
        </span>
      </div>
      {pct !== null ? (
        <div
          style={{
            height: 6,
            background: 'var(--bg-elevated)',
            borderRadius: 3,
            overflow: 'hidden',
            marginBottom: '0.625rem',
          }}
          role="progressbar"
          aria-valuenow={pct}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label="Tinker training step progress"
        >
          <div
            style={{
              width: `${pct}%`,
              height: '100%',
              background: 'var(--success)',
              borderRadius: 3,
              transition: 'width 0.5s ease',
            }}
          />
        </div>
      ) : null}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))',
          gap: '0.75rem',
          fontSize: '12px',
          color: 'var(--text-secondary)',
        }}
      >
        <span>Latest train CE/token: <code style={{ color: 'var(--text-primary)' }}>{progress.latestLoss?.toFixed(4) ?? '—'}</code></span>
        <span>{scoreLabel === 'Primary Score' ? 'Validation score' : scoreLabel}: <code style={{ color: 'var(--text-primary)' }}>{scoreText}</code></span>
        <span>Last update: <code style={{ color: 'var(--text-primary)' }}>{formatUpdateTime(progress.lastUpdateTime)}</code></span>
      </div>
    </section>
  );
}

function DataApprovalPanel({ state, onApprove, onCancel }: { state: TrainingState; onApprove: () => void; onCancel: () => void }) {
  const preview = state.dataPreview;
  const cols = preview?.sample_records?.[0] ? Object.keys(preview.sample_records[0]) : [];

  return (
    <section style={{
      background: 'var(--bg-surface)',
      border: '0.5px solid var(--accent)',
      borderRadius: 'var(--radius)',
      padding: '1.25rem',
      marginBottom: '1.5rem',
    }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem', marginBottom: '1rem' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '4px' }}>
            <h2 style={{ fontSize: '14px', fontWeight: 600, color: 'var(--text-primary)' }}>Data Preview</h2>
            <span style={{ fontSize: '10px', fontWeight: 600, letterSpacing: '0.08em', padding: '2px 7px', borderRadius: '4px', background: 'var(--accent-dim)', color: 'var(--accent)', border: '0.5px solid var(--accent)' }}>
              AWAITING APPROVAL
            </span>
          </div>
          <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
            Review the generated dataset before training starts.
          </p>
        </div>
        <span style={{ fontSize: '12px', color: 'var(--text-muted)', alignSelf: 'center' }}>
          Mode <strong style={{ color: 'var(--text-primary)' }}>{preview?.mode ?? '?'}</strong>
          {' · '}<strong style={{ color: 'var(--text-primary)' }}>{preview?.record_count ?? 0}</strong> records
        </span>
      </div>

      {preview?.source_summary && (
        <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginBottom: '1rem', background: 'var(--bg-elevated)', borderRadius: '6px', padding: '0.5rem 0.75rem', border: '0.5px solid var(--border-subtle)' }}>
          {preview.source_summary}
        </p>
      )}

      {preview?.sample_records && preview.sample_records.length > 0 && (
        <div style={{ marginBottom: '1rem' }}>
          <p style={{ fontSize: '11px', color: 'var(--text-muted)', marginBottom: '0.5rem', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
            Sample rows ({preview.sample_records.length})
          </p>
          <div style={{ overflowX: 'auto', borderRadius: '6px', border: '0.5px solid var(--border)' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px' }}>
              <thead>
                <tr>
                  {cols.map((col: string) => (
                    <th key={col} style={{ textAlign: 'left', padding: '6px 10px', color: 'var(--text-muted)', fontWeight: 500, borderBottom: '0.5px solid var(--border)', background: 'var(--bg-elevated)', fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {preview.sample_records.map((row: Record<string, unknown>, i: number) => (
                  <tr key={i} style={{ borderBottom: '0.5px solid var(--border-subtle)' }}>
                    {cols.map((col: string) => {
                      const displayValue = formatPreviewCell(row[col]);
                      const titleValue = formatPreviewCellTitle(row[col]);
                      return (
                      <td key={col} title={titleValue} style={{ padding: '6px 10px', color: 'var(--text-secondary)', maxWidth: '300px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {displayValue}
                      </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div style={{ display: 'flex', gap: '0.5rem', paddingTop: '0.875rem', borderTop: '0.5px solid var(--border)' }}>
        <button onClick={onApprove} style={{ padding: '0.5rem 1.25rem', background: 'var(--accent-dim)', border: '0.5px solid var(--accent)', borderRadius: '6px', color: 'var(--accent)', fontSize: '13px', fontWeight: 500, cursor: 'pointer', fontFamily: 'inherit' }}>
          Looks good — start training
        </button>
        <button onClick={onCancel} style={{ padding: '0.5rem 1rem', background: 'transparent', border: '0.5px solid var(--danger)', borderRadius: '6px', color: 'var(--danger)', fontSize: '13px', cursor: 'pointer', fontFamily: 'inherit' }}>
          Reject &amp; cancel
        </button>
      </div>
    </section>
  );
}

export default function Dashboard({ state, onReset, onCancel, onApprove, onRefresh }: Props) {
  const metricRuns = useMemo(
    () => (state.metricRuns ?? []).filter(run => run.metrics.length > 0),
    [state.metricRuns],
  );
  const [selectedMetricRunId, setSelectedMetricRunId] = useState<string | null>(null);
  const effectiveSelectedMetricRunId = useMemo(() => {
    if (!metricRuns.length) return null;
    if (selectedMetricRunId && metricRuns.some(run => run.id === selectedMetricRunId)) {
      return selectedMetricRunId;
    }
    if (state.status === 'complete' || state.status === 'cancelled' || state.status === 'failed') {
      return preferredTerminalMetricRunId(metricRuns);
    }
    const latestRunning = [...metricRuns].reverse().find(run => run.status === 'RUNNING');
    return (latestRunning ?? metricRuns[metricRuns.length - 1]).id;
  }, [metricRuns, selectedMetricRunId, state.status]);

  const canCancel = state.status === 'running' || state.status === 'awaiting_approval' || state.status === 'cancelling';
  const hasCancelledArtifacts = state.status === 'cancelled' && Boolean(state.artifacts);
  const hasTerminalArtifacts = (state.status === 'cancelled' || state.status === 'failed') && Boolean(state.artifacts);
  const hasRunningDataPreview =
    state.status !== 'complete'
    && state.status !== 'failed'
    && state.status !== 'cancelled'
    && Boolean(state.artifacts?.files.some(file => file.exists && (
      file.name === 'curation_train' || file.name === 'curation_val' || file.name === 'curation_test'
    )));

  return (
    <div style={{ minHeight: '100vh' }}>
      <style>{`
        @keyframes pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.4; }
        }
      `}</style>

      {/* Header */}
      <header style={headerStyle}>
        <div>
          <span style={{ fontSize: '14px', fontWeight: 500, color: 'var(--text-primary)' }}>
            ML Training Agent
          </span>
          <span style={{ fontSize: '11px', color: 'var(--text-muted)', marginLeft: '0.75rem' }}>
            CS194 · Team 26
          </span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
          <StatusDot status={state.status} />
          {canCancel ? (
            <button
              onClick={onCancel}
              disabled={state.status === 'cancelling'}
              style={{
                padding: '4px 10px',
                background: 'transparent',
                border: '0.5px solid var(--warning)',
                borderRadius: '6px',
                color: 'var(--warning)',
                fontSize: '12px',
                cursor: state.status === 'cancelling' ? 'not-allowed' : 'pointer',
                opacity: state.status === 'cancelling' ? 0.7 : 1,
                fontFamily: 'inherit',
              }}
              aria-label="Cancel training"
            >
              {state.status === 'cancelling' ? 'Cancelling...' : 'Cancel'}
            </button>
          ) : (
            <button
              onClick={() => confirmStartNewRun(onReset)}
              style={{
                padding: '4px 10px',
                background: 'transparent',
                border: '0.5px solid var(--border)',
                borderRadius: '6px',
                color: 'var(--text-secondary)',
                fontSize: '12px',
                cursor: 'pointer',
                fontFamily: 'inherit',
              }}
              aria-label="Start a new training run"
            >
              Start New Run
            </button>
          )}
        </div>
      </header>

      {/* Main content */}
      <main style={{ maxWidth: '1200px', margin: '0 auto', padding: '1.5rem', overflowX: 'hidden' }}>
        {/* Prompt summary */}
        <div style={{
          background: 'var(--bg-surface)',
          border: '0.5px solid var(--border)',
          borderRadius: 'var(--radius)',
          padding: '0.75rem 1rem',
          marginBottom: '1.5rem',
          display: 'flex',
          gap: '1rem',
          flexWrap: 'wrap',
          alignItems: 'center',
        }}>
          <span style={{ fontSize: '12px', color: 'var(--text-muted)', flexShrink: 0 }}>Objective</span>
          <span style={{ fontSize: '13px', color: 'var(--text-secondary)', flex: 1, minWidth: 0, wordBreak: 'break-word' }}>{state.prompt}</span>
          {state.dataPath && (
            <span style={{
              fontSize: '11px',
              color: 'var(--text-muted)',
              border: '0.5px solid var(--border)',
              borderRadius: '4px',
              padding: '2px 8px',
              maxWidth: '320px',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
              flexShrink: 1,
            }}>
              {state.dataPath}
            </span>
          )}
          <span style={{
            fontSize: '11px',
            color: 'var(--accent)',
            background: 'var(--accent-dim)',
            border: '0.5px solid var(--accent)',
            borderRadius: '4px',
            padding: '2px 8px',
            flexShrink: 0,
          }}>
            {state.taskType}
          </span>
        </div>

        <ProvenanceBadges state={state} />

        {/* Pipeline + budget */}
        <PipelineProgress
          stages={state.stages}
          costSpent={state.costSpent}
          budget={state.budget}
          costDetails={state.costDetails}
        />
        {metricRuns.length === 0 ? <TinkerTrainingProgress state={state} /> : null}

        {/* Data approval gate */}
        {state.status === 'awaiting_approval' && (
          <DataApprovalPanel state={state} onApprove={onApprove} onCancel={onCancel} />
        )}

        {state.status === 'failed' && (
          <section
            style={{
              background: 'var(--danger-dim)',
              border: '0.5px solid var(--danger)',
              borderRadius: 'var(--radius)',
              padding: '0.875rem 1rem',
              marginBottom: '1.5rem',
            }}
            role="alert"
          >
            <p style={{ fontSize: '12px', fontWeight: 600, color: 'var(--danger)', marginBottom: '0.25rem' }}>
              Run failed
            </p>
            <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
              {state.error ?? 'The backend run ended before producing a model.'}
            </p>
          </section>
        )}

        {state.status === 'cancelled' && (
          <section
            style={{
              background: 'var(--bg-surface)',
              border: '0.5px solid var(--warning)',
              borderRadius: 'var(--radius)',
              padding: '0.875rem 1rem',
              marginBottom: '1.5rem',
            }}
            role="status"
          >
            <p style={{ fontSize: '12px', fontWeight: 600, color: 'var(--warning)', marginBottom: '0.25rem' }}>
              Run cancelled
            </p>
            <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
              {hasCancelledArtifacts
                ? 'The backend stopped the training pipeline, but checkpoint and artifact files are available below.'
                : 'The backend stopped the training pipeline at the next safe checkpoint.'}
            </p>
          </section>
        )}

        <AutoResearchExplorer
          metricRuns={metricRuns}
          iterations={state.iterations}
          status={state.status}
          trainingProgress={state.trainingProgress}
          selectedRunId={effectiveSelectedMetricRunId}
          onSelectRun={setSelectedMetricRunId}
        />

        {/* Activity log */}
        <ActivityLog logs={state.logs} />

        {hasRunningDataPreview && (
          <section
            style={{
              background: 'var(--bg-surface)',
              border: '0.5px solid var(--accent)',
              borderRadius: 'var(--radius)',
              padding: '1.25rem',
              marginBottom: '1.5rem',
            }}
          >
            <FinalizedDataPanel
              state={state}
              subtitle="Curation has finalized the training data. Training and AutoResearch can continue while you inspect it now."
            />
          </section>
        )}

        {/* Final results */}
        {state.status === 'complete' && (
          <FinalResults state={state} onReset={onReset} onRefresh={onRefresh} />
        )}
        {hasTerminalArtifacts && (
          <section
            style={{
              background: 'var(--bg-surface)',
              border: `0.5px solid ${state.status === 'failed' ? 'var(--danger)' : 'var(--warning)'}`,
              borderRadius: 'var(--radius)',
              padding: '1.25rem',
              marginBottom: '1.5rem',
            }}
            aria-label={state.status === 'failed' ? 'Failed run artifacts' : 'Cancelled run artifacts'}
          >
            <div style={{ marginBottom: '0.75rem' }}>
              <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginBottom: '0.2rem' }}>
                {state.status === 'failed' ? 'Failed run artifacts' : 'Cancelled run artifacts'}
              </p>
              <p style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                Artifact links point to the best usable completed checkpoint when one exists; partial terminal candidates are kept out of the primary download set.
              </p>
            </div>
            <RunArtifactsPanel state={state} onExportSnapshot={() => exportRunSnapshot(state)} />
          </section>
        )}
      </main>
    </div>
  );
}
