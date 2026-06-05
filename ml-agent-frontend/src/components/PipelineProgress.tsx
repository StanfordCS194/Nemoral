import type { CostDetails, PipelineStage } from '../types';
import Tooltip from './Tooltip';

interface Props {
  stages: PipelineStage[];
  costSpent: number;
  budget: number;
  costDetails?: CostDetails | null;
}

function StageIcon({ status }: { status: PipelineStage['status'] }) {
  const base: React.CSSProperties = {
    width: 24,
    height: 24,
    borderRadius: '50%',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    fontSize: '11px',
    fontWeight: 600,
    flexShrink: 0,
    transition: 'all 0.3s',
  };
  if (status === 'complete') {
    return (
      <span style={{ ...base, background: 'var(--success-dim)', color: 'var(--success)', border: '0.5px solid var(--success)' }}>
        ✓
      </span>
    );
  }
  if (status === 'in-progress') {
    return (
      <span style={{ ...base, background: 'var(--accent-dim)', color: 'var(--accent)', border: '0.5px solid var(--accent)' }}>
        ●
      </span>
    );
  }
  if (status === 'failed') {
    return (
      <span style={{ ...base, background: 'rgba(239, 68, 68, 0.12)', color: 'var(--danger)', border: '0.5px solid var(--danger)' }}>
        !
      </span>
    );
  }
  if (status === 'cancelled') {
    return (
      <span style={{ ...base, background: 'rgba(245, 158, 11, 0.12)', color: 'var(--warning)', border: '0.5px solid var(--warning)' }}>
        x
      </span>
    );
  }
  return (
    <span style={{ ...base, background: 'transparent', color: 'var(--text-muted)', border: '0.5px solid var(--border)' }}>
      ○
    </span>
  );
}

export default function PipelineProgress({ stages, costSpent, budget, costDetails }: Props) {
  const liveCost = costDetails?.mode === 'live_token_estimate' && typeof costDetails.liveTokenEstimatedUsd === 'number'
    ? costDetails.liveTokenEstimatedUsd
    : null;
  const displayedCost = liveCost ?? costSpent;
  const pct = budget > 0 ? Math.min((displayedCost / budget) * 100, 100) : 0;
  const barColor = pct >= 70 ? 'var(--danger)' : pct >= 50 ? 'var(--warning)' : 'var(--accent)';
  const costLabel = liveCost !== null
    ? 'Live token-ledger cost'
    : costDetails?.mode === 'accounted_estimate'
      ? 'Accounted final cost'
      : 'Accounted/estimated run cost';
  const costTooltip = liveCost !== null
    ? 'Deterministic published-price token ledger from Tinker token counts. This is not actual billing data.'
    : costDetails?.mode === 'accounted_estimate'
      ? 'Final backend-accounted or estimated run cost after training completed.'
      : costDetails?.unavailableReason ?? 'Cost is unavailable until the backend records token or artifact cost data.';
  const stageColor = (status: PipelineStage['status']) => {
    if (status === 'in-progress') return 'var(--accent)';
    if (status === 'failed') return 'var(--danger)';
    if (status === 'cancelled') return 'var(--warning)';
    if (status === 'complete') return 'var(--text-secondary)';
    return 'var(--text-muted)';
  };

  return (
    <section style={{ marginBottom: '1.5rem' }}>
      {/* Section label */}
      <div style={{ display: 'flex', alignItems: 'center', marginBottom: '0.625rem' }}>
        <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Training Pipeline</span>
        <Tooltip
          label="Training Pipeline Stages"
          body="Shows which step of the workflow is currently running. Stages run in order — each one must finish before the next begins."
        />
      </div>

      {/* Stage timeline */}
      <div
        style={{
          display: 'flex',
          alignItems: 'flex-start',
          gap: '0',
          overflowX: 'auto',
          paddingBottom: '0.5rem',
        }}
        role="list"
        aria-label="Pipeline stages"
      >
        {stages.map((stage, i) => (
          <div
            key={stage.id}
            role="listitem"
            style={{ display: 'flex', alignItems: 'center', flex: 1, minWidth: 0 }}
          >
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.375rem', padding: '0 0.25rem' }}>
              <StageIcon status={stage.status} />
              <span
                style={{
                  fontSize: '11px',
                  color: stageColor(stage.status),
                  textAlign: 'center',
                  whiteSpace: 'nowrap',
                  transition: 'color 0.3s',
                }}
              >
                {stage.label}
              </span>
            </div>
            {i < stages.length - 1 && (
              <div
                style={{
                  flex: 1,
                  height: '0.5px',
                  background: stage.status === 'complete' ? 'var(--success)' : 'var(--border)',
                  marginBottom: '16px',
                  transition: 'background 0.3s',
                }}
              />
            )}
          </div>
        ))}
      </div>

      {/* Budget bar */}
      <div style={{ marginTop: '1rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.375rem' }}>
          <div style={{ display: 'flex', alignItems: 'center' }}>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>{costLabel}</span>
            <Tooltip
              label="Run Cost Against Cap"
              body={costTooltip}
              placement="bottom"
            />
          </div>
          <span style={{ fontSize: '12px', color: 'var(--text-secondary)', fontVariantNumeric: 'tabular-nums' }}>
            ${displayedCost.toFixed(2)} / ${budget.toFixed(2)}
            <span style={{ marginLeft: '0.5rem', color: pct >= 70 ? 'var(--danger)' : pct >= 50 ? 'var(--warning)' : 'var(--text-muted)' }}>
              ({pct.toFixed(0)}%)
            </span>
          </span>
        </div>
        <div
          style={{
            height: 6,
            background: 'var(--bg-elevated)',
            borderRadius: 3,
            overflow: 'hidden',
          }}
          role="progressbar"
          aria-valuenow={pct}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label={costLabel}
        >
          <div
            style={{
              height: '100%',
              width: `${pct}%`,
              background: barColor,
              borderRadius: 3,
              transition: 'width 0.5s ease, background 0.3s',
            }}
          />
        </div>
      </div>
    </section>
  );
}
