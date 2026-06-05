import type { CostDetails, MetricPoint, TrainingProgress } from '../types';
import { formatPrimaryMetric, metricPointValue, primaryMetricLabel } from '../utils/metricDisplay';
import Tooltip from './Tooltip';

interface Props {
  metrics: MetricPoint[];
  costSpent: number;
  budget?: number;
  costDetails?: CostDetails | null;
  trainingProgress?: TrainingProgress | null;
}

const TOOLTIPS: Record<string, { label: string; body: string }> = {
  loss: {
    label: 'Train CE/token',
    body: 'Token-normalized cross entropy over assistant target tokens on training batches. Lower is better.',
  },
  primary: {
    label: 'Validation Score (CE/token)',
    body: 'The higher-is-better validation score derived from real validation CE/token on the validation split.',
  },
  cost: {
    label: 'Spend Display',
    body: 'During active Tinker training this shows the deterministic published-price token ledger. After completion it shows backend accounted or estimated run cost.',
  },
  iter: {
    label: 'Metric Points',
    body: 'How many metric points are displayed in the chart window. Long runs may retain only the latest points.',
  },
};

interface CardProps {
  label: string;
  value: string;
  tooltipKey: keyof typeof TOOLTIPS;
}

function MetricCard({ label, value, tooltipKey }: CardProps) {
  const tip = TOOLTIPS[tooltipKey];
  return (
    <div
      style={{
        background: 'var(--bg-surface)',
        border: '0.5px solid var(--border)',
        borderRadius: 'var(--radius)',
        padding: '1rem',
      }}
      role="status"
      aria-label={`${label}: ${value}`}
    >
      <div style={{ display: 'flex', alignItems: 'center', marginBottom: '0.375rem' }}>
        <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>{label}</p>
        <Tooltip label={tip.label} body={tip.body} />
      </div>
      <p style={{ fontSize: '24px', fontWeight: 500, color: 'var(--text-primary)', fontVariantNumeric: 'tabular-nums', letterSpacing: '-0.5px' }}>
        {value}
      </p>
    </div>
  );
}

export default function MetricsGrid({ metrics, costSpent, costDetails, trainingProgress }: Props) {
  const last = metrics[metrics.length - 1];
  const loss = last ? last.loss.toFixed(4) : '—';
  const scoreLabel = primaryMetricLabel(last?.primaryMetricLabel);
  const score = formatPrimaryMetric(metricPointValue(last), scoreLabel);
  const liveSpend = costDetails?.liveTokenEstimatedUsd;
  const costValue = typeof liveSpend === 'number' && costDetails?.mode === 'live_token_estimate'
    ? liveSpend
    : costSpent;
  const cost = `$${costValue.toFixed(2)}`;
  const costLabel = costDetails?.mode === 'live_token_estimate'
    ? 'Live token-ledger cost'
    : costDetails?.mode === 'accounted_estimate'
      ? 'Accounted final cost'
      : 'Accounted/estimated run cost';
  const totalPoints = trainingProgress?.metricTotalCount ?? last?.iteration ?? metrics.length;
  const windowPoints = trainingProgress?.metricWindowCount ?? metrics.length;
  const metricCount = windowPoints
    ? windowPoints < totalPoints
      ? `Last ${windowPoints} of ${totalPoints}`
      : String(windowPoints)
    : '—';

  return (
    <div
      className="metrics-grid"
      style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(4, minmax(0, 1fr))',
        gap: '12px',
        marginBottom: '1.5rem',
        minWidth: 0,
      }}
      aria-label="Training metrics"
    >
      <MetricCard label="Train CE/token" value={loss} tooltipKey="loss" />
      <MetricCard label={scoreLabel === 'Primary Score' ? 'Validation Score (CE/token)' : scoreLabel} value={score} tooltipKey="primary" />
      <MetricCard label={costLabel} value={cost} tooltipKey="cost" />
      <MetricCard label="Metric Points" value={metricCount} tooltipKey="iter" />
    </div>
  );
}
