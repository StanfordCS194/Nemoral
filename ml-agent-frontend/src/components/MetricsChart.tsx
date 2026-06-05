import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import type { MetricPoint, MetricRun } from '../types';
import { paddedDomain } from '../utils/chartDomain';
import { formatPrimaryMetric, metricPointValue, primaryMetricLabel, shortMetricLabel } from '../utils/metricDisplay';
import TooltipInfo from './Tooltip';

interface Props {
  metrics: MetricPoint[];
  metricRun?: MetricRun | null;
  metricRuns?: MetricRun[];
  selectedRunId?: string | null;
  onSelectRun?: (runId: string) => void;
}

const tooltipStyle: React.CSSProperties = {
  background: 'var(--bg-elevated)',
  border: '0.5px solid var(--border)',
  borderRadius: '6px',
  fontSize: '12px',
  color: 'var(--text-primary)',
};

function runStatusLabel(run?: MetricRun | null): string | null {
  if (!run) return null;
  if (run.kind === 'baseline') return 'BASELINE';
  return run.status ?? null;
}

function runOptionLabel(run: MetricRun): string {
  const metricLabel = primaryMetricLabel(run.primaryMetricLabel);
  const score = formatPrimaryMetric(run.bestValidationScore ?? run.finalPrimaryMetric, metricLabel);
  const scoreLabel = run.kind === 'candidate' ? 'Best validation' : shortMetricLabel(metricLabel);
  const status = runStatusLabel(run);
  return [run.label, status, `${scoreLabel} ${score}`].filter(Boolean).join(' · ');
}

function compactRef(value?: string | null): string | null {
  if (!value) return null;
  if (value.length <= 88) return value;
  return `${value.slice(0, 34)}…${value.slice(-44)}`;
}

export default function MetricsChart({ metrics, metricRun, metricRuns = [], selectedRunId, onSelectRun }: Props) {
  const chartMetrics = metricRun?.metrics ?? metrics;
  const latestPoint = chartMetrics[chartMetrics.length - 1];
  const latestLabel = primaryMetricLabel(latestPoint?.primaryMetricLabel ?? metricRun?.primaryMetricLabel);
  const latestStep = chartMetrics[chartMetrics.length - 1]?.iteration ?? chartMetrics.length;
  const windowLabel = metricRun
    ? `${chartMetrics.length} points`
    : chartMetrics.length && latestStep > chartMetrics.length
      ? `Last ${chartMetrics.length} of ${latestStep}`
      : chartMetrics.length
        ? `${chartMetrics.length} points`
        : null;
  const selectedStatus = runStatusLabel(metricRun);
  const latestValidationScore = metricPointValue(latestPoint);
  const latestValidationText = formatPrimaryMetric(latestValidationScore, latestLabel);
  const bestValidationScore = metricRun?.bestValidationScore ?? metricRun?.finalPrimaryMetric;
  const hasDistinctBestValidation = metricRun?.kind === 'candidate'
    && typeof bestValidationScore === 'number'
    && typeof latestValidationScore === 'number'
    && Math.abs(bestValidationScore - latestValidationScore) > 0.0005;
  const bestValidationText = hasDistinctBestValidation
    ? formatPrimaryMetric(bestValidationScore, metricRun.primaryMetricLabel)
    : null;
  const data = chartMetrics.map(m => ({
    iter: m.iteration,
    loss: m.loss,
    primaryScore: metricPointValue(m),
  }));
  const lossDomain = paddedDomain(data.map(point => point.loss), {
    fallback: [0, 0.5],
    clampMin: 0,
    minPadding: 0.02,
  });
  const scoreDomain = paddedDomain(data.map(point => point.primaryScore), {
    fallback: [0, 1],
    clampMin: 0,
    clampMax: 1,
    minPadding: 0.005,
  });
  const scoreLegend = latestLabel === 'Primary Score' ? 'Real Validation Score (CE/token)' : `Real ${latestLabel}`;

  return (
    <div
      style={{
        background: 'var(--bg-surface)',
        border: '0.5px solid var(--border)',
        borderRadius: 'var(--radius)',
        padding: '1rem',
        minHeight: '420px',
        width: '100%',
        minWidth: 0,
      }}
      aria-label="Training metrics chart"
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) auto', gap: '0.75rem', alignItems: 'start', marginBottom: '0.75rem' }}>
        <div style={{ minWidth: 0 }}>
          <div style={{ display: 'flex', alignItems: 'center', marginBottom: '0.35rem' }}>
            <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Training Curves</p>
            <TooltipInfo
              label="Training Curves"
              body="Shows one Tinker run at a time. Baseline is run 0; AutoResearch candidates are separate runs because their step counts and configs may differ."
            />
            {windowLabel ? (
              <span style={{ marginLeft: 'auto', fontSize: '11px', color: 'var(--text-muted)' }}>
                {windowLabel}
              </span>
            ) : null}
          </div>
          {metricRun ? (
            <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', flexWrap: 'wrap' }}>
              <span style={{ fontSize: '10px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                Selected run
              </span>
              <strong style={{ fontSize: '12px', color: 'var(--text-primary)', overflowWrap: 'anywhere' }}>
                {metricRun.label}
              </strong>
              {selectedStatus ? <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{selectedStatus}</span> : null}
            </div>
          ) : null}
        </div>
        {metricRuns.length > 1 ? (
          <select
            value={selectedRunId ?? metricRun?.id ?? ''}
            onChange={event => onSelectRun?.(event.target.value)}
            aria-label="Select Tinker run"
            style={{
              maxWidth: '360px',
              minWidth: '220px',
              background: 'var(--bg-elevated)',
              color: 'var(--text-secondary)',
              border: '0.5px solid var(--border)',
              borderRadius: '6px',
              fontSize: '12px',
              padding: '0.4rem 0.5rem',
              fontFamily: 'inherit',
            }}
          >
            {metricRuns.map(run => (
              <option key={run.id} value={run.id}>{runOptionLabel(run)}</option>
            ))}
          </select>
        ) : null}
      </div>
      {data.length === 0 ? (
        <div style={{ height: '250px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <span style={{ fontSize: '13px', color: 'var(--text-muted)' }}>Awaiting training data…</span>
        </div>
      ) : (
        <div style={{ width: '100%', height: 240, minWidth: 0 }}>
          <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 600, height: 240 }}>
          <LineChart data={data} margin={{ top: 8, right: 20, left: 0, bottom: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
            <XAxis
              dataKey="iter"
              type="number"
              domain={[1, 'dataMax']}
              allowDecimals={false}
              interval="preserveStartEnd"
              minTickGap={24}
              tick={{ fill: 'var(--text-muted)', fontSize: 10 }}
              tickLine={false}
              axisLine={{ stroke: 'var(--border)' }}
              label={{ value: 'Step', position: 'insideBottom', offset: -2, fill: 'var(--text-muted)', fontSize: 10 }}
            />
            <YAxis
              yAxisId="loss"
              domain={lossDomain}
              tick={{ fill: 'var(--text-muted)', fontSize: 10 }}
              tickLine={false}
              axisLine={{ stroke: 'var(--border)' }}
            />
            <YAxis
              yAxisId="acc"
              orientation="right"
              domain={scoreDomain}
              tick={{ fill: 'var(--text-muted)', fontSize: 10 }}
              tickLine={false}
              axisLine={{ stroke: 'var(--border)' }}
              tickFormatter={v => formatPrimaryMetric(Number(v), latestLabel)}
            />
            <Tooltip
              contentStyle={tooltipStyle}
              labelFormatter={v => `Step ${v}`}
              formatter={(value, name) => {
                if (value === null || value === undefined) return ['—', scoreLegend];
                const v = Number(value);
                return name === 'loss'
                  ? [v.toFixed(4), 'Train CE/token']
                  : [formatPrimaryMetric(v, latestLabel), scoreLegend];
              }}
            />
            <Legend
              wrapperStyle={{ fontSize: '11px', color: 'var(--text-muted)' }}
              formatter={(value) => value === 'loss' ? 'Train CE/token' : scoreLegend}
            />
            <Line
              yAxisId="loss"
              type="monotone"
              dataKey="loss"
              stroke="var(--accent)"
              strokeWidth={1.5}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              yAxisId="acc"
              type="monotone"
              dataKey="primaryScore"
              stroke="var(--success)"
              strokeWidth={1.5}
              connectNulls
              dot={{ r: 2 }}
              activeDot={{ r: 4 }}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
        </div>
      )}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
          gap: '0.5rem',
          borderTop: '0.5px solid var(--border-subtle)',
          paddingTop: '0.75rem',
          marginTop: '0.75rem',
          fontSize: '11px',
          color: 'var(--text-muted)',
        }}
      >
        <span>Latest train CE/token: <code style={{ color: 'var(--text-primary)' }}>{metricRun?.finalLoss?.toFixed(4) ?? chartMetrics[chartMetrics.length - 1]?.loss?.toFixed(4) ?? '—'}</code></span>
        <span>{latestLabel === 'Primary Score' ? 'Latest validation score' : shortMetricLabel(latestLabel)}: <code style={{ color: 'var(--text-primary)' }}>{latestValidationText}</code></span>
        {bestValidationText ? (
          <span>Best validation score: <code style={{ color: 'var(--text-primary)' }}>{bestValidationText}</code></span>
        ) : null}
        {typeof metricRun?.costUsd === 'number' ? (
          <span>Run cost: <code style={{ color: 'var(--text-primary)' }}>${metricRun.costUsd.toFixed(2)}</code></span>
        ) : null}
        {metricRun?.bestSamplerPath || metricRun?.samplerPath ? (
          <span title={metricRun.bestSamplerPath ?? metricRun.samplerPath ?? undefined}>
            Best sampler: <code style={{ color: 'var(--text-primary)' }}>{compactRef(metricRun.bestSamplerPath ?? metricRun.samplerPath)}</code>
          </span>
        ) : null}
      </div>
      {metricRun?.diff ? (
        <pre
          style={{
            margin: '0.5rem 0 0',
            color: 'var(--text-muted)',
            background: 'var(--bg-elevated)',
            border: '0.5px solid var(--border-subtle)',
            borderRadius: '6px',
            padding: '0.5rem',
            fontSize: '10px',
            whiteSpace: 'pre-wrap',
            overflowWrap: 'anywhere',
          }}
        >
          {metricRun.diff}
        </pre>
      ) : null}
    </div>
  );
}
