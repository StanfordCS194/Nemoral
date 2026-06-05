import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip as RechartsTooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useState } from 'react';
import type { Iteration, MetricPoint, MetricRun, RunStatus, TrainingProgress } from '../types';
import { paddedDomain } from '../utils/chartDomain';
import { formatPrimaryMetric, metricPointValue, primaryMetricLabel } from '../utils/metricDisplay';
import Tooltip from './Tooltip';

interface Props {
  metricRuns: MetricRun[];
  iterations: Iteration[];
  status?: RunStatus;
  trainingProgress?: TrainingProgress | null;
  selectedRunId?: string | null;
  onSelectRun: (runId: string) => void;
}

interface ScorePoint {
  id: string;
  runIndex: number;
  xValue: number;
  xLabel: string;
  label: string;
  score: number;
  bestSoFar: number;
  improved: boolean;
  kind: MetricRun['kind'];
  status: string;
}

type ScoreAxisMode = 'iteration' | 'time' | 'money';

const tooltipStyle: React.CSSProperties = {
  background: 'var(--bg-elevated)',
  border: '0.5px solid var(--border)',
  borderRadius: '6px',
  fontSize: '12px',
  color: 'var(--text-primary)',
};

function iterationNumber(iteration: Iteration): number {
  const value = Number(iteration.id.replace(/\D+/g, ''));
  return Number.isFinite(value) ? value : 0;
}

function runStatusLabel(run?: MetricRun | null): string {
  if (!run) return '—';
  if (run.kind === 'baseline') return 'BASELINE';
  return run.status ?? 'CANDIDATE';
}

function metricRunForSelection(metricRuns: MetricRun[], selectedRunId?: string | null): MetricRun | null {
  return metricRuns.find(run => run.id === selectedRunId) ?? metricRuns[0] ?? null;
}

function scoreForRun(run: MetricRun): number | null {
  const latest = run.metrics[run.metrics.length - 1];
  return run.bestValidationScore ?? run.finalPrimaryMetric ?? metricPointValue(latest);
}

function formatRunCost(run: MetricRun): string {
  if (typeof run.costUsd === 'number' && Number.isFinite(run.costUsd)) {
    return `$${run.costUsd.toFixed(2)}`;
  }
  return run.costUnavailableReason || 'Cost unavailable';
}

function formatDuration(seconds?: number | null): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return '—';
  if (seconds < 60) return `${Math.max(0, seconds).toFixed(1)}s`;
  const minutes = Math.floor(seconds / 60);
  const remaining = Math.round(seconds % 60);
  if (minutes < 60) return `${minutes}m ${remaining}s`;
  const hours = Math.floor(minutes / 60);
  return `${hours}h ${minutes % 60}m`;
}

function formatAxisValue(value: number, mode: ScoreAxisMode): string {
  if (mode === 'money') return `$${value.toFixed(value < 10 ? 2 : 0)}`;
  if (mode === 'time') return formatDuration(value);
  return String(Math.round(value));
}

function axisLabel(mode: ScoreAxisMode): string {
  if (mode === 'money') return 'Cumulative accounted cost';
  if (mode === 'time') return 'Cumulative run time';
  return 'AutoResearch iteration';
}

function selectedRunTitle(run: MetricRun): string {
  if (run.kind === 'baseline') return 'Baseline';
  if (run.kind === 'candidate') return `AutoResearch #${run.runIndex}`;
  return `Run ${run.runIndex}`;
}

function selectedIteration(iterations: Iteration[], run: MetricRun | null): Iteration | null {
  if (!run || run.kind !== 'candidate') return null;
  return iterations.find(iteration => iterationNumber(iteration) === run.runIndex) ?? null;
}

function statusStyle(status: string): React.CSSProperties {
  const normalized = status.toUpperCase();
  const color = normalized === 'BASELINE'
    ? 'var(--accent)'
    : normalized === 'KEPT'
      ? 'var(--success)'
      : normalized === 'PENDING' || normalized === 'RUNNING'
        ? 'var(--accent)'
        : 'var(--warning)';
  return {
    display: 'inline-flex',
    alignItems: 'center',
    color,
    fontSize: '12px',
    fontWeight: 600,
    letterSpacing: 0,
  };
}

function DiffBlock({ diff }: { diff?: string | null }) {
  if (!diff) return null;
  return (
    <pre
      style={{
        margin: 0,
        fontSize: '11px',
        lineHeight: 1.5,
        color: 'var(--text-muted)',
        whiteSpace: 'pre-wrap',
        overflowWrap: 'anywhere',
      }}
    >
      {diff.split('\n').map((line, index) => (
        <span
          key={`${line}:${index}`}
          style={{
            display: 'block',
            color: line.startsWith('+') ? 'var(--success)' : line.startsWith('-') ? 'var(--danger)' : 'var(--text-muted)',
          }}
        >
          {line}
        </span>
      ))}
    </pre>
  );
}

function DetailRow({
  label,
  value,
  title,
  mono = false,
}: {
  label: string;
  value: React.ReactNode;
  title?: string;
  mono?: boolean;
}) {
  return (
    <div style={{ minWidth: 0 }}>
      <p style={{ fontSize: '10px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: '0.2rem' }}>
        {label}
      </p>
      <div
        title={title}
        style={{
          fontSize: mono ? '11px' : '12px',
          color: 'var(--text-primary)',
          lineHeight: 1.45,
          fontFamily: mono ? 'monospace' : 'inherit',
          overflowWrap: 'anywhere',
          minWidth: 0,
        }}
      >
        {value}
      </div>
    </div>
  );
}

function CollapsibleField({
  label,
  children,
  mono = false,
  defaultOpen = false,
}: {
  label: string;
  children: React.ReactNode;
  mono?: boolean;
  defaultOpen?: boolean;
}) {
  return (
    <details
      open={defaultOpen}
      style={{
        background: 'var(--bg-surface)',
        border: '0.5px solid var(--border-subtle)',
        borderRadius: '6px',
        padding: '0.5rem',
        color: 'var(--text-secondary)',
        fontSize: '12px',
      }}
    >
      <summary
        style={{
          cursor: 'pointer',
          color: 'var(--text-muted)',
          textTransform: 'uppercase',
          letterSpacing: '0.06em',
          fontSize: '10px',
          fontWeight: 600,
        }}
      >
        {label}
      </summary>
      <div
        style={{
          maxHeight: 96,
          overflowY: 'auto',
          marginTop: '0.5rem',
          fontFamily: mono ? 'monospace' : 'inherit',
          overflowWrap: 'anywhere',
        }}
      >
        {children}
      </div>
    </details>
  );
}

function EmptyAutoResearch({ status, trainingProgress }: { status?: RunStatus; trainingProgress?: TrainingProgress | null }) {
  const stepText = trainingProgress?.currentStep
    ? trainingProgress.maxSteps
      ? `${trainingProgress.currentStep} / ${trainingProgress.maxSteps}`
      : String(trainingProgress.currentStep)
    : '—';
  const message = status === 'complete'
    ? 'No AutoResearch metric runs were reported for this training run.'
    : 'AutoResearch metrics will appear after the first Tinker run completes.';
  return (
    <section
      style={{
        background: 'var(--bg-surface)',
        border: '0.5px solid var(--border)',
        borderRadius: 'var(--radius)',
        padding: '1rem',
        marginBottom: '1.5rem',
      }}
      aria-label="AutoResearch"
    >
      <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginBottom: '0.5rem' }}>AutoResearch</p>
      <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>{message}</p>
      <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '0.5rem' }}>
        Tinker training steps: <code style={{ color: 'var(--text-primary)' }}>{stepText}</code>
      </p>
    </section>
  );
}

function TrainingCurve({ run }: { run: MetricRun }) {
  const latestLabel = primaryMetricLabel(run.metrics[run.metrics.length - 1]?.primaryMetricLabel ?? run.primaryMetricLabel);
  const scoreLabel = latestLabel === 'Primary Score' ? 'Validation Score (CE/token)' : latestLabel;
  const data = run.metrics.map((metric: MetricPoint) => ({
    step: metric.iteration,
    loss: metric.loss,
    validationScore: metricPointValue(metric),
  }));
  const scoreLegend = scoreLabel === 'Primary Score' ? 'Real Validation Score (CE/token)' : `Real ${scoreLabel}`;
  const lossDomain = paddedDomain(data.map(point => point.loss), {
    fallback: [0, 0.5],
    clampMin: 0,
    minPadding: 0.02,
  });
  const validationDomain = paddedDomain(data.map(point => point.validationScore), {
    fallback: [0, 1],
    clampMin: 0,
    clampMax: 1,
    minPadding: 0.005,
  });

  return (
    <div style={{ minWidth: 0, height: '100%' }}>
      <div style={{ width: '100%', height: '100%', minWidth: 0 }}>
        <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 620, height: 320 }}>
          <LineChart data={data} margin={{ top: 8, right: 20, left: 0, bottom: 24 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
            <XAxis
              dataKey="step"
              type="number"
              domain={[1, 'dataMax']}
              allowDecimals={false}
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
              tickFormatter={value => Number(value).toFixed(2)}
            />
            <YAxis
              yAxisId="validation"
              orientation="right"
              domain={validationDomain}
              tick={{ fill: 'var(--text-muted)', fontSize: 10 }}
              tickLine={false}
              axisLine={{ stroke: 'var(--border)' }}
              tickFormatter={value => formatPrimaryMetric(Number(value), scoreLabel)}
            />
            <RechartsTooltip
              contentStyle={tooltipStyle}
              labelFormatter={value => `Step ${value}`}
              formatter={(value, name) => {
                if (value === null || value === undefined) return ['—', scoreLegend];
                const numeric = Number(value);
                return name === 'loss'
                  ? [numeric.toFixed(4), 'Train CE/token']
                  : [formatPrimaryMetric(numeric, scoreLabel), scoreLegend];
              }}
            />
            <Legend
              wrapperStyle={{ fontSize: '11px', color: 'var(--text-muted)', paddingTop: '8px' }}
              formatter={value => value === 'loss' ? 'Train CE/token' : scoreLegend}
            />
            <Line yAxisId="loss" type="monotone" dataKey="loss" stroke="var(--accent)" strokeWidth={1.5} dot={false} isAnimationActive={false} />
            <Line yAxisId="validation" type="monotone" dataKey="validationScore" stroke="var(--success)" strokeWidth={1.5} connectNulls dot={{ r: 2 }} activeDot={{ r: 4 }} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function RunStepProgress({ run }: { run: MetricRun }) {
  const completed = run.completedSteps ?? run.metrics.length;
  const maxSteps = run.maxSteps ?? null;
  const pct = maxSteps && maxSteps > 0 ? Math.min(100, (completed / maxSteps) * 100) : null;

  return (
    <div style={{ gridColumn: '1 / -1', minWidth: 0 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.75rem', marginBottom: '0.35rem' }}>
        <p style={{ fontSize: '10px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
          Run progress
        </p>
        <span style={{ fontSize: '11px', color: 'var(--text-secondary)', fontVariantNumeric: 'tabular-nums' }}>
          {maxSteps ? `${completed} / ${maxSteps}` : completed}
          {pct !== null ? ` (${pct.toFixed(0)}%)` : ''}
        </span>
      </div>
      {pct !== null ? (
        <div
          role="progressbar"
          aria-label="Selected AutoResearch run progress"
          aria-valuenow={pct}
          aria-valuemin={0}
          aria-valuemax={100}
          style={{
            height: 5,
            background: 'var(--bg-elevated)',
            borderRadius: 3,
            overflow: 'hidden',
            marginBottom: '0.4rem',
          }}
        >
          <div
            style={{
              width: `${pct}%`,
              height: '100%',
              background: 'var(--success)',
              transition: 'width 0.4s ease',
            }}
          />
        </div>
      ) : null}
    </div>
  );
}

export default function AutoResearchExplorer({
  metricRuns,
  iterations,
  status,
  trainingProgress,
  selectedRunId,
  onSelectRun,
}: Props) {
  const runs = [...metricRuns].sort((left, right) => left.runIndex - right.runIndex);
  const [axisMode, setAxisMode] = useState<ScoreAxisMode>('iteration');
  const selectedRun = metricRunForSelection(runs, selectedRunId);
  const selectedIter = selectedIteration(iterations, selectedRun);

  if (!runs.length || !selectedRun) {
    return <EmptyAutoResearch status={status} trainingProgress={trainingProgress} />;
  }

  const scoreData = runs.reduce<{ points: ScorePoint[]; bestSoFar: number; cumulativeCost: number; cumulativeTime: number }>((acc, run) => {
    const score = scoreForRun(run);
    if (score === null || score === undefined || !Number.isFinite(score)) return acc;
    const improved = score > acc.bestSoFar + 0.000001 || run.kind === 'baseline';
    const nextBest = Math.max(acc.bestSoFar, score);
    const nextCost = acc.cumulativeCost + (run.costUsd ?? 0);
    const nextTime = acc.cumulativeTime + (run.runtimeSeconds ?? 0);
    const xValue = axisMode === 'money'
      ? (nextCost > 0 ? nextCost : run.runIndex)
      : axisMode === 'time'
        ? (nextTime > 0 ? nextTime : run.runIndex)
        : run.runIndex;
    return {
      bestSoFar: nextBest,
      cumulativeCost: nextCost,
      cumulativeTime: nextTime,
      points: [
        ...acc.points,
        {
          id: run.id,
          runIndex: run.runIndex,
          xValue,
          xLabel: formatAxisValue(xValue, axisMode),
          label: run.label,
          score,
          bestSoFar: nextBest,
          improved,
          kind: run.kind,
          status: runStatusLabel(run),
        },
      ],
    };
  }, { points: [], bestSoFar: Number.NEGATIVE_INFINITY, cumulativeCost: 0, cumulativeTime: 0 }).points;
  const scoreDomain = paddedDomain(scoreData.flatMap(point => [point.score, point.bestSoFar]), {
    fallback: [0, 1],
    clampMin: 0,
    clampMax: 1,
    minPadding: 0.005,
  });
  const latestLabel = primaryMetricLabel(selectedRun.primaryMetricLabel);
  const scoreLabel = latestLabel === 'Primary Score' ? 'Validation Score (CE/token)' : latestLabel;
  const experiment = selectedRun.experiment ?? selectedIter?.experiment ?? 'Unmodified baseline training run';
  const diff = selectedRun.diff ?? selectedIter?.diff ?? null;
  const decision = runStatusLabel(selectedRun);
  const reason = selectedRun.reason ?? (selectedRun.kind === 'baseline' ? 'baseline' : null);
  const decisionText = decision === 'RUNNING' || decision === 'PENDING' ? '—' : decision;
  const reasonText = decision === 'RUNNING' || decision === 'PENDING' ? '—' : (reason ?? '—');
  const selectedTitle = selectedRunTitle(selectedRun);
  const selectedBestValidation = selectedRun.bestValidationScore ?? selectedRun.finalPrimaryMetric ?? scoreForRun(selectedRun);
  const selectedSamplerRef = selectedRun.bestSamplerPath ?? selectedRun.samplerPath;
  const chartClick = (event: unknown) => {
    const point = (event as { activePayload?: Array<{ payload?: ScorePoint }> }).activePayload?.[0]?.payload;
    if (point?.id) onSelectRun(point.id);
  };
  const renderScoreDot = (props: unknown) => {
    const dot = props as { cx?: number; cy?: number; payload?: ScorePoint };
    if (typeof dot.cx !== 'number' || typeof dot.cy !== 'number' || !dot.payload) return <g />;
    const isSelected = dot.payload.id === selectedRun.id;
    const isImprover = dot.payload.improved;
    const selectPoint = () => onSelectRun(dot.payload!.id);
    return (
      <g
        role="button"
        aria-label={`Select ${dot.payload.label}`}
        tabIndex={0}
        style={{ cursor: 'pointer' }}
        onMouseDown={(event) => {
          event.stopPropagation();
          selectPoint();
        }}
        onClick={(event) => {
          event.stopPropagation();
          selectPoint();
        }}
        onKeyDown={(event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            selectPoint();
          }
        }}
      >
        <circle
          cx={dot.cx}
          cy={dot.cy}
          r={14}
          fill="transparent"
          stroke="transparent"
          pointerEvents="all"
        />
        <circle
          cx={dot.cx}
          cy={dot.cy}
          r={isSelected ? 6 : 4}
          fill={isSelected ? 'var(--accent)' : isImprover ? 'var(--success)' : 'rgba(148, 163, 184, 0.35)'}
          stroke={isSelected ? 'var(--bg-base)' : isImprover ? 'var(--bg-base)' : 'rgba(148, 163, 184, 0.7)'}
          strokeWidth={isSelected ? 2 : 1.5}
          opacity={isImprover || isSelected ? 1 : 0.62}
          pointerEvents="none"
        />
      </g>
    );
  };
  const renderActiveScoreDot = (props: unknown) => {
    const dot = props as { cx?: number; cy?: number; payload?: ScorePoint };
    if (typeof dot.cx !== 'number' || typeof dot.cy !== 'number' || !dot.payload) return <g />;
    const selectPoint = () => onSelectRun(dot.payload!.id);
    const isImprover = dot.payload.improved;
    return (
      <g
        role="button"
        aria-label={`Select active ${dot.payload.label}`}
        tabIndex={0}
        style={{ cursor: 'pointer' }}
        onMouseDown={(event) => {
          event.stopPropagation();
          selectPoint();
        }}
        onClick={(event) => {
          event.stopPropagation();
          selectPoint();
        }}
        onKeyDown={(event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            selectPoint();
          }
        }}
      >
        <circle
          cx={dot.cx}
          cy={dot.cy}
          r={16}
          fill="transparent"
          stroke="transparent"
          pointerEvents="all"
        />
        <circle
          cx={dot.cx}
          cy={dot.cy}
          r={7}
          fill={isImprover ? 'var(--success)' : 'rgba(148, 163, 184, 0.6)'}
          stroke="var(--accent)"
          strokeWidth={2}
          pointerEvents="none"
        />
      </g>
    );
  };

  return (
    <div style={{ display: 'grid', gap: '12px', marginBottom: '1.5rem' }}>
      <section
        style={{
          background: 'var(--bg-surface)',
          border: '0.5px solid var(--border)',
          borderRadius: 'var(--radius)',
          padding: '1rem',
          minWidth: 0,
        }}
        aria-label="AutoResearch score curve"
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '1rem', flexWrap: 'wrap', marginBottom: '0.75rem' }}>
          <div style={{ display: 'flex', alignItems: 'center' }}>
            <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>AutoResearch best-so-far validation staircase</p>
            <Tooltip
              label="AutoResearch Best-So-Far Curve"
              body="The staircase tracks the best validation score found so far. Shadow points are inspectable runs that did not improve the best score."
            />
          </div>
          <div role="group" aria-label="AutoResearch x-axis" style={{ display: 'inline-flex', border: '0.5px solid var(--border)', borderRadius: '6px', overflow: 'hidden' }}>
            {(['iteration', 'time', 'money'] as ScoreAxisMode[]).map(mode => (
              <button
                key={mode}
                type="button"
                onClick={() => setAxisMode(mode)}
                aria-pressed={axisMode === mode}
                style={{
                  padding: '4px 9px',
                  border: 0,
                  borderRight: mode === 'money' ? 0 : '0.5px solid var(--border)',
                  background: axisMode === mode ? 'var(--accent-dim)' : 'transparent',
                  color: axisMode === mode ? 'var(--accent)' : 'var(--text-muted)',
                  fontSize: '11px',
                  cursor: 'pointer',
                  fontFamily: 'inherit',
                  textTransform: 'capitalize',
                }}
              >
                {mode}
              </button>
            ))}
          </div>
        </div>
        <div style={{ width: '100%', height: 260, minWidth: 0 }}>
          <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 900, height: 260 }}>
            <LineChart
              data={scoreData}
              margin={{ top: 8, right: 24, left: 0, bottom: 8 }}
              onClick={chartClick}
              style={{ cursor: 'pointer', outline: 'none' }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
              <XAxis
                dataKey="xValue"
                type="number"
                domain={[0, 'dataMax']}
                allowDecimals={axisMode !== 'iteration'}
                tick={{ fill: 'var(--text-muted)', fontSize: 10 }}
                tickLine={false}
                axisLine={{ stroke: 'var(--border)' }}
                tickFormatter={value => formatAxisValue(Number(value), axisMode)}
                label={{ value: axisLabel(axisMode), position: 'insideBottom', offset: -2, fill: 'var(--text-muted)', fontSize: 10 }}
              />
              <YAxis
                domain={scoreDomain}
                tick={{ fill: 'var(--text-muted)', fontSize: 10 }}
                tickLine={false}
                axisLine={{ stroke: 'var(--border)' }}
                tickFormatter={value => formatPrimaryMetric(Number(value), latestLabel)}
              />
              <RechartsTooltip
                cursor={false}
                contentStyle={tooltipStyle}
                labelFormatter={(_value, payload) => {
                  const point = payload?.[0]?.payload as ScorePoint | undefined;
                  if (!point) return axisLabel(axisMode);
                  return axisMode === 'iteration'
                    ? `Iteration ${point.runIndex}`
                    : `${axisLabel(axisMode)}: ${point.xLabel}`;
                }}
                formatter={(value, name, payload) => {
                  const point = payload.payload as ScorePoint | undefined;
                  if (name === 'Best so far') {
                    return [formatPrimaryMetric(Number(value), scoreLabel), 'Best so far'];
                  }
                  return [
                    formatPrimaryMetric(Number(value), scoreLabel),
                    point?.improved ? 'Improved run' : 'Shadow run',
                  ];
                }}
              />
              <Line
                type="stepAfter"
                dataKey="bestSoFar"
                name="Best so far"
                stroke="var(--success)"
                strokeWidth={2}
                dot={false}
                activeDot={false}
                isAnimationActive={false}
              />
              <Line
                type="linear"
                dataKey="score"
                name="Run validation score"
                stroke="transparent"
                strokeWidth={0}
                dot={renderScoreDot}
                activeDot={renderActiveScoreDot}
                isAnimationActive={false}
              />
              {scoreData.map((point, index) => {
                const previous = scoreData[index - 1];
                const next = scoreData[index + 1];
                const defaultBand = axisMode === 'iteration' ? 0.5 : Math.max(0.5, point.xValue * 0.05);
                const left = previous ? (previous.xValue + point.xValue) / 2 : point.xValue - defaultBand;
                const right = next ? (point.xValue + next.xValue) / 2 : point.xValue + defaultBand;
                return (
                  <ReferenceArea
                    key={`hit-${point.id}`}
                    x1={left}
                    x2={right}
                    y1={scoreDomain[0]}
                    y2={scoreDomain[1]}
                    fill="var(--accent)"
                    fillOpacity={0.001}
                    strokeOpacity={0}
                    ifOverflow="visible"
                    onClick={() => onSelectRun(point.id)}
                    style={{ cursor: 'pointer' }}
                  />
                );
              })}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section
        style={{
          background: 'var(--bg-surface)',
          border: '0.5px solid var(--border)',
          borderRadius: 'var(--radius)',
          padding: '1rem',
          minWidth: 0,
        }}
        aria-label="AutoResearch iteration details"
      >
        <div
          className="autoresearch-detail-grid"
          style={{
            display: 'grid',
            gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)',
            gap: '1rem',
            alignItems: 'stretch',
            height: 360,
            overflow: 'hidden',
            minWidth: 0,
          }}
        >
          <div style={{ minWidth: 0, display: 'grid', gridTemplateRows: 'auto 1fr', gap: '0.75rem', overflowY: 'auto', paddingRight: '0.25rem' }}>
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'minmax(0, 1fr) 92px 136px',
                gap: '0.75rem',
                alignItems: 'start',
              }}
            >
              <h3 style={{ fontSize: '16px', color: 'var(--text-primary)', margin: 0 }}>
                {selectedTitle}
              </h3>
              <DetailRow label="Decision" value={<span style={statusStyle(decisionText)}>{decisionText}</span>} />
              <DetailRow label="Reason" value={reasonText} />
            </div>

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
                gap: '0.75rem',
                overflow: 'visible',
                alignContent: 'start',
              }}
            >
              <DetailRow
                label="Best validation"
                value={selectedBestValidation !== null && selectedBestValidation !== undefined
                  ? formatPrimaryMetric(selectedBestValidation, scoreLabel)
                  : '—'}
              />
              <DetailRow label="Best step" value={selectedRun.bestStep ? `Step ${selectedRun.bestStep}` : '—'} />
              <DetailRow label="Run cost" value={formatRunCost(selectedRun)} />
              <DetailRow label="Run time" value={formatDuration(selectedRun.runtimeSeconds)} />
              <RunStepProgress run={selectedRun} />
              <DetailRow label="Base model" value={selectedRun.modelName ?? '—'} title={selectedRun.modelName ?? undefined} mono />
              <DetailRow
                label="Best sampler"
                value={selectedSamplerRef ?? '—'}
                title={selectedSamplerRef ?? undefined}
                mono
              />

              <div style={{ gridColumn: '1 / -1', minWidth: 0 }}>
                <CollapsibleField label="Change" defaultOpen>
                  {experiment}
                </CollapsibleField>
              </div>

              {diff ? (
                <div style={{ gridColumn: '1 / -1', minWidth: 0 }}>
                  <CollapsibleField label="Patch" mono defaultOpen>
                    <DiffBlock diff={diff} />
                  </CollapsibleField>
                </div>
              ) : null}
            </div>
          </div>
          <TrainingCurve run={selectedRun} />
        </div>
      </section>
    </div>
  );
}
