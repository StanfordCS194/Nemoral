import { useEffect, useState } from 'react';
import { resolveApiHref } from '../api/runs';
import type { TrainingState } from '../types';

interface FinalizedDataSample {
  split: 'train' | 'val' | 'test';
  text: string;
  label: string;
  sourceKind: string;
  sourceLabel: string;
  sourceFullLabel?: string;
  sourceUrl?: string;
  sourceQuery?: string;
}

interface Props {
  state: TrainingState;
  subtitle?: string;
  collapsed?: boolean;
}

function stringifyField(value: unknown): string {
  if (typeof value === 'string') return value;
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  if (value && typeof value === 'object') {
    const objectValue = value as Record<string, unknown>;
    for (const key of ['text', 'input', 'prompt', 'question', 'content', 'label', 'output', 'answer', 'target']) {
      const nested = objectValue[key];
      if (typeof nested === 'string' && nested.trim()) return nested;
      if (typeof nested === 'number' || typeof nested === 'boolean') return String(nested);
    }
    return JSON.stringify(value);
  }
  return '';
}

function textFromRow(row: {
  input?: unknown;
  prompt?: unknown;
  question?: unknown;
  content?: unknown;
  messages?: Array<{ role?: string; content?: unknown }>;
}): string {
  for (const value of [row.input, row.prompt, row.question, row.content]) {
    const text = stringifyField(value).trim();
    if (text) return text;
  }
  const userMessage = row.messages?.find(message => message.role === 'user');
  return stringifyField(userMessage?.content).trim();
}

function labelFromRow(row: {
  output?: unknown;
  label?: unknown;
  answer?: unknown;
  target?: unknown;
  messages?: Array<{ role?: string; content?: unknown }>;
}): string {
  for (const value of [row.output, row.label, row.answer, row.target]) {
    const label = stringifyField(value).trim();
    if (label) return label;
  }
  const assistantMessage = [...(row.messages ?? [])].reverse().find(message => message.role === 'assistant');
  return stringifyField(assistantMessage?.content).trim();
}

function compactSourceLabel(value: string): string {
  if (!value) return 'unknown';
  if (/^https?:\/\//i.test(value)) {
    try {
      return new URL(value).hostname;
    } catch {
      return value;
    }
  }
  const normalized = value.replace(/\\/g, '/');
  const parts = normalized.split('/').filter(Boolean);
  return parts.length ? parts[parts.length - 1] : value;
}

export default function FinalizedDataPanel({ state, subtitle, collapsed = false }: Props) {
  const [dataSamples, setDataSamples] = useState<FinalizedDataSample[]>([]);
  const [dataPreviewError, setDataPreviewError] = useState<string | null>(null);
  const [isOpen, setIsOpen] = useState(!collapsed);
  const artifactFiles = state.artifacts?.files.filter(file => file.exists) ?? [];
  const curationTrainArtifact = artifactFiles.find(file => file.name === 'curation_train' && file.downloadPath);
  const curationValArtifact = artifactFiles.find(file => file.name === 'curation_val' && file.downloadPath);
  const curationTestArtifact = artifactFiles.find(file => file.name === 'curation_test' && file.downloadPath);
  const sourceReportArtifact = artifactFiles.find(file => file.name === 'data_source_report' && file.downloadPath);
  const datasetInfo = (state.result?.data_curation as { dataset?: { train_size?: number; val_size?: number; test_size?: number } } | undefined)?.dataset
    ?? (state.result?.dataset as { train_size?: number; val_size?: number; test_size?: number } | undefined);
  const [derivedCounts, setDerivedCounts] = useState({ train: 0, val: 0, test: 0 });
  const totalFinalizedRows = (datasetInfo?.train_size ?? derivedCounts.train)
    + (datasetInfo?.val_size ?? derivedCounts.val)
    + (datasetInfo?.test_size ?? derivedCounts.test);

  useEffect(() => {
    let cancelled = false;

    const loadSamples = async () => {
      const artifactSpecs = [
        { split: 'train' as const, href: resolveApiHref(curationTrainArtifact?.downloadPath) },
        { split: 'val' as const, href: resolveApiHref(curationValArtifact?.downloadPath) },
        { split: 'test' as const, href: resolveApiHref(curationTestArtifact?.downloadPath) },
      ].filter(item => Boolean(item.href));

      if (!artifactSpecs.length) {
        setDataSamples([]);
        setDerivedCounts({ train: 0, val: 0, test: 0 });
        setDataPreviewError(null);
        return;
      }

      try {
        const loaded = await Promise.all(
          artifactSpecs.map(async ({ split, href }) => {
            const response = await fetch(href as string);
            if (!response.ok) {
              throw new Error(`Failed to load ${split} split preview.`);
            }
            const text = await response.text();
            const rows = text.split('\n').filter(Boolean);
            const samples = rows.slice(0, 2).map(line => {
              const parsed = JSON.parse(line) as {
                input?: unknown;
                output?: unknown;
                prompt?: unknown;
                question?: unknown;
                content?: unknown;
                label?: unknown;
                answer?: unknown;
                target?: unknown;
                messages?: Array<{ role?: string; content?: unknown }>;
                source_kind?: string;
                source_locator?: string;
                metadata?: {
                  document_metadata?: {
                    source_type?: string | null;
                    source_path?: string | null;
                    url?: string | null;
                    title?: string | null;
                    domain?: string | null;
                    query?: string | null;
                  };
                };
              };
              const documentMetadata = parsed.metadata?.document_metadata;
              const sourceKind = documentMetadata?.source_type ?? parsed.source_kind ?? 'unknown';
              const rawSourceLabel = documentMetadata?.title
                ?? documentMetadata?.domain
                ?? documentMetadata?.source_path
                ?? parsed.source_locator
                ?? 'unknown';
              return {
                split,
                text: textFromRow(parsed),
                label: labelFromRow(parsed),
                sourceKind,
                sourceLabel: compactSourceLabel(rawSourceLabel),
                sourceFullLabel: rawSourceLabel,
                sourceUrl: documentMetadata?.url ?? undefined,
                sourceQuery: documentMetadata?.query ?? undefined,
              } satisfies FinalizedDataSample;
            });
            return { split, count: rows.length, samples };
          })
        );
        if (!cancelled) {
          const counts = { train: 0, val: 0, test: 0 };
          for (const item of loaded) counts[item.split] = item.count;
          setDerivedCounts(counts);
          setDataSamples(loaded.flatMap(item => item.samples));
          setDataPreviewError(null);
        }
      } catch (error) {
        if (!cancelled) {
          setDataSamples([]);
          setDataPreviewError(error instanceof Error ? error.message : String(error));
        }
      }
    };

    void loadSamples();
    return () => {
      cancelled = true;
    };
  }, [
    curationTrainArtifact?.downloadPath,
    curationValArtifact?.downloadPath,
    curationTestArtifact?.downloadPath,
  ]);

  if (!datasetInfo && dataSamples.length === 0 && !dataPreviewError && !curationTrainArtifact && !curationValArtifact && !curationTestArtifact) {
    return null;
  }

  const counts = {
    train: datasetInfo?.train_size ?? derivedCounts.train,
    val: datasetInfo?.val_size ?? derivedCounts.val,
    test: datasetInfo?.test_size ?? derivedCounts.test,
  };

  return (
    <details
      open={isOpen}
      onToggle={event => {
        const nextOpen = event.currentTarget.open;
        setIsOpen(current => current === nextOpen ? current : nextOpen);
      }}
      style={{
        borderTop: '0.5px solid var(--border)',
        paddingTop: '1rem',
        marginBottom: '1.5rem',
        textAlign: 'left',
      }}
    >
      <summary
        style={{
          cursor: 'pointer',
          fontSize: '12px',
          color: 'var(--text-primary)',
          fontWeight: 600,
          marginBottom: isOpen ? '0.75rem' : 0,
        }}
      >
        Finalized Training Data{' '}
        <span style={{ color: 'var(--text-muted)', fontWeight: 400 }}>
          ({totalFinalizedRows || '—'} rows)
        </span>
      </summary>
      {isOpen ? (
        <>
      {subtitle ? (
        <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginBottom: '0.75rem' }}>
          {subtitle}
        </p>
      ) : null}
      {dataSamples.length > 0 ? (
        <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginBottom: '0.75rem' }}>
          Showing {dataSamples.length} of {totalFinalizedRows} finalized dataset rows. Training uses the train split; val/test rows are retained for evaluation or inspection when the runner supports them.
        </p>
      ) : null}
      {sourceReportArtifact?.downloadPath ? (
        <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginBottom: '0.75rem' }}>
          Source provenance is available in the{' '}
          <a
            href={resolveApiHref(sourceReportArtifact.downloadPath) ?? '#'}
            target="_blank"
            rel="noreferrer"
            style={{ color: 'var(--accent)', textDecoration: 'none' }}
          >
            source report
          </a>
          .
        </p>
      ) : null}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(110px, 1fr))',
          gap: '8px',
          marginBottom: '0.75rem',
        }}
      >
        {[
          { label: 'Total rows', value: String(totalFinalizedRows) },
          { label: 'Train', value: String(counts.train) },
          { label: 'Val', value: String(counts.val) },
          { label: 'Test', value: String(counts.test) },
        ].map(item => (
          <div
            key={item.label}
            style={{
              background: 'var(--bg-elevated)',
              border: '0.5px solid var(--border)',
              borderRadius: '6px',
              padding: '0.75rem',
            }}
          >
            <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginBottom: '0.25rem' }}>{item.label}</div>
            <div style={{ fontSize: '20px', color: 'var(--text-primary)', fontVariantNumeric: 'tabular-nums' }}>{item.value}</div>
          </div>
        ))}
      </div>
      {totalFinalizedRows <= 20 ? (
        <p style={{ fontSize: '12px', color: 'var(--warning)', marginBottom: '0.75rem' }}>
          This run only finalized {totalFinalizedRows} usable examples, so the training split is small. That means the issue is upstream in data generation/curation yield, not in the train/val/test splitter.
        </p>
      ) : null}
      {dataPreviewError ? (
        <p style={{ fontSize: '12px', color: 'var(--danger)', marginBottom: '0.75rem' }}>{dataPreviewError}</p>
      ) : null}
      {dataSamples.length > 0 ? (
        <div
          style={{
            background: 'var(--bg-elevated)',
            border: '0.5px solid var(--border)',
            borderRadius: '6px',
            overflow: 'hidden',
          }}
        >
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '72px 88px minmax(140px, 220px) 1fr',
              gap: '0.75rem',
              padding: '0.625rem 0.75rem',
              borderBottom: '0.5px solid var(--border)',
              fontSize: '11px',
              color: 'var(--text-muted)',
              textTransform: 'uppercase',
              letterSpacing: '0.04em',
            }}
          >
            <span>Split</span>
            <span>Label</span>
            <span>Source</span>
            <span>Text</span>
          </div>
          {dataSamples.map((row, index) => (
            <div
              key={`${row.split}-${index}`}
              style={{
                display: 'grid',
                gridTemplateColumns: '72px 88px minmax(140px, 220px) 1fr',
                gap: '0.75rem',
                padding: '0.75rem',
                borderBottom: index === dataSamples.length - 1 ? 'none' : '0.5px solid var(--border-subtle)',
                alignItems: 'start',
              }}
            >
              <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{row.split}</span>
              <code style={{ fontSize: '11px', color: 'var(--accent)' }}>{row.label || '—'}</code>
              <div style={{ display: 'grid', gap: '0.2rem' }}>
                <code
                  title={row.sourceFullLabel || row.sourceLabel || 'unknown'}
                  style={{ fontSize: '11px', color: 'var(--text-secondary)', whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}
                >
                  {row.sourceLabel || 'unknown'}
                </code>
                <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                  {row.sourceKind || 'unknown'}
                  {row.sourceQuery ? ` · query: ${row.sourceQuery}` : ''}
                </span>
                {row.sourceUrl ? (
                  <a
                    href={row.sourceUrl}
                    target="_blank"
                    rel="noreferrer"
                    style={{ fontSize: '11px', color: 'var(--accent)', textDecoration: 'none' }}
                  >
                    Open source
                  </a>
                ) : null}
              </div>
              <div style={{ fontSize: '12px', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                {row.text || '—'}
              </div>
            </div>
          ))}
        </div>
      ) : null}
        </>
      ) : null}
    </details>
  );
}
