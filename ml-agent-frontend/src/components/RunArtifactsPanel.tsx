import { useState } from 'react';
import { resolveApiHref } from '../api/runs';
import type { ArtifactFile, TrainingState } from '../types';

interface Props {
  state: TrainingState;
  onExportSnapshot: () => void;
}

type ArtifactGroup = 'Model Outputs' | 'Training Run' | 'AutoResearch' | 'Finalized Data' | 'Data Provenance' | 'Debug / Reproduction';
type PreviewMode = 'json' | 'jsonl' | 'markdown' | 'text';

interface ArtifactDescriptor {
  group: ArtifactGroup;
  label: string;
  description: string;
  bundlePath: string;
  previewMode?: PreviewMode;
}

interface ArtifactItem {
  id: string;
  group: ArtifactGroup;
  label: string;
  description: string;
  badge: string;
  value: string;
  localPath?: string | null;
  href?: string | null;
  previewMode?: PreviewMode;
  copyLabel?: string;
  copyValue?: string;
}

interface PreviewState {
  title: string;
  body: string;
}

const GROUPS: ArtifactGroup[] = [
  'Model Outputs',
  'Training Run',
  'AutoResearch',
  'Finalized Data',
  'Data Provenance',
  'Debug / Reproduction',
];

const ARTIFACT_DESCRIPTORS: Record<string, ArtifactDescriptor> = {
  manifest: {
    group: 'Training Run',
    label: 'Run manifest',
    description: 'Run metadata, backend, model, step count, and artifact refs.',
    bundlePath: 'training/manifest.json',
    previewMode: 'json',
  },
  metrics: {
    group: 'Training Run',
    label: 'Metrics summary',
    description: 'Scalar metrics summary reported for the selected training artifact.',
    bundlePath: 'training/metrics.json',
    previewMode: 'json',
  },
  metrics_log: {
    group: 'Training Run',
    label: 'Metrics log',
    description: 'Per-step metric rows used by the training curve.',
    bundlePath: 'training/metrics.jsonl',
    previewMode: 'jsonl',
  },
  sample: {
    group: 'Model Outputs',
    label: 'Sample output',
    description: 'Saved sample generation from the selected model artifact.',
    bundlePath: 'training/sample.json',
    previewMode: 'json',
  },
  diary: {
    group: 'AutoResearch',
    label: 'Research diary',
    description: 'AutoResearch diary entries and candidate decisions.',
    bundlePath: 'training/research_diary.jsonl',
    previewMode: 'jsonl',
  },
  data_manifest: {
    group: 'Data Provenance',
    label: 'DataGen manifest',
    description: 'DataGen artifact manifest and file inventory.',
    bundlePath: 'data/provenance/datagen_manifest.json',
    previewMode: 'json',
  },
  data_handoff: {
    group: 'Data Provenance',
    label: 'Data handoff',
    description: 'Raw handoff payload passed from DataGen into curation.',
    bundlePath: 'data/provenance/raw_handoff_data.json',
    previewMode: 'json',
  },
  data_curation_report: {
    group: 'Data Provenance',
    label: 'DataGen curation report',
    description: 'Human-readable DataGen curation summary.',
    bundlePath: 'data/provenance/datagen_curation_report.md',
    previewMode: 'markdown',
  },
  data_debug_context: {
    group: 'Debug / Reproduction',
    label: 'Debug context',
    description: 'Detailed context for reproducing DataGen decisions.',
    bundlePath: 'debug/debug_context.json',
    previewMode: 'json',
  },
  data_source_report: {
    group: 'Data Provenance',
    label: 'Data source report',
    description: 'Human-readable source provenance from DataGen.',
    bundlePath: 'data/provenance/source_report.md',
    previewMode: 'markdown',
  },
  curation_manifest: {
    group: 'Finalized Data',
    label: 'Curation manifest',
    description: 'Curation schema, split counts, validation report, and artifact refs.',
    bundlePath: 'data/finalized/manifest.json',
    previewMode: 'json',
  },
  curation_human_readable: {
    group: 'Finalized Data',
    label: 'Curation summary',
    description: 'Human-readable summary of the finalized dataset.',
    bundlePath: 'data/finalized/human_readable.md',
    previewMode: 'markdown',
  },
  curation_result: {
    group: 'Finalized Data',
    label: 'Curation result',
    description: 'Structured curation result returned to the training pipeline.',
    bundlePath: 'data/finalized/result.json',
    previewMode: 'json',
  },
  curation_train: {
    group: 'Finalized Data',
    label: 'Train split',
    description: 'Finalized examples used for training.',
    bundlePath: 'data/finalized/train.jsonl',
    previewMode: 'jsonl',
  },
  curation_val: {
    group: 'Finalized Data',
    label: 'Validation split',
    description: 'Finalized validation examples retained for eval or inspection.',
    bundlePath: 'data/finalized/val.jsonl',
    previewMode: 'jsonl',
  },
  curation_test: {
    group: 'Finalized Data',
    label: 'Test split',
    description: 'Finalized test examples retained for eval or inspection.',
    bundlePath: 'data/finalized/test.jsonl',
    previewMode: 'jsonl',
  },
  curation_summary: {
    group: 'Finalized Data',
    label: 'Curation metrics summary',
    description: 'Final split counts for the curated dataset.',
    bundlePath: 'data/finalized/summary.json',
    previewMode: 'json',
  },
};

function fileBadge(file: ArtifactFile): string {
  const path = file.path ?? '';
  if (
    file.contentType.includes('jsonl')
    || file.contentType.includes('ndjson')
    || path.endsWith('.jsonl')
    || file.name.endsWith('_train')
    || file.name.endsWith('_val')
    || file.name.endsWith('_test')
    || file.name === 'metrics_log'
    || file.name === 'diary'
  ) {
    return 'JSONL';
  }
  if (file.contentType.includes('json')) return 'JSON';
  if (file.contentType.includes('markdown')) return 'Markdown';
  if (file.contentType.startsWith('text/')) return 'Text';
  return 'File';
}

function refBadge(value: string): string {
  if (value.startsWith('tinker://')) return 'Tinker ref';
  if (value.startsWith('dry-run://')) return 'Dry-run ref';
  return 'Ref';
}

function compactRef(value: string): string {
  if (value.length <= 96) return value;
  return `${value.slice(0, 34)}…${value.slice(-48)}`;
}

function formatPreviewText(raw: string, mode: PreviewMode): string {
  const maxChars = 50000;
  const bounded = raw.length > maxChars
    ? `${raw.slice(0, maxChars)}\n\nPreview truncated to first ${maxChars.toLocaleString()} characters.`
    : raw;
  if (mode === 'json') {
    if (raw.length > maxChars) return bounded;
    try {
      return JSON.stringify(JSON.parse(raw), null, 2);
    } catch {
      return bounded;
    }
  }
  if (mode === 'jsonl') {
    const rows = bounded.split('\n').filter(Boolean);
    const sample = rows.slice(0, 12).map((line, index) => {
      try {
        return `${index + 1}. ${JSON.stringify(JSON.parse(line), null, 2)}`;
      } catch {
        return `${index + 1}. ${line}`;
      }
    });
    const suffix = rows.length > sample.length ? `\n\nShowing first ${sample.length} of ${rows.length} rows.` : '';
    return `${sample.join('\n')}${suffix}`;
  }
  return bounded;
}

function artifactItems(state: TrainingState): ArtifactItem[] {
  const artifacts = state.artifacts;
  if (!artifacts) return [];

  const items: ArtifactItem[] = [];
  const bestSampler = artifacts.checkpoints?.best_sampler_path ?? artifacts.checkpoints?.sampler_path;

  if (typeof bestSampler === 'string' && bestSampler) {
    items.push({
      id: 'ref-best_sampler_path',
      group: 'Model Outputs',
      label: 'Best sampler',
      description: 'Sampler checkpoint for Live Inference and sampling.',
      badge: refBadge(bestSampler),
      value: compactRef(bestSampler),
      copyLabel: 'Copy ref',
      copyValue: bestSampler,
    });
  }
  for (const file of artifacts.files.filter(file => file.exists)) {
    const descriptor = ARTIFACT_DESCRIPTORS[file.name] ?? {
      group: 'Debug / Reproduction' as const,
      label: file.label,
      description: 'Backend artifact produced during this run.',
      bundlePath: file.name,
      previewMode: file.contentType.startsWith('text/') ? 'text' as const : undefined,
    };
    items.push({
      id: `file-${file.name}`,
      group: descriptor.group,
      label: descriptor.label,
      description: descriptor.description,
      badge: fileBadge(file),
      value: descriptor.bundlePath,
      localPath: file.path,
      href: resolveApiHref(file.downloadPath),
      previewMode: descriptor.previewMode,
    });
  }
  return items;
}

const badgeStyle: React.CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  border: '0.5px solid var(--border)',
  borderRadius: '4px',
  padding: '1px 6px',
  fontSize: '10px',
  color: 'var(--text-muted)',
  lineHeight: 1.6,
  whiteSpace: 'nowrap',
};

const actionStyle: React.CSSProperties = {
  background: 'transparent',
  border: '0.5px solid var(--border)',
  borderRadius: '5px',
  color: 'var(--accent)',
  cursor: 'pointer',
  fontFamily: 'inherit',
  fontSize: '11px',
  padding: '0.25rem 0.5rem',
  textDecoration: 'none',
  whiteSpace: 'nowrap',
};

const artifactGridColumns = 'minmax(260px, 1.15fr) minmax(300px, 1fr) 190px';

const pathCellStyle: React.CSSProperties = {
  display: 'block',
  width: '100%',
  minWidth: 0,
  background: 'var(--bg-surface)',
  border: '0.5px solid var(--border-subtle)',
  borderRadius: '5px',
  padding: '0.35rem 0.45rem',
  color: 'var(--text-secondary)',
  fontSize: '11px',
  lineHeight: 1.45,
  overflow: 'hidden',
  textOverflow: 'ellipsis',
};

export default function RunArtifactsPanel({ state, onExportSnapshot }: Props) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [preview, setPreview] = useState<PreviewState | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [openGroups, setOpenGroups] = useState<Record<ArtifactGroup, boolean>>({
    'Model Outputs': false,
    'Training Run': false,
    'AutoResearch': false,
    'Finalized Data': false,
    'Data Provenance': false,
    'Debug / Reproduction': false,
  });
  const items = artifactItems(state);
  const bundleHref = resolveApiHref(state.runId ? `/runs/${state.runId}/artifacts.zip` : null);

  const copyValue = (id: string, value?: string | null) => {
    if (!value || !navigator.clipboard) return;
    void navigator.clipboard.writeText(value).then(() => {
      setCopiedId(id);
      window.setTimeout(() => setCopiedId(current => current === id ? null : current), 1500);
    });
  };

  const previewItem = async (item: ArtifactItem) => {
    if (!item.href || !item.previewMode) return;
    setPreviewError(null);
    try {
      const response = await fetch(item.href);
      if (!response.ok) throw new Error(`Preview failed with status ${response.status}.`);
      const raw = await response.text();
      setPreview({
        title: item.label,
        body: formatPreviewText(raw, item.previewMode),
      });
    } catch (error) {
      setPreviewError(error instanceof Error ? error.message : String(error));
    }
  };

  return (
    <div
      style={{
        borderTop: '0.5px solid var(--border)',
        paddingTop: '1rem',
        marginBottom: '1.5rem',
        textAlign: 'left',
        minWidth: 0,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.75rem', marginBottom: '0.75rem', flexWrap: 'wrap' }}>
        <div>
          <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginBottom: '0.2rem' }}>Artifacts</p>
          <p style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
            Download or preview the files produced by this run.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
          <button type="button" onClick={onExportSnapshot} style={actionStyle}>
            Export run snapshot
          </button>
          {bundleHref ? (
            <a href={bundleHref} download={`run-${state.runId ?? 'artifacts'}.zip`} style={actionStyle}>
              Download artifact bundle
            </a>
          ) : null}
        </div>
      </div>

      {previewError ? (
        <p style={{ color: 'var(--danger)', fontSize: '12px', marginBottom: '0.75rem' }}>{previewError}</p>
      ) : null}

      <div style={{ display: 'grid', gap: '1rem' }}>
        {GROUPS.map(group => {
          const groupItems = items.filter(item => item.group === group);
          if (!groupItems.length) return null;
          return (
            <details
              key={group}
              open={openGroups[group]}
              onToggle={event => {
                const isOpen = event.currentTarget.open;
                setOpenGroups(current => current[group] === isOpen ? current : { ...current, [group]: isOpen });
              }}
              aria-label={`${group} artifacts`}
              style={{ minWidth: 0 }}
            >
              <summary
                style={{
                  cursor: 'pointer',
                  fontSize: '12px',
                  color: 'var(--text-primary)',
                  fontWeight: 600,
                  marginBottom: '0.5rem',
                }}
              >
                {group} <span style={{ color: 'var(--text-muted)', fontWeight: 400 }}>({groupItems.length})</span>
              </summary>
              <div style={{ display: 'grid', gap: '0.45rem' }}>
                <div
                  className="artifact-deliverable-header"
                  style={{
                    display: 'grid',
                    gridTemplateColumns: artifactGridColumns,
                    gap: '0.75rem',
                    padding: '0 0.75rem',
                    color: 'var(--text-muted)',
                    fontSize: '10px',
                    letterSpacing: '0.06em',
                    textTransform: 'uppercase',
                  }}
                  aria-hidden="true"
                >
                  <span>Deliverable</span>
                  <span>Path / ref</span>
                  <span style={{ textAlign: 'right' }}>Actions</span>
                </div>
                {groupItems.map(item => (
                  <div
                    key={item.id}
                    className="artifact-deliverable-row"
                    style={{
                      display: 'grid',
                      gridTemplateColumns: artifactGridColumns,
                      gap: '0.75rem',
                      alignItems: 'stretch',
                      background: 'var(--bg-elevated)',
                      border: '0.5px solid var(--border-subtle)',
                      borderRadius: '6px',
                      padding: '0.65rem 0.75rem',
                      minWidth: 0,
                    }}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div style={{ display: 'flex', gap: '0.4rem', alignItems: 'center', flexWrap: 'wrap', marginBottom: '0.15rem' }}>
                        <span style={{ fontSize: '12px', color: 'var(--text-primary)', fontWeight: 500 }}>{item.label}</span>
                        <span style={badgeStyle}>{item.badge}</span>
                      </div>
                      <p style={{ fontSize: '11px', color: 'var(--text-muted)', lineHeight: 1.4 }}>{item.description}</p>
                    </div>
                    <code
                      title={item.copyValue ?? item.localPath ?? item.value}
                      style={{
                        ...pathCellStyle,
                        whiteSpace: item.copyValue ? 'normal' : 'nowrap',
                        overflowWrap: item.copyValue ? 'anywhere' : 'normal',
                        textOverflow: item.copyValue ? 'clip' : 'ellipsis',
                      }}
                    >
                      {item.value}
                    </code>
                    <div className="artifact-actions" style={{ display: 'flex', justifyContent: 'flex-end', alignContent: 'flex-start', gap: '0.4rem', flexWrap: 'wrap', width: '190px', justifySelf: 'end' }}>
                      {item.previewMode && item.href ? (
                        <button type="button" onClick={() => void previewItem(item)} style={actionStyle}>
                          {item.previewMode === 'jsonl' || item.label.toLowerCase().includes('debug') || item.label.toLowerCase().includes('handoff') ? 'Preview sample' : 'Preview'}
                        </button>
                      ) : null}
                      {item.href ? (
                        <a href={item.href} target="_blank" rel="noreferrer" style={actionStyle}>
                          Download
                        </a>
                      ) : null}
                      {item.copyValue ? (
                        <button type="button" onClick={() => copyValue(item.id, item.copyValue)} style={actionStyle}>
                          {copiedId === item.id ? 'Copied' : item.copyLabel ?? 'Copy'}
                        </button>
                      ) : null}
                    </div>
                  </div>
                ))}
              </div>
            </details>
          );
        })}
      </div>

      {preview ? (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`${preview.title} preview`}
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(0,0,0,0.55)',
            zIndex: 100,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '1.5rem',
          }}
          onClick={() => setPreview(null)}
        >
          <div
            style={{
              width: 'min(900px, 100%)',
              maxHeight: '80vh',
              background: 'var(--bg-surface)',
              border: '0.5px solid var(--border)',
              borderRadius: 'var(--radius)',
              padding: '1rem',
              display: 'grid',
              gridTemplateRows: 'auto minmax(0, 1fr)',
              gap: '0.75rem',
            }}
            onClick={event => event.stopPropagation()}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', gap: '1rem', alignItems: 'center' }}>
              <h3 style={{ fontSize: '14px', color: 'var(--text-primary)' }}>{preview.title}</h3>
              <button type="button" onClick={() => setPreview(null)} style={actionStyle}>Close</button>
            </div>
            <pre
              style={{
                margin: 0,
                overflow: 'auto',
                background: 'var(--bg-elevated)',
                border: '0.5px solid var(--border-subtle)',
                borderRadius: '6px',
                padding: '0.75rem',
                color: 'var(--text-secondary)',
                fontSize: '11px',
                lineHeight: 1.5,
                whiteSpace: 'pre-wrap',
                wordBreak: 'break-word',
              }}
            >
              {preview.body}
            </pre>
          </div>
        </div>
      ) : null}
    </div>
  );
}
