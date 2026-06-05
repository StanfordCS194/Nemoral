import { useState } from 'react';
import { inferRun, type RunInferenceResponse } from '../api/runs';
import type { TrainingState } from '../types';
import FinalizedDataPanel from './FinalizedDataPanel';
import RunArtifactsPanel from './RunArtifactsPanel';

interface Props {
  state: TrainingState;
  onReset: () => void;
  onRefresh: () => void | Promise<void>;
}

function confirmStartNewRun(onReset: () => void) {
  const confirmed = window.confirm(
    'This will clear the current dashboard view. You will not be able to return to this run from the UI unless you saved the run id/artifacts. Continue?'
  );
  if (confirmed) onReset();
}

export default function FinalResults({ state, onReset, onRefresh }: Props) {
  const [inferenceInput, setInferenceInput] = useState('');
  const [inferenceResult, setInferenceResult] = useState<RunInferenceResponse | null>(null);
  const [inferenceError, setInferenceError] = useState<string | null>(null);
  const [isInferring, setIsInferring] = useState(false);
  const checkpoints = state.artifacts?.checkpoints ?? {};
  const samplerPath = typeof checkpoints.sampler_path === 'string'
    ? checkpoints.sampler_path
    : null;
  const hasInference = Boolean(state.runId && samplerPath);
  const isDryRunSampler = samplerPath?.startsWith('dry-run://') ?? false;
  const dryRunInferenceMessage = 'Live inference is unavailable for dry-run checkpoints. Run live Tinker training to test the saved sampler.';

  const handleExportSnapshot = () => {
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
    };
    if (state.provenance) {
      Object.assign(snapshot, { provenance: state.provenance });
    }
    const blob = new Blob([JSON.stringify(snapshot, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'run-snapshot.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleRunInference = async () => {
    if (!state.runId || !inferenceInput.trim() || isDryRunSampler) return;
    setIsInferring(true);
    setInferenceError(null);
    try {
      const next = await inferRun(state.runId, {
        text: inferenceInput.trim(),
        maxNewTokens: 8,
        temperature: 0,
      });
      setInferenceResult(next);
    } catch (error) {
      setInferenceError(error instanceof Error ? error.message : String(error));
    } finally {
      try {
        await onRefresh();
      } catch {
        // The inference result/error is still useful even if the log refresh fails.
      }
      setIsInferring(false);
    }
  };

  return (
    <section
      style={{
        background: 'var(--bg-surface)',
        border: '0.5px solid var(--success)',
        borderRadius: 'var(--radius)',
        padding: '1.5rem',
        marginBottom: '1.5rem',
        textAlign: 'center',
      }}
      aria-label="Training complete"
    >
      <div style={{ marginBottom: '1.25rem' }}>
        <span style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: '0.4rem',
          fontSize: '11px',
          fontWeight: 600,
          letterSpacing: '0.1em',
          color: 'var(--success)',
          background: 'var(--success-dim)',
          border: '0.5px solid var(--success)',
          borderRadius: '4px',
          padding: '3px 10px',
          marginBottom: '0.75rem',
        }}>
          ✓ TRAINING COMPLETE
        </span>
        <p style={{ fontSize: '13px', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
          {state.prompt}
        </p>
      </div>

      {state.artifacts && <RunArtifactsPanel state={state} onExportSnapshot={handleExportSnapshot} />}

      <FinalizedDataPanel
        state={state}
        subtitle="Finalized dataset rows. Training uses the train split; validation and test splits are retained for evaluation or inspection."
        collapsed
      />

      {hasInference && (
        <div
          style={{
            borderTop: '0.5px solid var(--border)',
            paddingTop: '1rem',
            marginBottom: '1.5rem',
            textAlign: 'left',
          }}
        >
          <p style={{ fontSize: '11px', color: 'var(--text-muted)', marginBottom: '0.5rem' }}>
            Live Inference
          </p>
          {isDryRunSampler ? (
            <div
              style={{
                background: 'var(--bg-elevated)',
                border: '0.5px solid var(--border)',
                borderRadius: '6px',
                padding: '0.75rem',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '1rem',
                flexWrap: 'wrap',
              }}
            >
              <p style={{ fontSize: '12px', color: 'var(--warning)', margin: 0, lineHeight: 1.5 }}>
                {dryRunInferenceMessage}
              </p>
              <button
                type="button"
                disabled
                style={{
                  padding: '0.45rem 0.75rem',
                  background: 'var(--bg-surface)',
                  border: '0.5px solid var(--border)',
                  borderRadius: '6px',
                  color: 'var(--text-muted)',
                  fontSize: '12px',
                  cursor: 'not-allowed',
                  fontFamily: 'inherit',
                }}
              >
                Unavailable
              </button>
            </div>
          ) : (
            <>
              <textarea
                value={inferenceInput}
                onChange={event => setInferenceInput(event.target.value)}
                placeholder="Paste text here to run it through the trained sampler."
                style={{
                  width: '100%',
                  minHeight: '92px',
                  background: 'var(--bg-elevated)',
                  color: 'var(--text-primary)',
                  border: '0.5px solid var(--border)',
                  borderRadius: '6px',
                  padding: '0.75rem',
                  fontFamily: 'inherit',
                  fontSize: '13px',
                  resize: 'vertical',
                  boxSizing: 'border-box',
                }}
              />
              <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center', marginTop: '0.75rem', marginBottom: '0.75rem' }}>
                <button
                  onClick={() => void handleRunInference()}
                  disabled={isInferring || !inferenceInput.trim()}
                  style={{
                    padding: '0.5rem 1rem',
                    background: isInferring ? 'var(--bg-surface)' : 'var(--accent-dim)',
                    border: '0.5px solid var(--accent)',
                    borderRadius: '6px',
                    color: 'var(--accent)',
                    fontSize: '13px',
                    cursor: isInferring ? 'progress' : 'pointer',
                    fontFamily: 'inherit',
                  }}
                >
                  {isInferring ? 'Running…' : 'Run inference'}
                </button>
                {inferenceResult?.labelSpace?.length ? (
                  <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                    Labels: {inferenceResult.labelSpace.join(', ')}
                  </span>
                ) : null}
              </div>
            </>
          )}
          {inferenceError ? (
            <p style={{ fontSize: '12px', color: 'var(--danger)', marginBottom: '0.75rem' }}>{inferenceError}</p>
          ) : null}
          {inferenceResult ? (
            <div
              style={{
                background: 'var(--bg-elevated)',
                border: '0.5px solid var(--border)',
                borderRadius: '6px',
                padding: '0.75rem',
                display: 'grid',
                gap: '0.5rem',
              }}
            >
              <div style={{ display: 'grid', gridTemplateColumns: '96px 1fr', gap: '0.75rem' }}>
                <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Prediction</span>
                <code style={{ fontSize: '12px', color: 'var(--text-primary)', whiteSpace: 'pre-wrap' }}>
                  {(inferenceResult.predictedLabel ?? inferenceResult.outputText) || '—'}
                </code>
              </div>
            </div>
          ) : null}
        </div>
      )}

      <div style={{ display: 'flex', gap: '0.75rem', justifyContent: 'center', flexWrap: 'wrap' }}>
        <button
          onClick={() => confirmStartNewRun(onReset)}
          style={{
            padding: '0.5rem 1rem',
            background: 'transparent',
            border: '0.5px solid var(--border)',
            borderRadius: '6px',
            color: 'var(--text-secondary)',
            fontSize: '13px',
            cursor: 'pointer',
            fontFamily: 'inherit',
          }}
          aria-label="Start a new training run"
        >
          Start New Run
        </button>
      </div>
    </section>
  );
}
