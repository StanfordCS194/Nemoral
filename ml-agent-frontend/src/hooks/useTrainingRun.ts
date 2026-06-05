import { useCallback, useEffect, useRef, useState } from 'react';
import { approveRun, cancelRun, createRun, getRun, type BackendRunState } from '../api/runs';
import type { PipelineStage, StartTraining, StageStatus, TaskType, TrainingState } from '../types';

function makeInitialState(): TrainingState {
  return {
    status: 'idle',
    stage: -1,
    prompt: '',
    budget: 50,
    taskType: 'classification',
    dataPath: null,
    costSpent: 0,
    metrics: [],
    metricRuns: [],
    iterations: [],
    logs: [],
    stages: [],
    artifacts: null,
    provenance: null,
    costDetails: null,
    trainingProgress: null,
    result: null,
    error: null,
  };
}

function makeStartingState(
  prompt: string,
  budget: number,
  taskType: TaskType,
  dataPath?: string | null
): TrainingState {
  return {
    status: 'running',
    stage: 0,
    prompt,
    budget,
    taskType,
    dataPath: dataPath ?? null,
    costSpent: 0,
    metrics: [],
    metricRuns: [],
    iterations: [],
    logs: [],
    stages: [
      { id: 0, label: 'Manager Init', status: 'in-progress' },
      { id: 1, label: 'Data Discovery', status: 'pending' },
      { id: 2, label: 'Model Selection', status: 'pending' },
      { id: 3, label: 'Training', status: 'pending' },
      { id: 4, label: 'AutoResearch', status: 'pending' },
      { id: 5, label: 'Finalization', status: 'pending' },
    ],
    artifacts: null,
    provenance: null,
    costDetails: null,
    trainingProgress: null,
    result: null,
    error: null,
  };
}

function isTerminalStatus(status: TrainingState['status']) {
  return status === 'complete' || status === 'failed' || status === 'cancelled';
}

function initialRunIdFromLocation(): string | null {
  if (typeof window === 'undefined') return null;
  const params = new URLSearchParams(window.location.search);
  const runId = params.get('run_id') ?? params.get('runId');
  const normalized = runId?.trim();
  return normalized || null;
}

function terminalStageStatus(status: TrainingState['status']): Extract<StageStatus, 'failed' | 'cancelled'> | null {
  if (status === 'failed' || status === 'cancelled') return status;
  return null;
}

function terminalStageIndex(stages: PipelineStage[], stage: number): number {
  if (stages.length === 0) return -1;

  const activeStage = stages.findIndex(item => item.status === 'in-progress');
  if (activeStage >= 0) return activeStage;

  return Math.max(0, Math.min(stage, stages.length - 1));
}

function markTerminalStage(
  stages: PipelineStage[],
  stage: number,
  status: Extract<StageStatus, 'failed' | 'cancelled'>
): PipelineStage[] {
  const activeStage = terminalStageIndex(stages, stage);
  if (activeStage < 0) return stages;

  return stages.map((item, index) => {
    if (index < activeStage) return { ...item, status: 'complete' };
    if (index === activeStage) return { ...item, status };
    return { ...item, status: 'pending' };
  });
}

function withTerminalStages(state: TrainingState): TrainingState {
  const status = terminalStageStatus(state.status);
  if (!status) return state;

  return {
    ...state,
    stages: markTerminalStage(state.stages, state.stage, status),
  };
}

function stateFromBackend(next: BackendRunState): TrainingState {
  return withTerminalStages({
    status: next.status,
    stage: next.stage,
    prompt: next.prompt,
    budget: next.budget,
    taskType: next.taskType,
    dataPath: next.dataPath ?? null,
    costSpent: next.costSpent,
    metrics: next.metrics,
    metricRuns: next.metricRuns ?? [],
    iterations: next.iterations,
    logs: next.logs,
    stages: next.stages,
    artifacts: next.artifacts ?? null,
    provenance: next.provenance ?? null,
    costDetails: next.costDetails ?? null,
    trainingProgress: next.trainingProgress ?? null,
    result: next.result ?? null,
    error: next.error,
    runId: next.run_id,
    dataPreview: next.dataPreview ?? null,
  });
}

export function useTrainingRun() {
  const [state, setState] = useState<TrainingState>(makeInitialState);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const runIdRef = useRef<string | null>(null);
  const initialRunIdRef = useRef<string | null>(initialRunIdFromLocation());
  const pollErrorCount = useRef(0);

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  useEffect(() => stopPolling, [stopPolling]);

  const poll = useCallback(async (runId: string) => {
    const next = await getRun(runId);
    setState(stateFromBackend(next));

    if (isTerminalStatus(next.status)) {
      stopPolling();
    }
    return next;
  }, [stopPolling]);

  const beginPolling = useCallback(async (runId: string) => {
    runIdRef.current = runId;
    const next = await poll(runId);
    pollErrorCount.current = 0;
    if (isTerminalStatus(next.status)) return;

    pollRef.current = setInterval(() => {
      void poll(runId).then(() => {
        pollErrorCount.current = 0;
      }).catch((error: unknown) => {
        pollErrorCount.current += 1;
        // Allow up to 3 consecutive poll failures before giving up (transient network blips)
        if (pollErrorCount.current >= 3) {
          stopPolling();
          setState(prev => ({
            ...withTerminalStages({ ...prev, status: 'failed' }),
            status: 'failed',
            error: error instanceof Error ? error.message : String(error),
          }));
        }
      });
    }, 2000);
  }, [poll, stopPolling]);

  useEffect(() => {
    const initialRunId = initialRunIdRef.current;
    if (!initialRunId) return;
    initialRunIdRef.current = null;
    stopPolling();
    void beginPolling(initialRunId).catch((error: unknown) => {
      setState(prev => ({
        ...withTerminalStages({ ...prev, status: 'failed' }),
        status: 'failed',
        error: error instanceof Error ? error.message : String(error),
        runId: initialRunId,
      }));
    });
  }, [beginPolling, stopPolling]);

  const refresh = useCallback(async () => {
    const runId = runIdRef.current ?? state.runId;
    if (!runId) return;
    const next = await getRun(runId);
    setState(stateFromBackend(next));
  }, [state.runId]);

  const start = useCallback<StartTraining>(async (prompt, budget, taskType, dataPath = null) => {
    const normalizedDataPath = dataPath?.trim() || null;
    stopPolling();
    setState(makeStartingState(prompt, budget, taskType, normalizedDataPath));

    try {
      const created = await createRun({
        prompt,
        budget,
        task_type: taskType,
        data_path: normalizedDataPath,
      });
      setState(prev => ({ ...prev, runId: created.run_id }));
      if (typeof window !== 'undefined') {
        const url = new URL(window.location.href);
        url.searchParams.set('run_id', created.run_id);
        window.history.replaceState(null, '', url);
      }
      await beginPolling(created.run_id);
    } catch (error) {
      setState(prev => ({
        ...withTerminalStages({ ...prev, status: 'failed' }),
        status: 'failed',
        error: error instanceof Error ? error.message : String(error),
      }));
    }
  }, [beginPolling, stopPolling]);

  const reset = useCallback(() => {
    stopPolling();
    runIdRef.current = null;
    if (typeof window !== 'undefined') {
      const url = new URL(window.location.href);
      url.searchParams.delete('run_id');
      url.searchParams.delete('runId');
      window.history.replaceState(null, '', url);
    }
    setState(makeInitialState());
  }, [stopPolling]);

  const cancel = useCallback(async () => {
    const runId = runIdRef.current ?? state.runId;
    if (!runId || isTerminalStatus(state.status)) {
      return;
    }

    setState(prev => ({ ...prev, status: 'cancelling' }));
    try {
      const next = await cancelRun(runId);
      setState(stateFromBackend(next));
      if (isTerminalStatus(next.status)) {
        stopPolling();
      }
    } catch (error) {
      setState(prev => ({
        ...withTerminalStages({ ...prev, status: 'failed' }),
        status: 'failed',
        error: error instanceof Error ? error.message : String(error),
      }));
      stopPolling();
    }
  }, [state.runId, state.status, stopPolling]);

  const approve = useCallback(async () => {
    const runId = runIdRef.current ?? state.runId;
    if (!runId || state.status !== 'awaiting_approval') {
      return;
    }

    try {
      const next = await approveRun(runId);
      setState(stateFromBackend(next));
    } catch (error) {
      setState(prev => ({
        ...withTerminalStages({ ...prev, status: 'failed' }),
        status: 'failed',
        error: error instanceof Error ? error.message : String(error),
      }));
      stopPolling();
    }
  }, [state.runId, state.status, stopPolling]);

  return { state, start, reset, cancel, approve, refresh };
}
