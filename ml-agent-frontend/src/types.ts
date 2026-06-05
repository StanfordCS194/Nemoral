export type StageStatus = 'pending' | 'in-progress' | 'complete' | 'failed' | 'cancelled';
export type TaskType = 'classification' | 'regression' | 'fine-tuning';
export type LogType = 'default' | 'success' | 'warning' | 'error';
export type IterationStatus = 'KEPT' | 'REVERTED' | 'PENDING';
export type RunStatus = 'idle' | 'running' | 'awaiting_approval' | 'cancelling' | 'cancelled' | 'complete' | 'failed';
export type SkillLevel = 'beginner' | 'intermediate' | 'expert';

export interface SearchCoord {
  lr: number;
  loraRank: number;
}

export interface ModelPlan {
  baseModel: string;
  approach: 'fine-tune-lora' | 'pretrain' | 'full-finetune';
  estimatedCost: number;
  reasoning: string[];
  hyperparams: Record<string, string | number | boolean | null>;
}

export interface DataPreview {
  source: 'huggingface' | 'scraped' | 'synthetic';
  datasetName: string;
  totalSamples: number;
  splits: {
    train: number;
    val: number;
    test: number;
  };
  columns: string[];
  samples: Record<string, unknown>[];
  classDistribution?: Record<string, number> | null;
  reasoning: string[];
  syntheticDetails?: {
    diversityScore: number;
    validationsPassed: number;
    validationsTotal: number;
    generationPrompt: string;
  } | null;
}

export type StartTraining = (
  prompt: string,
  budget: number,
  taskType: TaskType,
  dataPath?: string | null
) => void | Promise<void>;

export interface PipelineStage {
  id: number;
  label: string;
  status: StageStatus;
}

export interface MetricPoint {
  loss: number;
  accuracy: number;
  primaryMetric?: number | null;
  primaryMetricLabel?: string | null;
  iteration: number;
}

export interface MetricRun {
  id: string;
  label: string;
  runId?: string | null;
  runIndex: number;
  kind: 'baseline' | 'candidate' | 'training';
  status?: string | null;
  experiment?: string | null;
  reason?: string | null;
  diff?: string | null;
  costUsd?: number | null;
  costUnavailableReason?: string | null;
  runtimeSeconds?: number | null;
  maxSteps?: number | null;
  completedSteps?: number | null;
  modelName?: string | null;
  finalLoss?: number | null;
  finalPrimaryMetric?: number | null;
  bestValidationScore?: number | null;
  bestStep?: number | null;
  primaryMetricLabel?: string | null;
  artifactPath?: string | null;
  initialCheckpointPath?: string | null;
  bestCheckpointPath?: string | null;
  bestSamplerPath?: string | null;
  samplerPath?: string | null;
  statePath?: string | null;
  metrics: MetricPoint[];
}

export interface Iteration {
  id: string;
  experiment: string;
  diff?: string;
  loss: number;
  f1: number;
  primaryMetric?: number | null;
  primaryMetricLabel?: string | null;
  status: IterationStatus;
  searchCoord?: SearchCoord | null;
}

export interface LogEntry {
  time: string;
  timestamp?: string | null;
  component: string;
  message: string;
  type: LogType;
}

export interface ArtifactFile {
  name: string;
  label: string;
  path?: string | null;
  exists: boolean;
  sizeBytes?: number | null;
  contentType: string;
  downloadPath?: string | null;
}

export interface RunArtifacts {
  modelPath?: string | null;
  checkpoints: Record<string, unknown>;
  metadata?: Record<string, unknown>;
  metrics?: Record<string, unknown> | null;
  sample?: Record<string, unknown> | null;
  files: ArtifactFile[];
}

export interface RunProvenance {
  spendMode: string;
  trainingBackend?: string | null;
  dataMode?: string | null;
  modeCFallback?: string | null;
  budgetPreflightSkipped: boolean;
  budgetSkipReason?: string | null;
  liveServices: string[];
  evidence: string[];
}

export interface CostDetails {
  reportedUsd: number;
  liveTokenEstimatedUsd?: number | null;
  accountedEstimatedUsd?: number | null;
  unavailableReason?: string | null;
  mode: 'live_token_estimate' | 'accounted_estimate' | 'reported';
}

export interface TrainingProgress {
  currentStep: number;
  maxSteps?: number | null;
  percentComplete?: number | null;
  latestLoss?: number | null;
  latestPrimaryMetric?: number | null;
  latestPrimaryMetricLabel?: string | null;
  lastUpdateTime?: string | null;
  metricWindowCount: number;
  metricTotalCount: number;
}

export interface TrainingState {
  status: RunStatus;
  stage: number;
  prompt: string;
  budget: number;
  taskType: TaskType;
  dataPath?: string | null;
  costSpent: number;
  metrics: MetricPoint[];
  metricRuns?: MetricRun[];
  iterations: Iteration[];
  logs: LogEntry[];
  stages: PipelineStage[];
  artifacts?: RunArtifacts | null;
  provenance?: RunProvenance | null;
  costDetails?: CostDetails | null;
  trainingProgress?: TrainingProgress | null;
  result?: Record<string, unknown> | null;
  error?: string | null;
  runId?: string;
  dataPreview?: DataPreviewInfo | null;
}

export interface DataPreviewInfo {
  mode: string;
  record_count: number;
  sample_records: Record<string, unknown>[];
  schema_info: Record<string, unknown>;
  source_summary: string;
}
