export type ModelState =
  | "IMPORTED"
  | "INSPECTED"
  | "BASELINE_VALIDATED"
  | "ABLITERATED"
  | "COMPRESSED"
  | "RECOVERED"
  | "LEARNING_CANDIDATE"
  | "CONSOLIDATED"
  | "VALIDATED"
  | "EXPORTED"
  | "REJECTED"
  | "ROLLED_BACK";

export interface ModelRecord {
  model_id: string;
  name: string;
  architecture: string;
  source: string;
  parent_model_id: string | null;
  version: number;
  tokenizer: string | null;
  dtype: string;
  parameters: number;
  artifact_bytes: number;
  sha256: string;
  license: string;
  state: ModelState;
  config: Record<string, unknown>;
  metrics: Record<string, Metric>;
  hardware: Record<string, unknown>;
  created_at: string;
  validated: boolean;
}

export interface Metric {
  value: number | null;
  status: "measured" | "estimated" | "not_available";
  unit: string;
  samples: number | null;
  note: string | null;
}

export interface GateCheck {
  name: string;
  status: "PASS" | "FAIL" | "INCONCLUSIVE";
  observed: number | null;
  threshold: number | null;
  message: string;
}

export interface GateReport {
  status: "PASS" | "FAIL" | "INCONCLUSIVE";
  checks: GateCheck[];
  evaluated_at: string;
  notes: string[];
}

export interface EvaluationReport {
  id: string;
  model_id: string;
  suite: string;
  metrics: Record<string, Metric>;
  gate: GateReport | null;
  samples: number;
  seed: number;
  created_at: string;
  notes: string[];
}

export interface Hardware {
  cpu: string;
  physical_cores: number;
  logical_cores: number;
  ram_total_gib: number;
  ram_available_gib: number;
  cuda_available: boolean;
  gpu_name: string | null;
  vram_total_gib: number;
  cuda_version: string | null;
  torch_version: string;
  platform: string;
}

export interface MemoryStats {
  capacity: number;
  size: number;
  verified: number;
  domains: Record<string, number>;
  oldest: string | null;
  newest: string | null;
  anchor_categories: Record<string, number>;
}

export interface Dashboard {
  models: number;
  states: Record<string, number>;
  total_bytes: number;
  average_compression: number | null;
  memory: MemoryStats;
  hardware: Hardware;
  recent_evaluations: {
    model_id: string;
    name: string;
    suite: string;
    created_at: string;
    gate: string | null;
    perplexity: number | null;
  }[];
  jobs: JobRecord[];
  strategies: Strategy[];
  generated_at: string;
}

export interface JobRecord {
  id: string;
  kind: string;
  state: "QUEUED" | "RUNNING" | "SUCCEEDED" | "FAILED" | "CANCELLED";
  progress: number;
  message: string;
  result: Record<string, unknown> | null;
  error: Record<string, unknown> | null;
  created_at: string;
  finished_at: string | null;
}

export interface Strategy {
  name: string;
  target_reduction: number;
  max_rank: number;
  min_rank: number;
  order: number;
  description: string;
}

export interface SensitivityEntry {
  name: string;
  out_features: number;
  in_features: number;
  parameters: number;
  weight_norm: number;
  top_singular_share: number;
  effective_rank: number;
  suggested_rank_99: number;
  activation_rms: number | null;
  score: number;
}

export interface PlanLayer {
  name: string;
  out_features: number;
  in_features: number;
  order: number;
  sensitivity: number;
  rank: number;
  params: number;
  dense_params: number;
  reduction: number;
}

export interface RankPlan {
  budget: number;
  total_params: number;
  dense_params: number;
  reduction: number;
  layers: PlanLayer[];
}

export interface CompressionPlanResponse {
  model_id: string;
  strategy: string;
  sensitivity: SensitivityEntry[];
  plan: RankPlan;
}

export interface ModelInspection {
  architecture: string;
  parameters: number;
  parameter_bytes: number;
  weight_bytes: number;
  dtype: string;
  device: string;
  config: Record<string, number | string | boolean | string[] | null>;
  linear_layers: number;
  linear_layers_detail: {
    name: string;
    in_features: number;
    out_features: number;
    parameters: number;
    has_bias: boolean;
    dtype: string;
  }[];
  tokenizer: string;
  quantized: boolean;
  warnings: string[];
  state: string;
  sha256: string;
}

export interface ArtifactManifest {
  schema_version: string;
  model_id: string;
  parent_model_id: string | null;
  operation: string;
  architecture: string;
  source_hash: string;
  artifact_hash: string;
  parameters_before: number;
  parameters_after: number;
  bytes_before: number;
  bytes_after: number;
  transformations: Record<string, unknown>[];
  evaluation: Record<string, unknown>;
  hardware: Record<string, unknown>;
  dependencies: Record<string, string>;
  seed: number;
  created_at: string;
  quality_gate: string;
  representation: string;
  dtype: string;
  notes: string[];
}

export interface Anchor {
  id: string;
  category: string;
  prompt: string;
  reference: string;
  source: string;
  provenance: string;
  sha256: string;
}

export interface SystemInfo {
  name: string;
  version: string;
  hardware: Hardware;
  device_mode: string;
  dtype: string;
  storage_root: string;
  network_enabled: boolean;
  code_verifier_enabled: boolean;
  profiles: Record<string, Record<string, unknown>>;
  strategies: Strategy[];
  anchor_categories: string[];
  verifiers: string[];
  quantization_modes: string[];
  artifact_formats: string[];
  not_available: string[];
}

export interface GenerationResult {
  text: string;
  prompt: string;
  prompt_tokens: number;
  generated_tokens: number;
  latency_ms: number;
  tokens_per_second: number;
  stops: string;
  model_id: string;
}

export interface AuditEntry {
  ts: string;
  action: string;
  subject: string;
  outcome: string;
  detail: Record<string, unknown>;
}
