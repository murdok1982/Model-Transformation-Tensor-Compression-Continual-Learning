import type {
  Anchor,
  ArtifactManifest,
  AuditEntry,
  CompressionPlanResponse,
  Dashboard,
  EvaluationReport,
  GenerationResult,
  JobRecord,
  MemoryStats,
  ModelInspection,
  ModelRecord,
  SystemInfo,
} from "./types";

const BASE = import.meta.env.VITE_API_URL ?? "";
const TOKEN_KEY = "forge_api_token";

export class ApiError extends Error {
  code: string;
  status: number;
  hint?: string;
  fields?: { loc: string; message: string }[];

  constructor(status: number, payload: unknown) {
    const body = payload as { error?: { code?: string; message?: string; hint?: string; fields?: { loc: string; message: string }[] } };
    const error = body?.error;
    super(error?.message ?? `Request failed with status ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.code = error?.code ?? "REQUEST_FAILED";
    this.hint = error?.hint;
    this.fields = error?.fields;
  }
}

export function getToken(): string {
  return localStorage.getItem(TOKEN_KEY) ?? "";
}

export function setToken(value: string): void {
  if (value.trim()) localStorage.setItem(TOKEN_KEY, value.trim());
  else localStorage.removeItem(TOKEN_KEY);
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(options.headers as Record<string, string> | undefined),
  };
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`, { ...options, headers });
  } catch {
    throw new ApiError(0, {
      error: {
        code: "API_OFFLINE",
        message: "The local API is not reachable.",
        hint: "Start it with: forge serve",
      },
    });
  }
  if (!response.ok) {
    let payload: unknown = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    throw new ApiError(response.status, payload);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  health: () => request<{ status: string; version: string }>("/api/health"),
  system: () => request<SystemInfo>("/api/system"),
  dashboard: () => request<Dashboard>("/api/dashboard"),
  settings: () => request<Record<string, unknown>>("/api/settings"),
  audit: (limit = 30) => request<AuditEntry[]>(`/api/audit?limit=${limit}`),

  models: () => request<ModelRecord[]>("/api/models"),
  importModel: (path: string, name?: string, copyFiles = true) =>
    request<ModelRecord>("/api/models/import", {
      method: "POST",
      body: JSON.stringify({ path, name: name || null, copy_files: copyFiles }),
    }),
  model: (id: string) => request<ModelRecord>(`/api/models/${id}`),
  inspect: (id: string) => request<ModelInspection>(`/api/models/${id}/inspect`),
  deleteModel: (id: string) =>
    request<{ deleted: string }>(`/api/models/${id}`, {
      method: "DELETE",
      body: JSON.stringify({ confirm: true }),
    }),
  evaluations: (id: string) => request<EvaluationReport[]>(`/api/models/${id}/evaluations`),
  transformations: (id: string) =>
    request<Record<string, unknown>[]>(`/api/models/${id}/transformations`),
  checkpoints: (id: string) => request<Record<string, unknown>[]>(`/api/models/${id}/checkpoints`),

  evaluate: (modelId: string, referenceId?: string, quick = true) =>
    request<EvaluationReport>("/api/evaluation/run", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, reference_id: referenceId || null, quick }),
    }),

  analyzeAblation: (modelId: string, profile: string) =>
    request<{ model_id: string; analysis: Record<string, unknown>; method: Record<string, string> }>(
      "/api/ablation/analyze",
      { method: "POST", body: JSON.stringify({ model_id: modelId, profile }) },
    ),
  runAblation: (modelId: string, profile: string, background = false) =>
    request<Record<string, unknown>>("/api/ablation/run", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, profile, background }),
    }),
  ablationProfiles: () => request<Record<string, Record<string, unknown>>>("/api/ablation/profiles"),

  sensitivity: (modelId: string) =>
    request<{ model_id: string; layers: CompressionPlanResponse["sensitivity"]; selected: number }>(
      `/api/compression/sensitivity/${modelId}`,
    ),
  compressionPlan: (modelId: string, strategy: string) =>
    request<CompressionPlanResponse>("/api/compression/plan", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, strategy }),
    }),
  runCompression: (modelId: string, strategy: string, maxRank?: number, quantization = "none") =>
    request<Record<string, unknown>>("/api/compression/run", {
      method: "POST",
      body: JSON.stringify({
        model_id: modelId,
        strategy,
        max_rank: maxRank ?? null,
        quantization,
      }),
    }),

  memory: () => request<MemoryStats>("/api/continual/memory"),
  anchors: () => request<Anchor[]>("/api/continual/anchors"),
  addExperience: (taskPrompt: string, candidate: string, domain: string) =>
    request<Record<string, unknown>>("/api/continual/experience", {
      method: "POST",
      body: JSON.stringify({
        task: { prompt: taskPrompt },
        candidate,
        reward: 1,
        domain,
      }),
    }),
  wake: (modelId: string, groupSize = 4) =>
    request<Record<string, unknown>>("/api/continual/wake", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, group_size: groupSize, max_new_tokens: 12 }),
    }),
  sleep: (modelId: string, rank = 4, steps = 12) =>
    request<Record<string, unknown>>("/api/continual/sleep", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, rank, max_steps: steps }),
    }),
  fisher: (modelId: string) =>
    request<Record<string, unknown>>("/api/continual/fisher", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, rank: 4 }),
    }),
  rollback: (modelId: string) =>
    request<Record<string, unknown>>("/api/continual/rollback", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId }),
    }),

  artifacts: () => request<ArtifactManifest[]>("/api/artifacts"),
  exportModel: (modelId: string, representation = "auto", quantization = "none") =>
    request<Record<string, unknown>>("/api/artifacts/export", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, representation, quantization }),
    }),
  verifyArtifact: (artifactId: string) =>
    request<Record<string, unknown>>(`/api/artifacts/${artifactId}/verify`),

  generate: (modelId: string, prompt: string, maxNewTokens = 48, temperature = 0) =>
    request<GenerationResult>("/api/inference/generate", {
      method: "POST",
      body: JSON.stringify({
        model_id: modelId,
        prompt,
        max_new_tokens: maxNewTokens,
        temperature,
      }),
    }),

  jobs: () => request<JobRecord[]>("/api/jobs"),
  job: (id: string) => request<JobRecord>(`/api/jobs/${id}`),
  pipelineStages: () => request<Record<string, { label: string; description: string }>>("/api/pipeline/stages"),
  runPipeline: (modelId: string, stages: { name: string; config: Record<string, unknown> }[]) =>
    request<{ job_id: string }>("/api/pipeline/run", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, stages }),
    }),
};

export async function streamGeneration(
  modelId: string,
  prompt: string,
  maxNewTokens: number,
  onChunk: (delta: string, tokens: number, elapsedMs: number) => void,
): Promise<void> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const response = await fetch(`${BASE}/api/inference/stream`, {
    method: "POST",
    headers,
    body: JSON.stringify({ model_id: modelId, prompt, max_new_tokens: maxNewTokens }),
  });
  if (!response.ok || !response.body) {
    throw new ApiError(response.status, { error: { code: "STREAM_FAILED", message: "Streaming failed." } });
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split("\n\n");
    buffer = events.pop() ?? "";
    for (const event of events) {
      const line = event.replace(/^data:\s*/, "");
      if (!line) continue;
      const payload = JSON.parse(line) as {
        delta?: string;
        tokens?: number;
        elapsed_ms?: number;
        done?: boolean;
        error?: string;
      };
      if (payload.error) throw new Error(payload.error);
      if (payload.delta) onChunk(payload.delta, payload.tokens ?? 0, payload.elapsed_ms ?? 0);
    }
  }
}
