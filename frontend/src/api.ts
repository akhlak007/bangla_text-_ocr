const API_BASE = "";

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth() {
  return handleJson<Record<string, unknown>>(await fetch(`${API_BASE}/health`));
}

export async function runOcr(params: {
  file: File;
  mode: "page" | "line";
  fast: boolean;
  preset: string;
  allowCloud: boolean;
  isSensitive: boolean;
  forceCloud: boolean;
  cloudProvider?: string;
  localEngine: "orus" | "bengali_word_ocr";
}) {
  const fd = new FormData();
  fd.append("file", params.file);
  fd.append("mode", params.mode);
  fd.append("fast", String(params.fast));
  fd.append("preset", params.preset);
  fd.append("allow_cloud", String(params.allowCloud));
  fd.append("is_sensitive", String(params.isSensitive));
  fd.append("force_cloud", String(params.forceCloud));
  fd.append("local_engine", params.localEngine);
  if (params.cloudProvider) {
    fd.append("cloud_provider", params.cloudProvider);
  }
  return handleJson<import("./types").OCRResponse>(
    await fetch(`${API_BASE}/ocr`, { method: "POST", body: fd })
  );
}

export async function fetchFeedback(adminToken: string, onlyVerified = false, onlyEligible = false) {
  const q = new URLSearchParams({
    only_verified: String(onlyVerified),
    only_training_eligible: String(onlyEligible),
  });
  return handleJson<{ count: number; items: import("./types").FeedbackItem[] }>(
    await fetch(`${API_BASE}/feedback?${q}`, {
      headers: { "X-Admin-Token": adminToken },
    })
  );
}

export async function submitFeedback(payload: {
  image_sha256: string;
  line_index: number;
  bbox: number[] | null;
  local_prediction: string;
  cloud_prediction: string | null;
  cloud_provider: string | null;
  corrected_text: string;
  source_model: string;
  dataset_license: string;
}) {
  return handleJson<{ ok: boolean; item: import("./types").FeedbackItem }>(
    await fetch(`${API_BASE}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function updateFeedback(
  id: string,
  payload: {
    corrected_text?: string;
    verification_status?: "pending" | "verified" | "rejected";
    consent_given?: boolean;
    training_eligible?: boolean;
    dataset_license?: string;
  },
  adminToken: string
) {
  return handleJson<{ ok: boolean; item: import("./types").FeedbackItem }>(
    await fetch(`${API_BASE}/feedback/${id}`, {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
        "X-Admin-Token": adminToken,
      },
      body: JSON.stringify(payload),
    })
  );
}

export async function fetchProtectedImageUrl(imageSha256: string, adminToken: string) {
  const response = await fetch(`${API_BASE}/images/${imageSha256}.png`, {
    headers: { "X-Admin-Token": adminToken },
  });
  if (!response.ok) {
    throw new Error((await response.text()) || `HTTP ${response.status}`);
  }
  return URL.createObjectURL(await response.blob());
}

export async function fetchDatasets() {
  return handleJson<{
    datasets: import("./types").DatasetRecord[];
    manifest_summary: Record<string, unknown>;
    verified_feedback_count: number;
  }>(await fetch(`${API_BASE}/datasets`));
}

export async function fetchModels() {
  return handleJson<{ models: import("./types").ModelVersion[]; active_orus_weights: string }>(
    await fetch(`${API_BASE}/models`)
  );
}

export async function activateModel(modelId: string, adminToken: string) {
  return handleJson<{ ok: boolean; active_model: import("./types").ModelVersion }>(
    await fetch(`${API_BASE}/models/activate`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Admin-Token": adminToken,
      },
      body: JSON.stringify({ model_id: modelId }),
    })
  );
}

export async function fetchMetrics() {
  return handleJson<{
    runtime: {
      ocr: Record<string, number | null>;
      feedback: Record<string, number | null>;
    };
    baseline_benchmarks: Array<Record<string, string>>;
  }>(await fetch(`${API_BASE}/metrics`));
}

export async function fetchApiUsage() {
  return handleJson<{
    offline_mode: boolean;
    allow_cloud_default: boolean;
    usage: {
      by_provider: Record<
        string,
        {
          live_ok: number;
          cache_hits: number;
          failures: number;
          today_calls: number;
          minute_calls: number;
        }
      >;
      cached_entries: number;
    };
    limits: Record<string, { max_rpm: number; max_rpd: number }>;
    providers: Record<string, Record<string, unknown>>;
  }>(await fetch(`${API_BASE}/api-usage`));
}

export async function toggleOfflineMode(offline: boolean, adminToken: string) {
  return handleJson<{ ok: boolean; offline_mode: boolean }>(
    await fetch(`${API_BASE}/config/offline-mode`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Admin-Token": adminToken,
      },
      body: JSON.stringify({ offline_mode: offline }),
    })
  );
}

export async function fetchTrainingStatus() {
  return handleJson<{ jobs: import("./types").TrainingJob[] }>(
    await fetch(`${API_BASE}/training/status`)
  );
}

export async function startTraining(
  payload: { engine: "orus" | "gradet"; steps: number; lr: number; batch_size: number; dry_run: boolean },
  adminToken: string
) {
  return handleJson<{ ok: boolean; job: import("./types").TrainingJob }>(
    await fetch(`${API_BASE}/training/start`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Admin-Token": adminToken,
      },
      body: JSON.stringify(payload),
    })
  );
}

export async function cancelTraining(jobId: string, adminToken: string) {
  return handleJson<{ ok: boolean; job: import("./types").TrainingJob }>(
    await fetch(`${API_BASE}/training/cancel`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Admin-Token": adminToken,
      },
      body: JSON.stringify({ job_id: jobId }),
    })
  );
}
