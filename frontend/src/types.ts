export interface LinePrediction {
  bbox: number[];
  text: string;
  display_text?: string;
  conf: number | null;
  confidence_calibrated: boolean;
  lang: string;
  uncertain: boolean;
  unreadable: boolean;
  uncertainty_reasons: string[];
}

export interface OCRResponse {
  image_sha256: string;
  stored_image_ref?: string;
  mode: string;
  language: string;
  handwritten: string | null;
  handwritten_score: number | null;
  final_text_verbatim: string;
  final_text_normalized: string;
  chosen_source: string;
  human_verified: boolean;
  needs_review: boolean;
  mean_confidence: number | null;
  confidence_calibrated: boolean;
  lines: LinePrediction[];
  uncertain_spans: Array<{
    line_index: number;
    text: string;
    reason: string;
    confidence: number | null;
    cloud_suggestion?: string | null;
    unreadable: boolean;
  }>;
  word_diffs: Array<{
    op: string;
    local: string;
    other: string;
  }>;
  preprocessing: {
    preset: string;
    applied_steps: string[];
    skew_angle_deg: number;
    perspective_corrected: boolean;
    quality: {
      quality_score: number;
      laplacian_variance: number;
      contrast_span_p5_p95: number;
      mean_brightness: number;
      shadow_unevenness: number;
      warnings: string[];
      is_poor_quality: boolean;
    };
    text_regions: number[][];
    segmented_lines: number[][];
    original_shape: number[];
    processed_shape: number[];
  };
  routing: {
    offline_mode: boolean;
    cloud_allowed: boolean;
    is_sensitive: boolean;
    triggers: string[];
    cloud_attempted: boolean;
    cloud_used: string | null;
    cloud_errors: Record<string, string>;
  };
  provenance: {
    local_primary: Record<string, unknown>;
    local_secondary: Record<string, unknown> | null;
    local_secondary_error: string | null;
    cloud: Record<string, { text_verbatim?: string; model_version?: string }>;
  };
  latency_ms: Record<string, number>;
}

export interface FeedbackItem {
  id: string;
  image_sha256: string;
  original_image_path: string;
  cropped_line_path: string | null;
  line_index: number;
  bbox: number[] | null;
  local_prediction: string;
  cloud_prediction: string | null;
  cloud_provider: string | null;
  corrected_text: string;
  source_model: string;
  verification_status: "pending" | "verified" | "rejected";
  dataset_license: string;
  consent_given: boolean;
  training_eligible: boolean;
  created_at: string;
  verified_at: string | null;
}

export interface ModelVersion {
  id: string;
  engine: string;
  version: string;
  path: string;
  base_model: string | null;
  cer_val: number | null;
  wer_val: number | null;
  cer_test: number | null;
  wer_test: number | null;
  latency_ms: number | null;
  is_active: boolean;
  status: string;
  notes: string | null;
  created_at: string;
}

export interface TrainingJob {
  id: string;
  engine: string;
  status: string;
  config: Record<string, unknown>;
  metrics: {
    latest?: {
      step?: number;
      train_loss?: number;
      val_loss?: number;
      val_cer?: number;
      elapsed_sec?: number;
    };
    best_val_cer?: number;
    history?: Array<{
      step: number;
      train_loss: number;
      val_loss?: number;
      val_cer?: number;
    }>;
    losses?: number[];
  } | null;
  checkpoint_path: string | null;
  error_message: string | null;
  started_at: string;
  finished_at: string | null;
}

export interface DatasetRecord {
  name: string;
  source_url: string;
  license: string;
  commercial_allowed: boolean;
  training_eligible: boolean;
  benchmark_only: boolean;
  sample_count: number;
  status: string;
  local_path: string | null;
  notes: string | null;
  updated_at: string;
}
