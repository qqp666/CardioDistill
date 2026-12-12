export type SuperclassCode = "NORM" | "MI" | "STTC" | "CD" | "HYP";

export type NoiseType = "none" | "baseline_wander" | "emg" | "powerline_50hz" | "combined";

export type WorkspaceTab = "monitor" | "distill" | "noise";

export type EngineMode = "onnx" | "backend";

export type ProbMap = Record<SuperclassCode, number>;

export interface OfflineDemoCase {
  case_id: string;
  ecg_id: number | null;
  title: string;
  age: number | null;
  sex: string;
  ground_truth: SuperclassCode[];
  scp_codes: Record<string, number>;
  sampling_rate_hz: number;
  lead_names: string[];
  signals_12lead: number[][];
  teacher_12l_probs?: ProbMap;
}

export interface CaseSummary {
  case_id: string;
  ecg_id: number | null;
  title: string;
  age: number | null;
  sex: string;
  ground_truth: SuperclassCode[];
  primary_class: SuperclassCode;
  primary_label_cn: string;
  scp_codes: Record<string, number>;
  sampling_rate_hz: number;
  lead_names: string[];
}

export interface SignalMetrics {
  r_peaks: number[];
  heart_rate_bpm: number;
  rr_mean_ms: number;
  sdnn_ms: number;
  rmssd_ms: number;
  signal_quality: "good" | "moderate" | "poor";
  estimated_snr_db: number;
}

export interface AnalyzeResponse {
  case_meta: {
    case_id: string;
    ecg_id: number | null;
    title: string;
    age: number | null;
    sex: string;
    ground_truth: SuperclassCode[];
    primary_class: SuperclassCode;
    primary_label_cn: string;
    scp_codes: Record<string, number>;
    is_custom: boolean;
  };
  noise_type: NoiseType;
  snr_db: number | null;
  lead1_clean: number[];
  lead1_noisy: number[];
  leads_12: Record<string, number[]> | null;
  probabilities: {
    baseline_1l: ProbMap;
    baseline_1l_clean: ProbMap;
    cardiodistill_1l: ProbMap;
    cardiodistill_1l_clean: ProbMap;
    teacher_12l: ProbMap | null;
  };
  stability: {
    baseline_keep_pct: number;
    cardiodistill_keep_pct: number;
    baseline_l1_drift: number;
    cardiodistill_l1_drift: number;
  };
  focus_class: SuperclassCode;
  gradcam_1d: number[];
  signal_metrics: SignalMetrics;
  latency_ms: {
    student_kd_ms: number;
    total_pipeline_ms: number;
    device: string;
  };
  disclaimer: string;
}

export interface AnalyzeRequestPayload {
  case_id?: string;
  signal_1lead?: number[];
  signals_12lead?: number[][];
  noise_type: NoiseType;
  snr_db: number | null;
  focus_class: SuperclassCode | null;
  seed?: number;
  custom_label?: string;
  sampling_rate_hz?: number;
  start_sec?: number;
}

export const CLASS_META: { key: SuperclassCode; label: string }[] = [
  { key: "NORM", label: "正常心电图 (NORM)" },
  { key: "MI", label: "心肌梗死 (MI)" },
  { key: "STTC", label: "ST/T 改变 (STTC)" },
  { key: "CD", label: "传导障碍 (CD)" },
  { key: "HYP", label: "心室肥厚 (HYP)" },
];

export const CASE_THEME: Record<
  SuperclassCode,
  { color: string; glow: string; ambA: string; ambB: string }
> = {
  NORM: {
    color: "#28cd41",
    glow: "rgba(40, 205, 65, 0.34)",
    ambA: "rgba(40, 205, 65, 0.11)",
    ambB: "rgba(0, 113, 227, 0.08)",
  },
  MI: {
    color: "#ff2d55",
    glow: "rgba(255, 45, 85, 0.38)",
    ambA: "rgba(255, 45, 85, 0.12)",
    ambB: "rgba(255, 159, 10, 0.08)",
  },
  STTC: {
    color: "#ff9f0a",
    glow: "rgba(255, 159, 10, 0.38)",
    ambA: "rgba(255, 159, 10, 0.12)",
    ambB: "rgba(255, 45, 85, 0.08)",
  },
  CD: {
    color: "#0071e3",
    glow: "rgba(0, 113, 227, 0.36)",
    ambA: "rgba(0, 113, 227, 0.12)",
    ambB: "rgba(88, 86, 214, 0.08)",
  },
  HYP: {
    color: "#5856d6",
    glow: "rgba(88, 86, 214, 0.36)",
    ambA: "rgba(88, 86, 214, 0.12)",
    ambB: "rgba(0, 113, 227, 0.08)",
  },
};
