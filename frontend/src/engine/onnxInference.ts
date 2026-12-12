import * as ort from "onnxruntime-web/wasm";
import type {
  AnalyzeRequestPayload,
  AnalyzeResponse,
  CaseSummary,
  OfflineDemoCase,
  ProbMap,
  SuperclassCode,
} from "../types";
import { extractWindow10s, LEAD_NAMES, SUPERCLASSES } from "./ecgParser";
import { injectWearableNoise } from "./noise";
import { analyzeEcgSignal } from "./signalMetrics";

const BASE = import.meta.env.BASE_URL || "./";

const CLASS_LABEL_SHORT_CN: Record<SuperclassCode, string> = {
  NORM: "正常窦性",
  MI: "心肌梗死",
  STTC: "ST/T 改变",
  CD: "传导障碍",
  HYP: "心室肥厚",
};

const DISCLAIMER_OFFLINE = "浏览器本地 ONNX 离线推理 · 数据全程保留在本地设备，输出仅作教学科研演示，不构成临床诊断";

interface ModelMeta {
  superclasses: SuperclassCode[];
  input_length: number;
  sampling_rate_hz: number;
  cardiodistill_params: number;
  baseline_params: number;
  cardiodistill_classifier_weight: number[][];
}

interface OfflineBundle {
  kdSession: ort.InferenceSession;
  baseSession: ort.InferenceSession;
  meta: ModelMeta;
  cases: OfflineDemoCase[];
  caseById: Map<string, OfflineDemoCase>;
}

let bundlePromise: Promise<OfflineBundle> | null = null;
let casesOnlyPromise: Promise<OfflineDemoCase[]> | null = null;
let sessionQueue: Promise<unknown> = Promise.resolve();

function enqueueSessionTask<T>(fn: () => Promise<T>): Promise<T> {
  const next = sessionQueue.then(fn, fn);
  sessionQueue = next.then(
    () => undefined,
    () => undefined
  );
  return next;
}

function resolvePublicUrl(relPath: string): string {
  const normalizedBase = BASE.replace(/\/?$/, "/");
  const joined = `${normalizedBase}${relPath.replace(/^\/+/, "")}`;
  if (typeof document !== "undefined") {
    return new URL(joined, document.baseURI).href;
  }
  return joined;
}

function configureOrtEnv(): void {
  ort.env.wasm.wasmPaths = resolvePublicUrl("ort/");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
}

async function fetchDemoCasesJson(): Promise<OfflineDemoCase[]> {
  if (!casesOnlyPromise) {
    casesOnlyPromise = fetch(`${BASE.replace(/\/?$/, "/")}demo_cases.json`).then(async (res) => {
      if (!res.ok) throw new Error(`加载离线示例病例失败 (${res.status})`);
      const payload = (await res.json()) as { cases?: OfflineDemoCase[] };
      return payload.cases ?? [];
    });
  }
  return casesOnlyPromise;
}

export async function loadOfflineBundle(): Promise<OfflineBundle> {
  if (!bundlePromise) {
    bundlePromise = (async () => {
      configureOrtEnv();
      const root = BASE.replace(/\/?$/, "/");
      const [metaRes, cases, kdBytes, baseBytes] = await Promise.all([
        fetch(`${root}models/model_meta.json`),
        fetchDemoCasesJson(),
        fetch(`${root}models/student_1l_cardiodistill.onnx`).then((r) => {
          if (!r.ok) throw new Error(`下载 CardioDistill ONNX 模型失败 (${r.status})`);
          return r.arrayBuffer();
        }),
        fetch(`${root}models/student_1l_baseline.onnx`).then((r) => {
          if (!r.ok) throw new Error(`下载 Baseline ONNX 模型失败 (${r.status})`);
          return r.arrayBuffer();
        }),
      ]);
      if (!metaRes.ok) {
        throw new Error(`加载模型元信息失败 (${metaRes.status})`);
      }
      const meta = (await metaRes.json()) as ModelMeta;
      const opts: ort.InferenceSession.SessionOptions = {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      };
      const [kdSession, baseSession] = await Promise.all([
        ort.InferenceSession.create(kdBytes, opts),
        ort.InferenceSession.create(baseBytes, opts),
      ]);
      const caseById = new Map<string, OfflineDemoCase>();
      for (const c of cases) caseById.set(c.case_id, c);
      return { kdSession, baseSession, meta, cases, caseById };
    })().catch((err) => {
      bundlePromise = null;
      throw err;
    });
  }
  return bundlePromise;
}

export function normalizeEcg(signal: number[], clipStd = 10.0, eps = 1e-6): Float32Array {
  const n = signal.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += signal[i];
  mean /= n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = signal[i] - mean;
    varSum += d * d;
  }
  const denom = Math.max(Math.sqrt(varSum / n), eps);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = (signal[i] - mean) / denom;
    out[i] = Math.max(-clipStd, Math.min(clipStd, v));
  }
  return out;
}

function logitsToProbMap(logits: ArrayLike<number>): ProbMap {
  const probs: Partial<ProbMap> = {};
  for (let i = 0; i < SUPERCLASSES.length; i++) {
    const p = 1 / (1 + Math.exp(-Number(logits[i] ?? 0)));
    probs[SUPERCLASSES[i]] = Math.round(p * 10000) / 10000;
  }
  return probs as ProbMap;
}

export function computeGradCam1DPlusPlus(
  stage4Data: Float32Array,
  channels: number,
  timeSteps: number,
  classifierWeight: number[][],
  classIdx: number,
  targetLen = 1000
): number[] {
  const wRow = classifierWeight[classIdx];
  const cam = new Float64Array(timeSteps);
  const grad = new Float64Array(timeSteps);

  for (let k = 0; k < channels; k++) {
    const offset = k * timeSteps;
    let bestT = 0;
    let bestVal = stage4Data[offset];
    for (let t = 1; t < timeSteps; t++) {
      const v = stage4Data[offset + t];
      if (v > bestVal) {
        bestVal = v;
        bestT = t;
      }
    }

    const wAvg = wRow[k] / timeSteps;
    const wMax = wRow[channels + k];
    let actGrad3Sum = 0;
    for (let t = 0; t < timeSteps; t++) {
      const g = wAvg + (t === bestT ? wMax : 0);
      grad[t] = g;
      actGrad3Sum += stage4Data[offset + t] * g * g * g;
    }

    let weightK = 0;
    for (let t = 0; t < timeSteps; t++) {
      const g = grad[t];
      if (g > 0) {
        const g2 = g * g;
        const alpha = g2 / (2.0 * g2 + actGrad3Sum + 1e-8);
        weightK += alpha * g;
      }
    }

    for (let t = 0; t < timeSteps; t++) {
      cam[t] += weightK * stage4Data[offset + t];
    }
  }

  for (let t = 0; t < timeSteps; t++) {
    if (cam[t] < 0) cam[t] = 0;
  }

  const out = new Array<number>(targetLen);
  const scale = timeSteps / targetLen;
  let maxVal = 0;
  for (let i = 0; i < targetLen; i++) {
    const rx = (i + 0.5) * scale - 0.5;
    let val = 0;
    if (rx <= 0) {
      val = cam[0];
    } else if (rx >= timeSteps - 1) {
      val = cam[timeSteps - 1];
    } else {
      const i0 = Math.floor(rx);
      const frac = rx - i0;
      val = (1 - frac) * cam[i0] + frac * cam[i0 + 1];
    }
    if (!Number.isFinite(val)) val = 0;
    out[i] = val;
    if (val > maxVal) maxVal = val;
  }

  if (maxVal > 1e-8) {
    for (let i = 0; i < targetLen; i++) {
      out[i] = Math.round((Math.min(1, Math.max(0, out[i] / maxVal))) * 10000) / 10000;
    }
  } else {
    out.fill(0);
  }
  return out;
}

async function runSingleModel(
  session: ort.InferenceSession,
  input1d: Float32Array
): Promise<{ probs: ProbMap; stage4: Float32Array; dims: readonly number[]; elapsedMs: number }> {
  return enqueueSessionTask(async () => {
    const tensor = new ort.Tensor("float32", input1d, [1, 1, input1d.length]);
    const t0 = performance.now();
    const results = await session.run({ ecg: tensor });
    const elapsedMs = performance.now() - t0;
    const logits = results.logits.data as Float32Array;
    const stage4 = results.stage4_map.data as Float32Array;
    const dims = results.stage4_map.dims;
    return {
      probs: logitsToProbMap(logits),
      stage4: new Float32Array(stage4),
      dims,
      elapsedMs,
    };
  });
}

export async function fetchCasesOffline(): Promise<{ cases: CaseSummary[]; disclaimer: string }> {
  const cases = await fetchDemoCasesJson();
  const summaries: CaseSummary[] = cases.map((c) => {
    const gt = c.ground_truth ?? [];
    const primary: SuperclassCode = gt[0] ?? "NORM";
    return {
      case_id: c.case_id,
      ecg_id: c.ecg_id,
      title: c.title,
      age: c.age,
      sex: c.sex || "未知",
      ground_truth: gt,
      primary_class: primary,
      primary_label_cn: CLASS_LABEL_SHORT_CN[primary] || primary,
      scp_codes: c.scp_codes || {},
      sampling_rate_hz: c.sampling_rate_hz || 100,
      lead_names: c.lead_names || [...LEAD_NAMES],
    };
  });
  return { cases: summaries, disclaimer: DISCLAIMER_OFFLINE };
}

export async function analyzeOffline(payload: AnalyzeRequestPayload): Promise<AnalyzeResponse> {
  const bundle = await loadOfflineBundle();
  const tStart = performance.now();

  let norm12: Float32Array[] | null = null;
  let lead1CleanArr: Float32Array;
  let teacherProbs: ProbMap | null = null;
  let caseMeta: AnalyzeResponse["case_meta"];

  if (payload.case_id) {
    const c = bundle.caseById.get(payload.case_id);
    if (!c) {
      throw new Error(`未找到示例病例 ${payload.case_id}`);
    }
    norm12 = c.signals_12lead.map((ch) => normalizeEcg(ch));
    lead1CleanArr = norm12[0];
    teacherProbs = c.teacher_12l_probs ?? null;
    const gt = c.ground_truth ?? [];
    const primary: SuperclassCode = gt[0] ?? "NORM";
    caseMeta = {
      case_id: c.case_id,
      ecg_id: c.ecg_id,
      title: c.title,
      age: c.age,
      sex: c.sex || "未知",
      ground_truth: gt,
      primary_class: primary,
      primary_label_cn: CLASS_LABEL_SHORT_CN[primary] || primary,
      scp_codes: c.scp_codes || {},
      is_custom: false,
    };
  } else if (payload.signals_12lead && payload.signals_12lead.length === 12) {
    const effFs = payload.sampling_rate_hz && payload.sampling_rate_hz > 0 ? payload.sampling_rate_hz : 100;
    const startSec = payload.start_sec ?? 0;
    norm12 = payload.signals_12lead.map((ch) => normalizeEcg(extractWindow10s(ch, effFs, startSec, 100, 1000)));
    lead1CleanArr = norm12[0];
    caseMeta = {
      case_id: "CUSTOM-12L",
      ecg_id: null,
      title: payload.custom_label || "自定义 12 导联波形",
      age: null,
      sex: "未知",
      ground_truth: [],
      primary_class: "NORM",
      primary_label_cn: "自定义上传",
      scp_codes: {},
      is_custom: true,
    };
  } else if (payload.signal_1lead && payload.signal_1lead.length >= 200) {
    const effFs = payload.sampling_rate_hz && payload.sampling_rate_hz > 0 ? payload.sampling_rate_hz : 100;
    const startSec = payload.start_sec ?? 0;
    const win = extractWindow10s(payload.signal_1lead, effFs, startSec, 100, 1000);
    lead1CleanArr = normalizeEcg(win);
    caseMeta = {
      case_id: "CUSTOM-1L",
      ecg_id: null,
      title: payload.custom_label || "自定义单导联波形",
      age: null,
      sex: "未知",
      ground_truth: [],
      primary_class: "NORM",
      primary_label_cn: "自定义上传",
      scp_codes: {},
      is_custom: true,
    };
  } else {
    throw new Error("请提供示例病例 ID 或不少于 200 个采样点的自定义波形。");
  }

  const lead1CleanNum = Array.from(lead1CleanArr);
  const isNoisy = payload.noise_type !== "none" && payload.snr_db !== null;
  const lead1NoisyNum = isNoisy
    ? injectWearableNoise(lead1CleanNum, payload.noise_type, payload.snr_db, 100, payload.seed ?? 42)
    : [...lead1CleanNum];
  const lead1NoisyNorm = isNoisy ? normalizeEcg(lead1NoisyNum) : lead1CleanArr;

  const cleanBase = await runSingleModel(bundle.baseSession, lead1CleanArr);
  const cleanKd = await runSingleModel(bundle.kdSession, lead1CleanArr);

  let noisyBase = cleanBase;
  let noisyKd = cleanKd;
  if (isNoisy) {
    noisyBase = await runSingleModel(bundle.baseSession, lead1NoisyNorm);
    noisyKd = await runSingleModel(bundle.kdSession, lead1NoisyNorm);
  }

  let focusCls: SuperclassCode | null = payload.focus_class;
  if (!focusCls) {
    if (caseMeta.ground_truth.length > 0) {
      focusCls = caseMeta.ground_truth[0];
    } else {
      let bestCls: SuperclassCode = "NORM";
      let bestProb = -1;
      for (const cls of SUPERCLASSES) {
        if (noisyKd.probs[cls] > bestProb) {
          bestProb = noisyKd.probs[cls];
          bestCls = cls;
        }
      }
      focusCls = bestCls;
    }
  }

  if (caseMeta.is_custom && caseMeta.ground_truth.length === 0) {
    caseMeta.primary_class = focusCls;
  }

  const focusIdx = SUPERCLASSES.indexOf(focusCls);
  const chCount = Number(noisyKd.dims[1] ?? 256);
  const tSteps = Number(noisyKd.dims[2] ?? 125);
  const gradcam1d = computeGradCam1DPlusPlus(
    noisyKd.stage4,
    chCount,
    tSteps,
    bundle.meta.cardiodistill_classifier_weight,
    focusIdx,
    1000
  );

  const sigMetrics = analyzeEcgSignal(lead1NoisyNum, 100);

  let baseDrift = 0;
  let kdDrift = 0;
  if (isNoisy) {
    for (const cls of SUPERCLASSES) {
      baseDrift += Math.abs(noisyBase.probs[cls] - cleanBase.probs[cls]);
      kdDrift += Math.abs(noisyKd.probs[cls] - cleanKd.probs[cls]);
    }
    baseDrift /= SUPERCLASSES.length;
    kdDrift /= SUPERCLASSES.length;
  }
  const baseKeep = isNoisy ? Math.round(Math.max(0, 100 * (1 - baseDrift * 2.5)) * 10) / 10 : 100;
  const kdKeep = isNoisy ? Math.round(Math.max(0, 100 * (1 - kdDrift * 2.5)) * 10) / 10 : 100;

  let leads12Dict: Record<string, number[]> | null = null;
  if (norm12) {
    leads12Dict = {};
    LEAD_NAMES.forEach((name, idx) => {
      leads12Dict![name] = Array.from(norm12![idx], (v) => Math.round(v * 10000) / 10000);
    });
  }

  const totalMs = performance.now() - tStart;

  return {
    case_meta: caseMeta,
    noise_type: payload.noise_type,
    snr_db: isNoisy ? payload.snr_db : null,
    lead1_clean: lead1CleanNum.map((v) => Math.round(v * 10000) / 10000),
    lead1_noisy: lead1NoisyNum.map((v) => Math.round(v * 10000) / 10000),
    leads_12: leads12Dict,
    probabilities: {
      baseline_1l: noisyBase.probs,
      baseline_1l_clean: cleanBase.probs,
      cardiodistill_1l: noisyKd.probs,
      cardiodistill_1l_clean: cleanKd.probs,
      teacher_12l: teacherProbs,
    },
    stability: {
      baseline_keep_pct: baseKeep,
      cardiodistill_keep_pct: kdKeep,
      baseline_l1_drift: Math.round(baseDrift * 10000) / 10000,
      cardiodistill_l1_drift: Math.round(kdDrift * 10000) / 10000,
    },
    focus_class: focusCls,
    gradcam_1d: gradcam1d,
    signal_metrics: sigMetrics,
    latency_ms: {
      student_kd_ms: Math.round(noisyKd.elapsedMs * 100) / 100,
      total_pipeline_ms: Math.round(totalMs * 100) / 100,
      device: "onnx-wasm-local",
    },
    disclaimer: DISCLAIMER_OFFLINE,
  };
}
