import { analyzeOffline, fetchCasesOffline } from "./engine/onnxInference";
import type { AnalyzeRequestPayload, AnalyzeResponse, CaseSummary, EngineMode } from "./types";

export async function probeBackendHealth(timeoutMs = 1200): Promise<boolean> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch("/api/health", { signal: controller.signal });
    if (!res.ok) return false;
    const ctype = res.headers.get("content-type") || "";
    if (!ctype.includes("application/json")) return false;
    const data = (await res.json()) as { status?: string; models_loaded?: boolean };
    return data.status === "ok" && Boolean(data.models_loaded);
  } catch {
    return false;
  } finally {
    window.clearTimeout(timer);
  }
}

export async function fetchCases(
  mode: EngineMode = "backend",
  signal?: AbortSignal
): Promise<{ cases: CaseSummary[]; disclaimer: string }> {
  if (mode === "onnx") {
    return fetchCasesOffline();
  }
  const res = await fetch("/api/cases", { signal });
  if (!res.ok) {
    throw new Error(`加载病例列表失败 (${res.status})`);
  }
  return res.json();
}

export async function analyzeCase(
  payload: AnalyzeRequestPayload,
  mode: EngineMode = "backend",
  signal?: AbortSignal
): Promise<AnalyzeResponse> {
  if (mode === "onnx") {
    return analyzeOffline(payload);
  }
  const res = await fetch("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`推理分析失败 (${res.status}): ${detail}`);
  }
  return res.json();
}

export async function fetchMetrics(signal?: AbortSignal): Promise<Record<string, unknown>> {
  const res = await fetch("/api/metrics", { signal });
  if (!res.ok) {
    throw new Error(`加载实验指标失败 (${res.status})`);
  }
  return res.json();
}
