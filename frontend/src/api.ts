import type { AnalyzeRequestPayload, AnalyzeResponse, CaseSummary } from "./types";

export async function fetchCases(signal?: AbortSignal): Promise<{ cases: CaseSummary[]; disclaimer: string }> {
  const res = await fetch("/api/cases", { signal });
  if (!res.ok) {
    throw new Error(`加载病例列表失败 (${res.status})`);
  }
  return res.json();
}

export async function analyzeCase(
  payload: AnalyzeRequestPayload,
  signal?: AbortSignal
): Promise<AnalyzeResponse> {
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
