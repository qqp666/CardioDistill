import React, { useCallback, useEffect, useRef, useState } from "react";
import { analyzeCase, fetchCases, probeBackendHealth } from "./api";
import { DistillView } from "./components/DistillView";
import { ImportModal, type ImportedEcgPayload } from "./components/ImportModal";
import { MonitorView } from "./components/MonitorView";
import { NoiseLabView } from "./components/NoiseLabView";
import {
  CASE_THEME,
  CLASS_META,
  type AnalyzeRequestPayload,
  type AnalyzeResponse,
  type CaseSummary,
  type EngineMode,
  type NoiseType,
  type SuperclassCode,
  type WorkspaceTab,
} from "./types";

const SNR_STEPS: (number | null)[] = [null, 20, 15, 10, 5];

export default function App() {
  const [engineMode, setEngineMode] = useState<EngineMode | null>(null);
  const [backendAvailable, setBackendAvailable] = useState<boolean>(false);
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [activeCaseId, setActiveCaseId] = useState<string>("CASE-03");
  const [customSignal, setCustomSignal] = useState<ImportedEcgPayload | null>(null);
  const [activeWorkspace, setActiveWorkspace] = useState<WorkspaceTab>("monitor");
  const [noiseType, setNoiseType] = useState<NoiseType>("none");
  const [snrStepIdx, setSnrStepIdx] = useState<number>(0);
  const [focusClass, setFocusClass] = useState<SuperclassCode | null>(null);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [playing, setPlaying] = useState<boolean>(true);
  const [importOpen, setImportOpen] = useState<boolean>(false);
  const [droppedFile, setDroppedFile] = useState<File | null>(null);
  const [globalDragging, setGlobalDragging] = useState<boolean>(false);

  const [reducedMotion] = useState<boolean>(() =>
    typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );

  const sweepPhaseRef = useRef<number>(0);
  const flowPhaseRef = useRef<number>(0);
  const dockRef = useRef<HTMLElement | null>(null);
  const lensRef = useRef<HTMLDivElement | null>(null);

  // Global 60fps master clock shared across canvases
  useEffect(() => {
    let rafId = 0;
    let lastTs = 0;
    const tick = (ts: number) => {
      if (!lastTs) lastTs = ts;
      const dt = Math.min(0.05, (ts - lastTs) / 1000);
      lastTs = ts;
      if (playing && !reducedMotion) {
        sweepPhaseRef.current = (sweepPhaseRef.current + dt / 5.2) % 1;
        flowPhaseRef.current += dt;
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [playing, reducedMotion]);

  // Global drag-and-drop file import listener
  useEffect(() => {
    let dragCounter = 0;
    const onDragEnter = (e: DragEvent) => {
      if (e.dataTransfer?.types?.includes("Files")) {
        dragCounter++;
        setGlobalDragging(true);
      }
    };
    const onDragOver = (e: DragEvent) => {
      if (e.dataTransfer?.types?.includes("Files")) {
        e.preventDefault();
      }
    };
    const onDragLeave = () => {
      dragCounter = Math.max(0, dragCounter - 1);
      if (dragCounter === 0) setGlobalDragging(false);
    };
    const onDrop = (e: DragEvent) => {
      dragCounter = 0;
      setGlobalDragging(false);
      const file = e.dataTransfer?.files?.[0];
      if (file) {
        e.preventDefault();
        setDroppedFile(file);
        setImportOpen(true);
      }
    };
    window.addEventListener("dragenter", onDragEnter);
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragenter", onDragEnter);
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, []);

  // Probe local FastAPI backend once; fall back transparently to pure-browser ONNX WASM
  useEffect(() => {
    let cancelled = false;
    probeBackendHealth(1200).then((ok) => {
      if (cancelled) return;
      setBackendAvailable(ok);
      setEngineMode(ok ? "backend" : "onnx");
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // Load curated Fold-10 case list once engine mode is ready
  useEffect(() => {
    if (!engineMode) return;
    const controller = new AbortController();
    fetchCases(engineMode, controller.signal)
      .then((res) => {
        setCases(res.cases);
        if (res.cases.length > 0 && !res.cases.some((c) => c.case_id === "CASE-03")) {
          setActiveCaseId(res.cases[0].case_id);
        }
      })
      .catch(async (err) => {
        if (err.name === "AbortError") return;
        if (engineMode === "backend") {
          setBackendAvailable(false);
          setEngineMode("onnx");
        } else {
          setErrorMsg(String(err.message || err));
        }
      });
    return () => controller.abort();
  }, [engineMode]);

  // Live PyTorch / Browser ONNX analysis whenever inputs or engine change
  useEffect(() => {
    if (!engineMode) return;
    const controller = new AbortController();
    const snrDb = noiseType === "none" ? null : SNR_STEPS[snrStepIdx];
    const req: AnalyzeRequestPayload = customSignal
      ? {
          ...(customSignal.leads12
            ? { signals_12lead: customSignal.leads12 }
            : { signal_1lead: customSignal.samples1000 }),
          custom_label: customSignal.label,
          noise_type: noiseType,
          snr_db: snrDb,
          focus_class: focusClass,
        }
      : {
          case_id: activeCaseId,
          noise_type: noiseType,
          snr_db: snrDb,
          focus_class: focusClass,
        };

    setLoading(true);
    analyzeCase(req, engineMode, controller.signal)
      .then((data) => {
        setAnalysis(data);
        setErrorMsg(null);
      })
      .catch((err) => {
        if (err.name === "AbortError") return;
        if (engineMode === "backend") {
          setBackendAvailable(false);
          setEngineMode("onnx");
        } else {
          setErrorMsg(String(err.message || err));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [engineMode, activeCaseId, customSignal, noiseType, snrStepIdx, focusClass]);

  // Ambient backdrop theme follows pathology class
  useEffect(() => {
    const cls = analysis?.case_meta.primary_class ?? "MI";
    const th = CASE_THEME[cls] || CASE_THEME.MI;
    document.documentElement.style.setProperty("--ambient-a", th.ambA);
    document.documentElement.style.setProperty("--ambient-b", th.ambB);
  }, [analysis]);

  const syncDockLens = useCallback((withGlide: boolean) => {
    const dock = dockRef.current;
    const lens = lensRef.current;
    if (!dock || !lens) return;
    const activeBtn = dock.querySelector<HTMLButtonElement>(".nav-tab.active");
    if (!activeBtn) return;
    const cr = dock.getBoundingClientRect();
    const br = activeBtn.getBoundingClientRect();
    if (withGlide) {
      lens.classList.remove("gliding");
      void lens.offsetWidth;
      lens.classList.add("gliding");
      window.setTimeout(() => lens.classList.remove("gliding"), 440);
    }
    lens.style.width = `${br.width}px`;
    lens.style.transform = `translateX(${br.left - cr.left - 4}px)`;
  }, []);

  useEffect(() => {
    const raf = requestAnimationFrame(() => syncDockLens(false));
    const onResize = () => syncDockLens(false);
    window.addEventListener("resize", onResize);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", onResize);
    };
  }, [activeWorkspace, syncDockLens]);

  const handleSwitchWorkspace = (tab: WorkspaceTab) => {
    setActiveWorkspace(tab);
    requestAnimationFrame(() => syncDockLens(true));
  };

  const handleSelectNoiseType = (t: NoiseType) => {
    setNoiseType(t);
    if (snrStepIdx === 0) setSnrStepIdx(2);
  };

  const handleChangeSnrStep = (idx: number) => {
    setSnrStepIdx(idx);
    if (idx > 0 && noiseType === "none") setNoiseType("combined");
    if (idx === 0) setNoiseType("none");
  };

  const handleResetNoise = () => {
    setNoiseType("none");
    setSnrStepIdx(0);
  };

  const handleToggleEngine = () => {
    if (engineMode === "onnx") {
      if (backendAvailable) setEngineMode("backend");
    } else {
      setEngineMode("onnx");
    }
  };

  const handleApplyImport = (payload: ImportedEcgPayload) => {
    setCustomSignal(payload);
    setFocusClass(null);
    setImportOpen(false);
    setDroppedFile(null);
  };

  const handleExportReport = () => {
    if (!analysis) return;
    const { baseline_1l: base, cardiodistill_1l: kd, teacher_12l: teacher } = analysis.probabilities;
    const engineDesc =
      engineMode === "onnx" ? "浏览器本地 ONNX WebAssembly 离线推理" : "本地 PyTorch FastAPI 后端推理";
    const md = [
      `# CardioDistill 单导联心电辅助筛查实验报告`,
      `- 病例标识：${analysis.case_meta.case_id} (${analysis.case_meta.primary_label_cn})`,
      ...(customSignal?.metaSummary ? [`- 导入信号元信息：${customSignal.metaSummary}`] : []),
      `- 推理引擎：${engineDesc}`,
      `- 生理节律：${analysis.signal_metrics.heart_rate_bpm} BPM | 平均 RR ${analysis.signal_metrics.rr_mean_ms} ms | SDNN ${analysis.signal_metrics.sdnn_ms} ms`,
      `- 噪声注入：${analysis.noise_type} (${analysis.snr_db !== null ? `${analysis.snr_db} dB` : "Clean"})`,
      `- 推理耗时：${analysis.latency_ms.student_kd_ms.toFixed(2)} ms (${analysis.latency_ms.device})`,
      ``,
      ...CLASS_META.map((m) => {
        const tStr = teacher ? ` | 12导联教师 ${(teacher[m.key] * 100).toFixed(1)}%` : "";
        return `- ${m.label}: 基线 ${(base[m.key] * 100).toFixed(1)}% | CardioDistill ${(kd[m.key] * 100).toFixed(1)}%${tStr}`;
      }),
      ``,
      `> ${analysis.disclaimer}`,
    ].join("\n");
    const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${analysis.case_meta.case_id}_report.md`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const isOnnx = engineMode === "onnx";
  const statusLabel = loading
    ? isOnnx
      ? "本地 ONNX 模型推理中..."
      : "PyTorch 实时推理中..."
    : isOnnx
      ? "浏览器离线 ONNX · 数据保留本地 · 非临床诊断"
      : "PTB-XL Fold-10 真机推理 · 教学科研演示，不作临床诊断";

  return (
    <>
      <div className="ambient-backdrop" />

      {globalDragging && (
        <div className="global-drop-overlay" aria-hidden="true">
          <div className="global-drop-card glass-surface">
            <div style={{ fontSize: 18, fontWeight: 600 }}>释放以导入心电文件</div>
            <div style={{ fontSize: 13.5, color: "var(--ink-secondary)", marginTop: 4 }}>
              支持 Apple Watch 健康导出 CSV、12 导联 CSV 及单列波形数据
            </div>
          </div>
        </div>
      )}

      <div className="topbar-wrap">
        <header className="topbar">
          <div className="brand">
            <div className="glass-icon-3d brand-icon interactive" aria-hidden="true">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#ff2d55" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
                <polyline points="2 12 6 12 9 4 14 20 17 12 22 12" />
              </svg>
            </div>
            <span className="brand-title">CardioDistill</span>
          </div>

          <nav className="glass-nav-dock" ref={dockRef} aria-label="工作区切换">
            <div className="glass-lens-pill" ref={lensRef} />

            <button
              className={`nav-tab glass-trigger${activeWorkspace === "monitor" ? " active" : ""}`}
              onClick={() => handleSwitchWorkspace("monitor")}
              type="button"
            >
              <span className="glass-icon-3d nav-tab-icon" style={{ "--icon-glow": "rgba(255, 45, 85, 0.35)" } as React.CSSProperties}>
                <svg width="15" height="15" viewBox="0 0 24 24" fill="#ff2d55">
                  <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z" />
                </svg>
              </span>
              <span>实时监护</span>
            </button>

            <button
              className={`nav-tab glass-trigger${activeWorkspace === "distill" ? " active" : ""}`}
              onClick={() => handleSwitchWorkspace("distill")}
              type="button"
            >
              <span className="glass-icon-3d nav-tab-icon" style={{ "--icon-glow": "rgba(0, 113, 227, 0.36)" } as React.CSSProperties}>
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#0071e3" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                  <polygon points="12 2 2 7 12 12 22 7 12 2" />
                  <polyline points="2 17 12 22 22 17" />
                  <polyline points="2 12 12 17 22 12" />
                </svg>
              </span>
              <span>蒸馏解剖</span>
            </button>

            <button
              className={`nav-tab glass-trigger${activeWorkspace === "noise" ? " active" : ""}`}
              onClick={() => handleSwitchWorkspace("noise")}
              type="button"
            >
              <span className="glass-icon-3d nav-tab-icon" style={{ "--icon-glow": "rgba(255, 159, 10, 0.38)" } as React.CSSProperties}>
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#ff9f0a" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
                  <path d="M8 12h2l1.5-3 2 6 1.5-3H16" />
                </svg>
              </span>
              <span>噪声实验室</span>
            </button>
          </nav>

          <div className="nav-actions">
            <button
              type="button"
              className={`engine-pill${isOnnx ? " is-onnx" : " is-backend"}`}
              onClick={handleToggleEngine}
              disabled={isOnnx && !backendAvailable}
              title={
                isOnnx
                  ? backendAvailable
                    ? "点击切换回本地 PyTorch 后端"
                    : "当前运行在纯浏览器离线 ONNX 模式，数据不离开本地"
                  : "点击切换为浏览器离线 ONNX 推理模式"
              }
            >
              <span className="engine-dot" />
              <span>{isOnnx ? "离线 ONNX" : "PyTorch"}</span>
            </button>

            <button
              className="glass-btn"
              type="button"
              onClick={() => {
                setDroppedFile(null);
                setImportOpen(true);
              }}
            >
              导入波形
            </button>
            <button className="glass-btn primary" type="button" onClick={handleExportReport} disabled={!analysis}>
              导出报告
            </button>
          </div>
        </header>
      </div>

      <main className="workspace">
        <div className="case-dock-bar">
          <div className="case-pills-row">
            {cases.map((c) => {
              const th = CASE_THEME[c.primary_class] || CASE_THEME.MI;
              const isSelected = !customSignal && c.case_id === activeCaseId;
              return (
                <button
                  key={c.case_id}
                  type="button"
                  className={`case-chip glass-trigger${isSelected ? " active" : ""}`}
                  onClick={() => {
                    setCustomSignal(null);
                    setActiveCaseId(c.case_id);
                    setFocusClass(null);
                  }}
                >
                  <span className="glass-icon-3d case-mini-icon" style={{ "--icon-glow": th.glow } as React.CSSProperties}>
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke={th.color} strokeWidth="2.6" strokeLinecap="round">
                      <polyline points="2 12 7 12 10 5 14 19 17 12 22 12" />
                    </svg>
                  </span>
                  <span>
                    {c.case_id.replace("CASE-", "#")} · {c.primary_label_cn}
                  </span>
                </button>
              );
            })}
            {customSignal && (
              <button
                type="button"
                className="case-chip glass-trigger active"
                onClick={() => setImportOpen(true)}
                title={customSignal.metaSummary}
              >
                <span className="glass-icon-3d case-mini-icon" style={{ "--icon-glow": "rgba(0, 113, 227, 0.36)" } as React.CSSProperties}>
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#0071e3" strokeWidth="2.5" strokeLinecap="round">
                    <polyline points="2 12 7 12 10 5 14 19 17 12 22 12" />
                  </svg>
                </span>
                <span>{customSignal.label}</span>
              </button>
            )}
          </div>
          <span className="disclaimer-note">{statusLabel}</span>
        </div>

        {errorMsg && (
          <div className="glass-surface" style={{ padding: "12px 18px", borderRadius: 16, color: "#c91d3f", fontSize: 13.5 }}>
            {errorMsg}
          </div>
        )}

        <div className="views-stage">
          {analysis && activeWorkspace === "monitor" && (
            <MonitorView
              analysis={analysis}
              sweepPhaseRef={sweepPhaseRef}
              flowPhaseRef={flowPhaseRef}
              playing={playing}
              reducedMotion={reducedMotion}
              onTogglePlay={() => setPlaying((p) => !p)}
              onJumpWorkspace={handleSwitchWorkspace}
            />
          )}

          {analysis && activeWorkspace === "distill" && (
            <DistillView
              analysis={analysis}
              flowPhaseRef={flowPhaseRef}
              playing={playing}
              reducedMotion={reducedMotion}
              onSelectFocusClass={(cls) => setFocusClass(cls)}
            />
          )}

          {analysis && activeWorkspace === "noise" && (
            <NoiseLabView
              analysis={analysis}
              noiseType={noiseType}
              snrStepIdx={snrStepIdx}
              snrSteps={SNR_STEPS}
              sweepPhaseRef={sweepPhaseRef}
              playing={playing}
              reducedMotion={reducedMotion}
              onSelectNoiseType={handleSelectNoiseType}
              onChangeSnrStep={handleChangeSnrStep}
              onResetNoise={handleResetNoise}
            />
          )}
        </div>
      </main>

      <ImportModal
        open={importOpen}
        engineMode={engineMode ?? "onnx"}
        initialFile={droppedFile}
        onClose={() => {
          setImportOpen(false);
          setDroppedFile(null);
        }}
        onApply={handleApplyImport}
      />
    </>
  );
}
