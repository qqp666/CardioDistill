import React, { useCallback, useEffect, useRef, useState } from "react";
import { analyzeCase, fetchCases } from "./api";
import { DistillView } from "./components/DistillView";
import { MonitorView } from "./components/MonitorView";
import { NoiseLabView } from "./components/NoiseLabView";
import {
  CASE_THEME,
  CLASS_META,
  type AnalyzeResponse,
  type CaseSummary,
  type NoiseType,
  type SuperclassCode,
  type WorkspaceTab,
} from "./types";

const SNR_STEPS: (number | null)[] = [null, 20, 15, 10, 5];

export default function App() {
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [activeCaseId, setActiveCaseId] = useState<string>("CASE-03");
  const [customSignal, setCustomSignal] = useState<{ samples: number[]; label: string } | null>(null);
  const [activeWorkspace, setActiveWorkspace] = useState<WorkspaceTab>("monitor");
  const [noiseType, setNoiseType] = useState<NoiseType>("none");
  const [snrStepIdx, setSnrStepIdx] = useState<number>(0);
  const [focusClass, setFocusClass] = useState<SuperclassCode | null>(null);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [playing, setPlaying] = useState<boolean>(true);
  const [reducedMotion] = useState<boolean>(() =>
    typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );

  const sweepPhaseRef = useRef<number>(0);
  const flowPhaseRef = useRef<number>(0);
  const dockRef = useRef<HTMLElement | null>(null);
  const lensRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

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

  // Load curated Fold-10 case list once at startup
  useEffect(() => {
    const controller = new AbortController();
    fetchCases(controller.signal)
      .then((res) => {
        setCases(res.cases);
        if (res.cases.length > 0 && !res.cases.some((c) => c.case_id === "CASE-03")) {
          setActiveCaseId(res.cases[0].case_id);
        }
      })
      .catch((err) => {
        if (err.name !== "AbortError") setErrorMsg(String(err.message || err));
      });
    return () => controller.abort();
  }, []);

  // Live PyTorch analysis whenever case, custom waveform, noise, SNR, or focus class changes
  useEffect(() => {
    const controller = new AbortController();
    const snrDb = noiseType === "none" ? null : SNR_STEPS[snrStepIdx];
    const req = customSignal
      ? {
          signal_1lead: customSignal.samples,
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
    analyzeCase(req, controller.signal)
      .then((data) => {
        setAnalysis(data);
        setErrorMsg(null);
      })
      .catch((err) => {
        if (err.name !== "AbortError") setErrorMsg(String(err.message || err));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [activeCaseId, customSignal, noiseType, snrStepIdx, focusClass]);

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

  const handleUploadFile = async (ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    const rawText = await file.text();
    const nums = rawText
      .split(/[\s,;]+/)
      .map(Number)
      .filter(Number.isFinite);
    if (nums.length < 200) {
      setErrorMsg("请上传至少包含 200 个采样数值的 CSV 或 TXT 单导联心电文件。");
      return;
    }
    setCustomSignal({ samples: nums.slice(0, 5000), label: file.name.slice(0, 24) });
    setFocusClass(null);
    ev.target.value = "";
  };

  const handleExportReport = () => {
    if (!analysis) return;
    const { baseline_1l: base, cardiodistill_1l: kd, teacher_12l: teacher } = analysis.probabilities;
    const md = [
      `# CardioDistill 单导联心电辅助筛查实验报告`,
      `- 病例标识：${analysis.case_meta.case_id} (${analysis.case_meta.primary_label_cn})`,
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
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${analysis.case_meta.case_id}_report.md`;
    a.click();
  };

  return (
    <>
      <div className="ambient-backdrop" />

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
            <input ref={fileInputRef} type="file" accept=".csv,.txt" hidden onChange={handleUploadFile} />
            <button className="glass-btn" type="button" onClick={() => fileInputRef.current?.click()}>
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
              <button type="button" className="case-chip glass-trigger active">
                <span className="glass-icon-3d case-mini-icon" style={{ "--icon-glow": "rgba(0, 113, 227, 0.36)" } as React.CSSProperties}>
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#0071e3" strokeWidth="2.5" strokeLinecap="round">
                    <polyline points="2 12 7 12 10 5 14 19 17 12 22 12" />
                  </svg>
                </span>
                <span>{customSignal.label}</span>
              </button>
            )}
          </div>
          <span className="disclaimer-note">
            {loading ? "PyTorch 实时推理中..." : "PTB-XL Fold-10 真机推理 · 教学科研演示，不作临床诊断"}
          </span>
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
    </>
  );
}
