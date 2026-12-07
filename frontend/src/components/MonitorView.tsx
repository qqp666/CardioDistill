import React, { useEffect, useRef, useState } from "react";
import type { AnalyzeResponse, WorkspaceTab } from "../types";

interface MonitorViewProps {
  analysis: AnalyzeResponse;
  sweepPhaseRef: React.MutableRefObject<number>;
  flowPhaseRef: React.MutableRefObject<number>;
  playing: boolean;
  reducedMotion: boolean;
  onTogglePlay: () => void;
  onJumpWorkspace: (tab: WorkspaceTab) => void;
}

const QUALITY_TEXT: Record<string, string> = {
  good: "优",
  moderate: "良 · 轻度受扰",
  poor: "受扰 · 低信噪比",
};

const QUALITY_COLOR: Record<string, string> = {
  good: "var(--apple-green)",
  moderate: "var(--apple-amber)",
  poor: "var(--heart-red)",
};

export const MonitorView: React.FC<MonitorViewProps> = ({
  analysis,
  sweepPhaseRef,
  flowPhaseRef,
  playing,
  reducedMotion,
  onTogglePlay,
  onJumpWorkspace,
}) => {
  const [leadMode, setLeadMode] = useState<"lead1" | "lead12">("lead1");
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [hoverInfo, setHoverInfo] = useState("移动鼠标至波形上方可精确测量幅值与关注度");
  const hoverSampleRef = useRef<number | null>(null);

  const ecgCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const leadSegRef = useRef<HTMLDivElement | null>(null);
  const leadIndRef = useRef<HTMLDivElement | null>(null);
  const miniCanvasRefs = useRef<Record<string, HTMLCanvasElement | null>>({});

  useEffect(() => {
    const syncInd = () => {
      const seg = leadSegRef.current;
      const ind = leadIndRef.current;
      if (!seg || !ind) return;
      const activeBtn = seg.querySelector<HTMLButtonElement>(".seg-btn.active");
      if (!activeBtn) return;
      const cr = seg.getBoundingClientRect();
      const br = activeBtn.getBoundingClientRect();
      ind.style.width = `${br.width}px`;
      ind.style.transform = `translateX(${br.left - cr.left - 3}px)`;
    };
    syncInd();
    window.addEventListener("resize", syncInd);
    return () => window.removeEventListener("resize", syncInd);
  }, [leadMode]);

  useEffect(() => {
    if (leadMode !== "lead1") return;
    let rafId = 0;

    const draw = () => {
      const canvas = ecgCanvasRef.current;
      if (canvas) {
        const dpr = window.devicePixelRatio || 1;
        const rect = canvas.getBoundingClientRect();
        const w = Math.max(300, Math.floor(rect.width));
        const h = 310;
        if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
          canvas.width = w * dpr;
          canvas.height = h * dpr;
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.save();
          ctx.scale(dpr, dpr);
          ctx.clearRect(0, 0, w, h);

          // Millimeter ECG grid
          const minor = 12;
          const major = 60;
          ctx.lineWidth = 1;
          ctx.strokeStyle = "rgba(255, 45, 85, 0.055)";
          ctx.beginPath();
          for (let gx = 0; gx <= w; gx += minor) {
            ctx.moveTo(gx, 0);
            ctx.lineTo(gx, h);
          }
          for (let gy = 0; gy <= h; gy += minor) {
            ctx.moveTo(0, gy);
            ctx.lineTo(w, gy);
          }
          ctx.stroke();

          ctx.strokeStyle = "rgba(255, 45, 85, 0.12)";
          ctx.beginPath();
          for (let gx = 0; gx <= w; gx += major) {
            ctx.moveTo(gx, 0);
            ctx.lineTo(gx, h);
          }
          for (let gy = 0; gy <= h; gy += major) {
            ctx.moveTo(0, gy);
            ctx.lineTo(w, gy);
          }
          ctx.stroke();

          const sig = analysis.lead1_noisy;
          const n = sig.length;
          const heat = analysis.gradcam_1d;
          const toY = (v: number) => h - 24 - ((Math.max(-3.8, Math.min(4.6, v)) + 3.8) / 8.4) * (h - 48);

          if (showHeatmap && n > 0) {
            const smoothHeat = new Float32Array(n);
            for (let i = 0; i < n; i++) {
              let sum = 0;
              let cnt = 0;
              for (let k = -2; k <= 2; k++) {
                const idx = i + k;
                if (idx >= 0 && idx < n) {
                  sum += heat[idx] ?? 0;
                  cnt++;
                }
              }
              smoothHeat[i] = sum / Math.max(1, cnt);
            }

            const stepPx = 3;
            for (let x0 = 0; x0 < w; x0 += stepPx) {
              const sampleIdx = Math.min(n - 1, Math.floor((x0 / w) * (n - 1)));
              const val = smoothHeat[sampleIdx];
              if (val > 0.1) {
                const breathe = reducedMotion ? 1 : 0.92 + 0.08 * Math.sin(flowPhaseRef.current * 2.4 + sampleIdx * 0.04);
                const intensity = Math.min(1, val * breathe);
                const magAlpha = (intensity * 0.24).toFixed(3);
                const amberAlpha = (Math.pow(intensity, 1.25) * 0.34).toFixed(3);
                const topY = Math.max(8, h * (0.28 - intensity * 0.22));
                const pillarGrad = ctx.createLinearGradient(0, topY, 0, h);
                pillarGrad.addColorStop(0, "rgba(255, 45, 120, 0)");
                pillarGrad.addColorStop(0.28, `rgba(255, 45, 120, ${magAlpha})`);
                pillarGrad.addColorStop(0.58, `rgba(255, 159, 10, ${amberAlpha})`);
                pillarGrad.addColorStop(0.88, `rgba(255, 45, 120, ${(intensity * 0.14).toFixed(3)})`);
                pillarGrad.addColorStop(1, "rgba(255, 159, 10, 0.04)");
                ctx.fillStyle = pillarGrad;
                ctx.fillRect(x0, topY, stepPx + 0.6, h - topY);

                if (val > 0.58) {
                  const coreGrad = ctx.createLinearGradient(0, h * 0.16, 0, h * 0.92);
                  coreGrad.addColorStop(0, "rgba(255, 64, 129, 0)");
                  coreGrad.addColorStop(0.45, `rgba(255, 224, 160, ${((val - 0.5) * 0.36).toFixed(3)})`);
                  coreGrad.addColorStop(0.7, `rgba(255, 64, 129, ${((val - 0.5) * 0.28).toFixed(3)})`);
                  coreGrad.addColorStop(1, "rgba(255, 159, 10, 0)");
                  ctx.fillStyle = coreGrad;
                  ctx.fillRect(x0, h * 0.16, stepPx + 0.4, h * 0.76);
                }
              }
            }

            for (let x0 = 0; x0 < w; x0 += 4) {
              const sampleIdx = Math.min(n - 1, Math.floor((x0 / w) * (n - 1)));
              const val = smoothHeat[sampleIdx];
              if (val > 0.1) {
                const mixG = Math.round(45 + val * 114);
                const mixB = Math.round(120 - val * 110);
                ctx.fillStyle = `rgba(255, ${mixG}, ${mixB}, ${(0.25 + val * 0.68).toFixed(3)})`;
                ctx.fillRect(x0, h - 4, 4.5, 4);
              }
            }
          }

          const headIdx = Math.floor(sweepPhaseRef.current * Math.max(1, n - 1));
          const drawSeg = (s: number, e: number, alpha: number) => {
            if (e <= s || n === 0) return;
            ctx.save();
            ctx.globalAlpha = alpha;
            ctx.strokeStyle = "#ff2d55";
            ctx.lineWidth = 2.05;
            ctx.lineJoin = "round";
            ctx.lineCap = "round";
            ctx.beginPath();
            for (let i = s; i <= e; i++) {
              const x = (i / (n - 1)) * w;
              const y = toY(sig[i]);
              if (i === s) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            }
            ctx.stroke();
            ctx.restore();
          };

          if (reducedMotion || !playing) {
            drawSeg(0, n - 1, 1);
          } else if (n > 1) {
            const hx = (headIdx / (n - 1)) * w;
            const hy = toY(sig[headIdx]);

            const tailW = 96;
            const tailStart = Math.max(0, hx - tailW);
            const beamGrad = ctx.createLinearGradient(tailStart, 0, hx, 0);
            beamGrad.addColorStop(0, "rgba(255, 45, 105, 0)");
            beamGrad.addColorStop(0.68, "rgba(255, 45, 105, 0.06)");
            beamGrad.addColorStop(0.92, "rgba(255, 168, 38, 0.11)");
            beamGrad.addColorStop(1, "rgba(255, 45, 105, 0.18)");
            ctx.fillStyle = beamGrad;
            ctx.fillRect(tailStart, 0, hx - tailStart, h);

            const filGrad = ctx.createLinearGradient(0, 0, 0, h);
            filGrad.addColorStop(0, "rgba(255, 45, 105, 0)");
            filGrad.addColorStop(0.5, "rgba(255, 159, 10, 0.55)");
            filGrad.addColorStop(1, "rgba(255, 45, 105, 0)");
            ctx.strokeStyle = filGrad;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(hx, 0);
            ctx.lineTo(hx, h);
            ctx.stroke();

            drawSeg(0, headIdx, 1);
            if (headIdx + 26 < n - 1) drawSeg(headIdx + 26, n - 1, 0.3);

            const trailStart = Math.max(0, headIdx - 52);
            if (headIdx > trailStart) {
              const steps = 8;
              for (let k = 0; k < steps; k++) {
                const sIdx = Math.floor(trailStart + (headIdx - trailStart) * (k / steps));
                const eIdx = Math.ceil(trailStart + (headIdx - trailStart) * ((k + 1) / steps));
                if (eIdx <= sIdx) continue;
                const energy = (k + 1) / steps;
                ctx.save();
                ctx.lineCap = "round";
                ctx.lineJoin = "round";
                ctx.shadowColor = energy > 0.65 ? "rgba(255, 159, 10, 0.72)" : "rgba(255, 45, 85, 0.55)";
                ctx.shadowBlur = 4 + energy * 10;
                ctx.strokeStyle =
                  energy > 0.65
                    ? `rgba(255, 159, 10, ${(0.22 + energy * 0.66).toFixed(3)})`
                    : `rgba(255, 45, 105, ${(0.14 + energy * 0.58).toFixed(3)})`;
                ctx.lineWidth = 2.2 + energy * 3.3;
                ctx.beginPath();
                for (let i = sIdx; i <= eIdx; i++) {
                  const x = (i / (n - 1)) * w;
                  const y = toY(sig[i]);
                  if (i === sIdx) ctx.moveTo(x, y);
                  else ctx.lineTo(x, y);
                }
                ctx.stroke();
                ctx.restore();
              }

              const innerStart = Math.max(0, headIdx - 14);
              ctx.save();
              ctx.strokeStyle = "rgba(255, 240, 245, 0.88)";
              ctx.lineWidth = 1.6;
              ctx.lineCap = "round";
              ctx.beginPath();
              for (let i = innerStart; i <= headIdx; i++) {
                const x = (i / (n - 1)) * w;
                const y = toY(sig[i]);
                if (i === innerStart) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
              }
              ctx.stroke();
              ctx.restore();
            }

            const pulse = Math.sin(flowPhaseRef.current * 7);
            const auraR = 14 + 5 * pulse;
            const auraGrad = ctx.createRadialGradient(hx, hy, 1, hx, hy, auraR);
            auraGrad.addColorStop(0, "rgba(255, 224, 160, 0.85)");
            auraGrad.addColorStop(0.35, "rgba(255, 159, 10, 0.42)");
            auraGrad.addColorStop(0.68, "rgba(255, 45, 85, 0.24)");
            auraGrad.addColorStop(1, "rgba(255, 45, 85, 0)");
            ctx.fillStyle = auraGrad;
            ctx.beginPath();
            ctx.arc(hx, hy, auraR, 0, Math.PI * 2);
            ctx.fill();

            ctx.strokeStyle = `rgba(255, 159, 10, ${(0.55 + 0.35 * pulse).toFixed(3)})`;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(hx, hy, 7.5 + 2.2 * pulse, 0, Math.PI * 2);
            ctx.stroke();

            ctx.save();
            ctx.shadowColor = "rgba(255, 45, 85, 0.9)";
            ctx.shadowBlur = 14;
            ctx.fillStyle = "#ff2d55";
            ctx.beginPath();
            ctx.arc(hx, hy, 4.4, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();

            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            ctx.arc(hx, hy, 2.0, 0, Math.PI * 2);
            ctx.fill();
          }

          for (const rp of analysis.signal_metrics.r_peaks) {
            if (rp < 0 || rp >= n) continue;
            const rx = (rp / (n - 1)) * w;
            const ry = toY(sig[rp]);
            const dist = (headIdx - rp + n) % n;
            if (playing && !reducedMotion && dist < 36) {
              const prog = dist / 36;
              ctx.strokeStyle = `rgba(0, 113, 227, ${((1 - prog) * 0.65).toFixed(3)})`;
              ctx.lineWidth = 1.8;
              ctx.beginPath();
              ctx.arc(rx, ry, 4 + prog * 16, 0, Math.PI * 2);
              ctx.stroke();
              if (dist < 18) {
                ctx.strokeStyle = `rgba(255, 159, 10, ${((1 - dist / 18) * 0.48).toFixed(3)})`;
                ctx.lineWidth = 1.2;
                ctx.beginPath();
                ctx.arc(rx, ry, 3 + (dist / 18) * 11, 0, Math.PI * 2);
                ctx.stroke();
              }
            }
            ctx.fillStyle = "#0071e3";
            ctx.beginPath();
            ctx.arc(rx, ry, 2.7, 0, Math.PI * 2);
            ctx.fill();
          }

          const hs = hoverSampleRef.current;
          if (hs !== null && hs >= 0 && hs < n) {
            const hx = (hs / (n - 1)) * w;
            const hy = toY(sig[hs]);
            ctx.strokeStyle = "rgba(29,29,31,0.28)";
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(hx, 0);
            ctx.lineTo(hx, h);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = "#1d1d1f";
            ctx.beginPath();
            ctx.arc(hx, hy, 4, 0, Math.PI * 2);
            ctx.fill();
          }

          ctx.restore();
        }
      }
      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [analysis, leadMode, showHeatmap, playing, reducedMotion, sweepPhaseRef, flowPhaseRef]);

  useEffect(() => {
    if (leadMode !== "lead12" || !analysis.leads_12) return;
    const dpr = window.devicePixelRatio || 1;
    for (const [name, sig] of Object.entries(analysis.leads_12)) {
      const cv = miniCanvasRefs.current[name];
      if (!cv) continue;
      const w = cv.clientWidth || 240;
      const h = 64;
      cv.width = w * dpr;
      cv.height = h * dpr;
      const ctx = cv.getContext("2d");
      if (!ctx) continue;
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);
      ctx.strokeStyle = name === "I" ? "#ff2d55" : "#1d1d1f";
      ctx.lineWidth = name === "I" ? 1.5 : 1.05;
      ctx.beginPath();
      for (let i = 0; i < sig.length; i++) {
        const x = (i / (sig.length - 1)) * w;
        const y = h - ((Math.max(-4.2, Math.min(4.8, sig[i])) + 4.2) / 9.0) * (h - 8) - 4;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }
  }, [leadMode, analysis]);

  const beatPeriod = `${(60 / Math.max(40, Math.min(160, analysis.signal_metrics.heart_rate_bpm || 72))).toFixed(3)}s`;
  const isBeatActive = playing && !reducedMotion;
  const primary = analysis.case_meta.primary_class;
  const kdMain = ((analysis.probabilities.cardiodistill_1l[primary] ?? 0) * 100).toFixed(1);
  const baseMain = ((analysis.probabilities.baseline_1l[primary] ?? 0) * 100).toFixed(1);
  const teacherMain = analysis.probabilities.teacher_12l
    ? ((analysis.probabilities.teacher_12l[primary] ?? 0) * 100).toFixed(1)
    : null;
  const gainPct = (
    ((analysis.probabilities.cardiodistill_1l[primary] ?? 0) -
      (analysis.probabilities.baseline_1l[primary] ?? 0)) *
    100
  ).toFixed(1);

  const trackPointer = (ev: React.MouseEvent<HTMLDivElement>) => {
    const el = ev.currentTarget;
    const r = el.getBoundingClientRect();
    el.style.setProperty("--mx", `${(((ev.clientX - r.left) / Math.max(1, r.width)) * 100).toFixed(1)}%`);
    el.style.setProperty("--my", `${(((ev.clientY - r.top) / Math.max(1, r.height)) * 100).toFixed(1)}%`);
  };

  return (
    <section className="view-panel" aria-label="实时心电监护舱">
      <div className="card glass-surface">
        <div className="hero-header">
          <div className="telemetry-cluster">
            <div className="bpm-block">
              <div
                className={`heart-ripple-stage${isBeatActive ? "" : " paused"}`}
                style={{ "--beat-period": beatPeriod } as React.CSSProperties}
              >
                <span className="acoustic-ring r1" aria-hidden="true" />
                <span className="acoustic-ring r2" aria-hidden="true" />
                <span className="acoustic-ring r3" aria-hidden="true" />
                <div className="glass-icon-3d heart-glass-tile interactive">
                  <svg
                    className={`heart-svg${isBeatActive ? " beat" : ""}`}
                    style={{ "--beat-period": beatPeriod } as React.CSSProperties}
                    viewBox="0 0 24 24"
                    aria-hidden="true"
                  >
                    <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z" />
                  </svg>
                </div>
              </div>
              <div>
                <div className="bpm-value tabular">{Math.round(analysis.signal_metrics.heart_rate_bpm || 0)}</div>
                <div className="bpm-sub">
                  {analysis.case_meta.ecg_id ? `PTBXL-${analysis.case_meta.ecg_id}` : analysis.case_meta.case_id} ·{" "}
                  {analysis.case_meta.sex}
                  {analysis.case_meta.age ? ` ${analysis.case_meta.age}岁` : ""} · {analysis.case_meta.primary_label_cn}
                </div>
              </div>
            </div>

            <div className="metric-divider" />

            <div className="sub-metrics">
              <div>
                <div className="sub-label">平均 RR 间期</div>
                <div className="sub-val tabular">{analysis.signal_metrics.rr_mean_ms} ms</div>
              </div>
              <div>
                <div className="sub-label">SDNN 变异性</div>
                <div className="sub-val tabular">{analysis.signal_metrics.sdnn_ms} ms</div>
              </div>
              <div>
                <div className="sub-label">信号质量</div>
                <div className="sub-val">
                  <span
                    className="quality-dot"
                    style={{ background: QUALITY_COLOR[analysis.signal_metrics.signal_quality] || "var(--apple-green)" }}
                  />
                  <span>{QUALITY_TEXT[analysis.signal_metrics.signal_quality] || "优"}</span>
                </div>
              </div>
              <div>
                <div className="sub-label">CPU 推理耗时</div>
                <div className="sub-val tabular">{analysis.latency_ms.student_kd_ms.toFixed(1)} ms</div>
              </div>
            </div>
          </div>

          <div className="hero-controls">
            <div className="segmented" ref={leadSegRef}>
              <div className="seg-indicator" ref={leadIndRef} />
              <button
                className={`seg-btn${leadMode === "lead1" ? " active" : ""}`}
                onClick={() => setLeadMode("lead1")}
                type="button"
              >
                单导联 Lead I
              </button>
              <button
                className={`seg-btn${leadMode === "lead12" ? " active" : ""}`}
                onClick={() => setLeadMode("lead12")}
                disabled={!analysis.leads_12}
                type="button"
                title={analysis.leads_12 ? "查看完整 12 导联" : "当前自定义波形仅包含单导联"}
              >
                12 导联全景
              </button>
            </div>

            <label style={{ display: "inline-flex", alignItems: "center", gap: 8, fontSize: 13.5, fontWeight: 500, cursor: "pointer" }}>
              <span>热力归因</span>
              <button
                className="apple-switch"
                type="button"
                role="switch"
                aria-checked={showHeatmap}
                onClick={() => setShowHeatmap((v) => !v)}
              />
            </label>

            <button className="glass-btn" type="button" onClick={onTogglePlay}>
              {playing ? "暂停扫描" : "继续扫描"}
            </button>
          </div>
        </div>

        <div className="canvas-shell">
          {leadMode === "lead1" ? (
            <canvas
              ref={ecgCanvasRef}
              className="ecg-canvas"
              onMouseMove={(e) => {
                const r = e.currentTarget.getBoundingClientRect();
                const idx = Math.round(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * (analysis.lead1_noisy.length - 1));
                hoverSampleRef.current = idx;
                setHoverInfo(
                  `时刻 ${(idx / 100).toFixed(2)} 秒 · 幅值 ${analysis.lead1_noisy[idx].toFixed(2)} · 关注度 ${((analysis.gradcam_1d[idx] || 0) * 100).toFixed(0)}%`
                );
              }}
              onMouseLeave={() => {
                hoverSampleRef.current = null;
                setHoverInfo("移动鼠标至波形上方可精确测量幅值与关注度");
              }}
            />
          ) : (
            <div className="grid-12lead">
              {analysis.leads_12 &&
                Object.keys(analysis.leads_12).map((name) => (
                  <div className="lead-cell" key={name}>
                    <div style={{ fontSize: 13, fontWeight: 600, color: "var(--ink-secondary)", marginBottom: 3 }}>
                      Lead {name}
                    </div>
                    <canvas
                      className="lead-mini-canvas"
                      ref={(el) => {
                        miniCanvasRefs.current[name] = el;
                      }}
                    />
                  </div>
                ))}
            </div>
          )}
        </div>

        <div className="canvas-footer">
          <div>
            红色轨迹为单导联信号 · 洋红与暖琥珀双色热力光柱为一维 Grad-CAM++ 归因 · 焦点 {analysis.focus_class} · 蓝点为 R 峰
          </div>
          <div className="tabular">{hoverInfo}</div>
        </div>
      </div>

      <div className="quick-deck">
        <div className="glass-surface quick-glass-card glass-trigger" onMouseMove={trackPointer}>
          <div className="glass-icon-3d quick-icon" style={{ "--icon-glow": "rgba(255, 45, 85, 0.36)" } as React.CSSProperties}>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#ff2d55" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
              <line x1="12" y1="9" x2="12" y2="13" />
              <line x1="12" y1="17" x2="12.01" y2="17" />
            </svg>
          </div>
          <div>
            <div className="quick-title">
              {analysis.case_meta.primary_label_cn} · 蒸馏置信度 {kdMain}%
            </div>
            <div className="quick-sub tabular">
              {teacherMain !== null ? `基线 ${baseMain}% → 12导联教师参考 ${teacherMain}%` : `基线 ${baseMain}%`}
            </div>
          </div>
        </div>

        <div
          className="glass-surface quick-glass-card glass-trigger"
          onMouseMove={trackPointer}
          onClick={() => onJumpWorkspace("distill")}
        >
          <div className="glass-icon-3d quick-icon" style={{ "--icon-glow": "rgba(0, 113, 227, 0.38)" } as React.CSSProperties}>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0071e3" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <polygon points="12 2 2 7 12 12 22 7 12 2" />
              <polyline points="2 17 12 22 22 17" />
              <polyline points="2 12 12 17 22 12" />
            </svg>
          </div>
          <div>
            <div className="quick-title">进入蒸馏解剖室</div>
            <div className="quick-sub tabular">
              {Number(gainPct) > 0 ? `当前病例单导联判别增益 +${gainPct}%` : "查看 5 类概率分布与特征流"}
            </div>
          </div>
        </div>

        <div
          className="glass-surface quick-glass-card glass-trigger"
          onMouseMove={trackPointer}
          onClick={() => onJumpWorkspace("noise")}
        >
          <div className="glass-icon-3d quick-icon" style={{ "--icon-glow": "rgba(255, 159, 10, 0.38)" } as React.CSSProperties}>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#ff9f0a" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
              <path d="M8 12h2l1.5-3 2 6 1.5-3H16" />
            </svg>
          </div>
          <div>
            <div className="quick-title">进入噪声压力实验室</div>
            <div className="quick-sub">同轴残差对比纯净波形与可穿戴伪影</div>
          </div>
        </div>
      </div>
    </section>
  );
};
