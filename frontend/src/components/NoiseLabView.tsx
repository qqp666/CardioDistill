import React, { useEffect, useRef, useState } from "react";
import type { AnalyzeResponse, NoiseType } from "../types";

interface NoiseLabViewProps {
  analysis: AnalyzeResponse;
  noiseType: NoiseType;
  snrStepIdx: number;
  snrSteps: (number | null)[];
  sweepPhaseRef: React.MutableRefObject<number>;
  playing: boolean;
  reducedMotion: boolean;
  onSelectNoiseType: (t: NoiseType) => void;
  onChangeSnrStep: (idx: number) => void;
  onResetNoise: () => void;
}

const NOISE_TILES: {
  key: Exclude<NoiseType, "none">;
  name: string;
  desc: string;
  glow: string;
  stroke: string;
  icon: React.ReactNode;
}[] = [
  {
    key: "baseline_wander",
    name: "呼吸基线漂移",
    desc: "模拟运动与呼吸引起的低频基线起伏",
    glow: "rgba(14, 165, 233, 0.36)",
    stroke: "#0284c7",
    icon: (
      <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="#0284c7" strokeWidth="2.2" strokeLinecap="round">
        <path d="M2 12c2.5-4 5.5-4 8 0s5.5 4 8 0 4-3 4-3" />
        <path d="M2 17c2.5-3 5.5-3 8 0s5.5 3 8 0" opacity="0.55" />
      </svg>
    ),
  },
  {
    key: "emg",
    name: "肌电高频伪影",
    desc: "模拟手臂肌肉收缩造成的高频突发毛刺",
    glow: "rgba(255, 159, 10, 0.38)",
    stroke: "#ea580c",
    icon: (
      <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="#ea580c" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
        <polyline points="2 13 5 10 7 16 9 7 11 18 13 6 15 15 17 9 19 13 22 12" />
      </svg>
    ),
  },
  {
    key: "powerline_50hz",
    name: "50Hz 工频干扰",
    desc: "模拟接近采样奈奎斯特边界的电网耦合",
    glow: "rgba(255, 45, 85, 0.36)",
    stroke: "#ff2d55",
    icon: (
      <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="#ff2d55" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
        <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
      </svg>
    ),
  },
  {
    key: "combined",
    name: "多源复合噪声",
    desc: "三类可穿戴伪影叠加的严苛场景",
    glow: "rgba(88, 86, 214, 0.38)",
    stroke: "#5856d6",
    icon: (
      <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="#5856d6" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
        <circle cx="12" cy="12" r="9" />
        <path d="M8 12h2l1.5-4 2.5 8 1.5-4H17" />
      </svg>
    ),
  },
];

const NOISE_NOTE: Record<NoiseType, string> = {
  none: "当前未注入噪声，参考与输出完全重合",
  baseline_wander: "已注入真实校准呼吸基线漂移伪影",
  emg: "已注入真实校准高频肌电突发干扰",
  powerline_50hz: "已注入真实校准 50Hz 近奈奎斯特工频干扰",
  combined: "已注入真实校准多源复合可穿戴噪声",
};

export const NoiseLabView: React.FC<NoiseLabViewProps> = ({
  analysis,
  noiseType,
  snrStepIdx,
  snrSteps,
  sweepPhaseRef,
  playing,
  reducedMotion,
  onSelectNoiseType,
  onChangeSnrStep,
  onResetNoise,
}) => {
  const [noiseViewMode, setNoiseViewMode] = useState<"overlay" | "split">("overlay");
  const scopeSegRef = useRef<HTMLDivElement | null>(null);
  const scopeIndRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hatchRef = useRef<CanvasPattern | null>(null);

  useEffect(() => {
    const syncInd = () => {
      const seg = scopeSegRef.current;
      const ind = scopeIndRef.current;
      if (!seg || !ind) return;
      const activeBtn = seg.querySelector<HTMLButtonElement>(".seg-btn.active");
      if (!activeBtn) return;
      const cr = seg.getBoundingClientRect();
      const br = activeBtn.getBoundingClientRect();
      ind.style.width = `${br.width}px`;
      ind.style.transform = `translateX(${br.left - cr.left - 3}px)`;
    };
    const raf = requestAnimationFrame(syncInd);
    window.addEventListener("resize", syncInd);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", syncInd);
    };
  }, [noiseViewMode]);

  useEffect(() => {
    let rafId = 0;

    const getHatch = (ctx: CanvasRenderingContext2D) => {
      if (hatchRef.current) return hatchRef.current;
      const pCan = document.createElement("canvas");
      pCan.width = 10;
      pCan.height = 10;
      const pCtx = pCan.getContext("2d");
      if (pCtx) {
        pCtx.strokeStyle = "rgba(255, 45, 85, 0.23)";
        pCtx.lineWidth = 1.25;
        pCtx.beginPath();
        pCtx.moveTo(-2, 10);
        pCtx.lineTo(10, -2);
        pCtx.moveTo(0, 12);
        pCtx.lineTo(12, 0);
        pCtx.stroke();
        hatchRef.current = ctx.createPattern(pCan, "repeat");
      }
      return hatchRef.current;
    };

    const draw = () => {
      const canvas = canvasRef.current;
      if (canvas) {
        const dpr = window.devicePixelRatio || 1;
        const rect = canvas.getBoundingClientRect();
        const w = Math.max(360, Math.floor(rect.width));
        const h = 270;
        if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
          canvas.width = w * dpr;
          canvas.height = h * dpr;
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.save();
          ctx.scale(dpr, dpr);
          ctx.clearRect(0, 0, w, h);

          const clean = analysis.lead1_clean;
          const noisy = analysis.lead1_noisy;
          const n = Math.min(clean.length, noisy.length);
          const snrDb = analysis.snr_db;

          ctx.strokeStyle = "rgba(0, 113, 227, 0.045)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          for (let gx = 0; gx <= w; gx += 48) {
            ctx.moveTo(gx, 0);
            ctx.lineTo(gx, h);
          }
          for (let gy = 0; gy <= h; gy += 45) {
            ctx.moveTo(0, gy);
            ctx.lineTo(w, gy);
          }
          ctx.stroke();

          const drawLaneComet = (arr: number[], toYFn: (v: number) => number, headIdx: number, rgbGlow: string, rgbCore: string) => {
            if (n < 2) return;
            const startIdx = Math.max(0, headIdx - 38);
            for (let i = startIdx; i < headIdx; i++) {
              const frac = (i - startIdx) / Math.max(1, headIdx - startIdx);
              const x0 = (i / (n - 1)) * w;
              const y0 = toYFn(arr[i]);
              const x1 = ((i + 1) / (n - 1)) * w;
              const y1 = toYFn(arr[i + 1]);
              ctx.save();
              ctx.shadowColor = `rgba(${rgbGlow}, 0.82)`;
              ctx.shadowBlur = 4 + frac * 9;
              ctx.strokeStyle = `rgba(${rgbGlow}, ${(0.2 + frac * 0.74).toFixed(3)})`;
              ctx.lineWidth = 2.0 + frac * 3.0;
              ctx.lineCap = "round";
              ctx.beginPath();
              ctx.moveTo(x0, y0);
              ctx.lineTo(x1, y1);
              ctx.stroke();
              ctx.restore();
            }
            const hx = (headIdx / (n - 1)) * w;
            const hy = toYFn(arr[headIdx]);
            const aura = ctx.createRadialGradient(hx, hy, 1, hx, hy, 13);
            aura.addColorStop(0, `rgba(${rgbCore}, 0.92)`);
            aura.addColorStop(0.5, `rgba(${rgbGlow}, 0.36)`);
            aura.addColorStop(1, `rgba(${rgbGlow}, 0)`);
            ctx.fillStyle = aura;
            ctx.beginPath();
            ctx.arc(hx, hy, 13, 0, Math.PI * 2);
            ctx.fill();

            ctx.fillStyle = `rgb(${rgbGlow})`;
            ctx.beginPath();
            ctx.arc(hx, hy, 4.0, 0, Math.PI * 2);
            ctx.fill();

            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            ctx.arc(hx, hy, 1.8, 0, Math.PI * 2);
            ctx.fill();
          };

          if (noiseViewMode === "overlay") {
            const toOverlayY = (v: number) => h * 0.54 - Math.max(-4.8, Math.min(4.8, v)) * 22;

            if (analysis.noise_type !== "none" && snrDb !== null && n > 1) {
              ctx.save();
              ctx.beginPath();
              for (let i = 0; i < n; i++) {
                const x = (i / (n - 1)) * w;
                const y = toOverlayY(clean[i]);
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
              }
              for (let i = n - 1; i >= 0; i--) {
                const x = (i / (n - 1)) * w;
                const y = toOverlayY(noisy[i]);
                ctx.lineTo(x, y);
              }
              ctx.closePath();
              ctx.fillStyle = "rgba(255, 45, 85, 0.085)";
              ctx.fill();
              const hatch = getHatch(ctx);
              if (hatch) {
                ctx.fillStyle = hatch;
                ctx.fill();
              }
              ctx.restore();
            }

            ctx.save();
            ctx.strokeStyle = "rgba(64, 128, 214, 0.60)";
            ctx.lineWidth = 1.75;
            ctx.lineJoin = "round";
            ctx.beginPath();
            for (let i = 0; i < n; i++) {
              const x = (i / (n - 1)) * w;
              const y = toOverlayY(clean[i]);
              if (i === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            }
            ctx.stroke();
            ctx.restore();

            const headIdx = Math.min(n - 1, Math.floor(sweepPhaseRef.current * Math.max(1, n - 1)));
            const strokeNoisyRange = (s: number, e: number, alpha: number) => {
              if (e <= s) return;
              ctx.save();
              ctx.globalAlpha = alpha;
              ctx.strokeStyle = "#ff2d55";
              ctx.lineWidth = 2.05;
              ctx.lineJoin = "round";
              ctx.beginPath();
              for (let i = s; i <= e; i++) {
                const x = (i / (n - 1)) * w;
                const y = toOverlayY(noisy[i]);
                if (i === s) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
              }
              ctx.stroke();
              ctx.restore();
            };

            if (reducedMotion || !playing) {
              strokeNoisyRange(0, n - 1, 1);
            } else if (n > 1) {
              strokeNoisyRange(0, headIdx, 1);
              if (headIdx + 24 < n - 1) strokeNoisyRange(headIdx + 24, n - 1, 0.34);

              const xSweep = (headIdx / (n - 1)) * w;
              const tailStart = Math.max(0, xSweep - 88);
              const wash = ctx.createLinearGradient(tailStart, 0, xSweep, 0);
              wash.addColorStop(0, "rgba(255, 45, 85, 0)");
              wash.addColorStop(0.7, "rgba(255, 45, 85, 0.06)");
              wash.addColorStop(0.92, "rgba(255, 159, 10, 0.11)");
              wash.addColorStop(1, "rgba(255, 45, 85, 0.18)");
              ctx.fillStyle = wash;
              ctx.fillRect(tailStart, 0, xSweep - tailStart, h);

              ctx.strokeStyle = "rgba(255, 45, 85, 0.48)";
              ctx.lineWidth = 1.4;
              ctx.beginPath();
              ctx.moveTo(xSweep, 0);
              ctx.lineTo(xSweep, h);
              ctx.stroke();

              const yC = toOverlayY(clean[headIdx]);
              const yN = toOverlayY(noisy[headIdx]);
              if (Math.abs(yN - yC) > 2) {
                ctx.strokeStyle = "rgba(255, 159, 10, 0.9)";
                ctx.lineWidth = 2.0;
                ctx.beginPath();
                ctx.moveTo(xSweep, yC);
                ctx.lineTo(xSweep, yN);
                ctx.stroke();
              }

              ctx.fillStyle = "rgba(64, 128, 214, 0.9)";
              ctx.beginPath();
              ctx.arc(xSweep, yC, 3.2, 0, Math.PI * 2);
              ctx.fill();

              drawLaneComet(noisy, toOverlayY, headIdx, "255, 45, 85", "255, 224, 160");

              const diffVal = Math.abs(noisy[headIdx] - clean[headIdx]);
              const hudText =
                analysis.noise_type === "none" || snrDb === null
                  ? "纯净状态 · 残差 Δ 0.00 σ"
                  : `瞬时噪声残差 Δ ${diffVal.toFixed(2)} σ · ${snrDb} dB`;
              ctx.fillStyle = "rgba(255, 255, 255, 0.88)";
              ctx.strokeStyle = "rgba(0, 0, 0, 0.07)";
              ctx.lineWidth = 1;
              ctx.beginPath();
              ctx.roundRect(w - 224, 10, 212, 26, 13);
              ctx.fill();
              ctx.stroke();
              ctx.fillStyle = analysis.noise_type === "none" ? "#28cd41" : "#ff2d55";
              ctx.font = "600 12px -apple-system, sans-serif";
              ctx.textAlign = "right";
              ctx.fillText(hudText, w - 22, 27);
              ctx.textAlign = "left";
            }
          } else {
            ctx.strokeStyle = "rgba(0,0,0,0.08)";
            ctx.beginPath();
            ctx.moveTo(0, h / 2);
            ctx.lineTo(w, h / 2);
            ctx.stroke();

            ctx.fillStyle = "#6e6e73";
            ctx.font = "600 12.5px -apple-system, sans-serif";
            ctx.fillText("纯净原始 Lead I 参考轨", 14, 20);
            ctx.fillText("实时可穿戴加噪输出轨", 14, h / 2 + 20);

            const toTopY = (v: number) => h * 0.28 - Math.max(-4.5, Math.min(4.5, v)) * 12.5;
            const toBotY = (v: number) => h * 0.78 - Math.max(-4.5, Math.min(4.5, v)) * 12.5;

            const drawSplitLane = (arr: number[], toYFn: (v: number) => number, color: string) => {
              ctx.strokeStyle = color;
              ctx.lineWidth = 1.7;
              ctx.beginPath();
              for (let i = 0; i < n; i++) {
                const x = (i / Math.max(1, n - 1)) * w;
                const y = toYFn(arr[i]);
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
              }
              ctx.stroke();
            };

            drawSplitLane(clean, toTopY, "#28cd41");
            drawSplitLane(noisy, toBotY, "#ff2d55");

            if (!reducedMotion && playing && n > 1) {
              const xSweep = sweepPhaseRef.current * w;
              const tailStart = Math.max(0, xSweep - 75);
              const wash = ctx.createLinearGradient(tailStart, 0, xSweep, 0);
              wash.addColorStop(0, "rgba(0, 113, 227, 0)");
              wash.addColorStop(0.75, "rgba(0, 113, 227, 0.08)");
              wash.addColorStop(1, "rgba(0, 113, 227, 0.2)");
              ctx.fillStyle = wash;
              ctx.fillRect(tailStart, 0, xSweep - tailStart, h);

              ctx.strokeStyle = "rgba(0, 113, 227, 0.65)";
              ctx.lineWidth = 1.5;
              ctx.beginPath();
              ctx.moveTo(xSweep, 0);
              ctx.lineTo(xSweep, h);
              ctx.stroke();

              const headIdx = Math.min(n - 1, Math.floor(sweepPhaseRef.current * (n - 1)));
              drawLaneComet(clean, toTopY, headIdx, "40, 205, 65", "205, 255, 215");
              drawLaneComet(noisy, toBotY, headIdx, "255, 45, 85", "255, 220, 165");
            }
          }

          ctx.restore();
        }
      }
      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [analysis, noiseViewMode, playing, reducedMotion, sweepPhaseRef]);

  const snrDb = snrSteps[snrStepIdx];
  const baseKeep = analysis.stability.baseline_keep_pct;
  const kdKeep = analysis.stability.cardiodistill_keep_pct;
  const circ = 201.06;

  const dotCoords = (pct: number) => {
    const ang = (Math.max(0, Math.min(100, pct)) / 100) * Math.PI * 2;
    return {
      cx: Number((40 + 32 * Math.cos(ang)).toFixed(2)),
      cy: Number((40 + 32 * Math.sin(ang)).toFixed(2)),
    };
  };
  const baseDot = dotCoords(baseKeep);
  const kdDot = dotCoords(kdKeep);

  const qualColor = noiseType === "none" || snrDb === null ? "#28cd41" : snrDb >= 15 ? "#ff9f0a" : "#ff2d55";
  const qualGlow =
    noiseType === "none" || snrDb === null
      ? "rgba(40, 205, 65, 0.36)"
      : snrDb >= 15
      ? "rgba(255, 159, 10, 0.42)"
      : "rgba(255, 45, 85, 0.44)";
  const qualLabel =
    noiseType === "none" || snrDb === null ? "优 Clean" : snrDb >= 15 ? `良 ${snrDb} dB` : `严重受扰 ${snrDb} dB`;

  const trackPointer = (ev: React.MouseEvent<HTMLElement>) => {
    const el = ev.currentTarget;
    const r = el.getBoundingClientRect();
    el.style.setProperty("--mx", `${(((ev.clientX - r.left) / Math.max(1, r.width)) * 100).toFixed(1)}%`);
    el.style.setProperty("--my", `${(((ev.clientY - r.top) / Math.max(1, r.height)) * 100).toFixed(1)}%`);
  };

  return (
    <section className="view-panel" aria-label="可穿戴噪声压力实验室">
      <div className="noise-tiles-grid">
        {NOISE_TILES.map((tile) => (
          <button
            key={tile.key}
            type="button"
            className={`noise-tile glass-trigger${noiseType === tile.key ? " active" : ""}`}
            onMouseMove={trackPointer}
            onClick={() => onSelectNoiseType(tile.key)}
          >
            <span className="glass-icon-3d noise-tile-icon" style={{ "--icon-glow": tile.glow } as React.CSSProperties}>
              {tile.icon}
            </span>
            <div className="noise-tile-name">{tile.name}</div>
            <div className="noise-tile-desc">{tile.desc}</div>
          </button>
        ))}
      </div>

      <div className="glass-surface snr-control-bar">
        <div style={{ fontSize: 15, fontWeight: 600 }}>信噪比压力调节</div>
        <input
          className="apple-range"
          type="range"
          min={0}
          max={snrSteps.length - 1}
          step={1}
          value={snrStepIdx}
          aria-label="信噪比调节"
          onChange={(e) => onChangeSnrStep(Number(e.target.value))}
        />
        <div className="tabular" style={{ fontSize: 17, fontWeight: 600, color: "var(--apple-blue)", minWidth: 72 }}>
          {noiseType === "none" || snrDb === null ? "Clean" : `${snrDb} dB`}
        </div>
        <button className="glass-btn" type="button" onClick={onResetNoise}>
          重置纯净信号
        </button>
      </div>

      <div className="card glass-surface">
        <div className="section-head">
          <div>
            <h2 className="section-title">实时波形对比示波器</h2>
            <div className="section-note" style={{ marginTop: 3 }}>
              {NOISE_NOTE[noiseType]}
            </div>
          </div>
          <div className="segmented" ref={scopeSegRef}>
            <div className="seg-indicator" ref={scopeIndRef} />
            <button
              className={`seg-btn${noiseViewMode === "overlay" ? " active" : ""}`}
              type="button"
              onClick={() => setNoiseViewMode("overlay")}
            >
              同轴叠绘 · 残差阴影
            </button>
            <button
              className={`seg-btn${noiseViewMode === "split" ? " active" : ""}`}
              type="button"
              onClick={() => setNoiseViewMode("split")}
            >
              上下双轨对照
            </button>
          </div>
        </div>

        <canvas ref={canvasRef} className="noise-compare-canvas" />

        <div className="noise-legend-row">
          {noiseViewMode === "overlay" ? (
            <>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: "rgba(64,128,214,0.65)" }} />
                幽灵蓝：纯净原始参考波形
              </span>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: "#ff2d55" }} />
                猩红实线：实时可穿戴加噪输出
              </span>
              <span className="legend-item">
                <span className="legend-swatch hatch" />
                残差阴影：信噪比恶化偏差幅度
              </span>
            </>
          ) : (
            <>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: "#28cd41" }} />
                上轨：纯净原始 Lead I 参考轨
              </span>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: "#ff2d55" }} />
                下轨：实时可穿戴加噪输出轨
              </span>
            </>
          )}
        </div>
      </div>

      <div className="gauges-row">
        <div className="glass-surface gauge-card" onMouseMove={trackPointer}>
          <div className="ring-stage">
            <span className="ring-orbit-glow slate" aria-hidden="true" />
            <svg className="ring-svg" viewBox="0 0 80 80">
              <defs>
                <linearGradient id="gradBaseRing" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#8e8e93" />
                  <stop offset="100%" stopColor="#aeaeb2" />
                </linearGradient>
              </defs>
              <circle className="ring-bg" cx={40} cy={40} r={32} />
              <circle
                className="ring-fg"
                cx={40}
                cy={40}
                r={32}
                stroke="url(#gradBaseRing)"
                strokeDasharray={circ}
                strokeDashoffset={Number((circ * (1 - baseKeep / 100)).toFixed(2))}
              />
              <circle className="ring-tip-dot" cx={baseDot.cx} cy={baseDot.cy} r={4.2} fill="#ffffff" stroke="#8e8e93" strokeWidth={2} />
            </svg>
          </div>
          <div>
            <div className="sub-label">单导联基线保持率</div>
            <div className="sub-val tabular">{baseKeep.toFixed(1)}%</div>
            <div className="quick-sub tabular">实测概率漂移 {analysis.stability.baseline_l1_drift.toFixed(3)}</div>
          </div>
        </div>

        <div className="glass-surface gauge-card" onMouseMove={trackPointer}>
          <div className="ring-stage">
            <span className="ring-orbit-glow" aria-hidden="true" />
            <svg className="ring-svg" viewBox="0 0 80 80">
              <defs>
                <linearGradient id="gradKdRing" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#0071e3" />
                  <stop offset="65%" stopColor="#5856d6" />
                  <stop offset="100%" stopColor="#ff2d78" />
                </linearGradient>
              </defs>
              <circle className="ring-bg" cx={40} cy={40} r={32} />
              <circle
                className="ring-fg"
                cx={40}
                cy={40}
                r={32}
                stroke="url(#gradKdRing)"
                strokeDasharray={circ}
                strokeDashoffset={Number((circ * (1 - kdKeep / 100)).toFixed(2))}
              />
              <circle className="ring-tip-dot" cx={kdDot.cx} cy={kdDot.cy} r={4.4} fill="#ffffff" stroke="#0071e3" strokeWidth={2.2} />
            </svg>
          </div>
          <div>
            <div className="sub-label">CardioDistill 保持率</div>
            <div className="sub-val tabular" style={{ color: "var(--apple-blue)" }}>
              {kdKeep.toFixed(1)}%
            </div>
            <div className="quick-sub tabular">实测概率漂移 {analysis.stability.cardiodistill_l1_drift.toFixed(3)}</div>
          </div>
        </div>

        <div className="glass-surface gauge-card" onMouseMove={trackPointer}>
          <div className="quality-aura-stage">
            <span className="quality-pulse-ring" style={{ borderColor: qualColor }} aria-hidden="true" />
            <div className="glass-icon-3d quick-icon interactive" style={{ "--icon-glow": qualGlow } as React.CSSProperties}>
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke={qualColor} strokeWidth="2.3" strokeLinecap="round" strokeLinejoin="round">
                <polyline points="20 6 9 17 4 12" />
              </svg>
            </div>
          </div>
          <div>
            <div className="sub-label">实时信号质量评估</div>
            <div className="sub-val">{qualLabel}</div>
            <div className="quick-sub tabular">估计带内信噪比 {analysis.signal_metrics.estimated_snr_db.toFixed(1)} dB</div>
          </div>
        </div>
      </div>
    </section>
  );
};
