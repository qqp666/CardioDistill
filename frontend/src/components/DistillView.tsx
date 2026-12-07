import React, { useEffect, useRef } from "react";
import { CLASS_META, type AnalyzeResponse, type SuperclassCode } from "../types";

interface DistillViewProps {
  analysis: AnalyzeResponse;
  flowPhaseRef: React.MutableRefObject<number>;
  playing: boolean;
  reducedMotion: boolean;
  onSelectFocusClass: (cls: SuperclassCode) => void;
}

const LEAD_CLASS_PRIORS: Record<SuperclassCode, Record<string, number>> = {
  MI:   { I: 0.85, II: 0.96, III: 0.78, AVR: 0.32, AVL: 0.72, AVF: 0.90, V1: 0.56, V2: 0.88, V3: 0.95, V4: 0.98, V5: 0.82, V6: 0.68 },
  STTC: { I: 0.72, II: 0.88, III: 0.58, AVR: 0.28, AVL: 0.64, AVF: 0.80, V1: 0.44, V2: 0.76, V3: 0.88, V4: 0.94, V5: 0.96, V6: 0.90 },
  CD:   { I: 0.84, II: 0.72, III: 0.66, AVR: 0.48, AVL: 0.76, AVF: 0.68, V1: 0.98, V2: 0.90, V3: 0.64, V4: 0.60, V5: 0.86, V6: 0.92 },
  HYP:  { I: 0.82, II: 0.68, III: 0.52, AVR: 0.40, AVL: 0.92, AVF: 0.56, V1: 0.90, V2: 0.72, V3: 0.60, V4: 0.78, V5: 0.98, V6: 0.96 },
  NORM: { I: 0.88, II: 0.94, III: 0.62, AVR: 0.46, AVL: 0.64, AVF: 0.74, V1: 0.60, V2: 0.70, V3: 0.74, V4: 0.78, V5: 0.82, V6: 0.76 },
};

function cubicPt(p0: number[], p1: number[], p2: number[], p3: number[], u: number): [number, number] {
  const m = 1 - u;
  return [
    m * m * m * p0[0] + 3 * m * m * u * p1[0] + 3 * m * u * u * p2[0] + u * u * u * p3[0],
    m * m * m * p0[1] + 3 * m * m * u * p1[1] + 3 * m * u * u * p2[1] + u * u * u * p3[1],
  ];
}

export const DistillView: React.FC<DistillViewProps> = ({
  analysis,
  flowPhaseRef,
  playing,
  reducedMotion,
  onSelectFocusClass,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const particlesRef = useRef(
    Array.from({ length: 42 }, (_, i) => ({
      t: i / 42,
      lane: i % 12,
      outLane: i % 3,
      speed: 0.23 + (i % 5) * 0.032,
    }))
  );

  useEffect(() => {
    let rafId = 0;
    let lastTs = 0;

    const draw = (ts: number) => {
      if (!lastTs) lastTs = ts;
      const dt = Math.min(0.05, (ts - lastTs) / 1000);
      lastTs = ts;

      const canvas = canvasRef.current;
      if (canvas) {
        const dpr = window.devicePixelRatio || 1;
        const rect = canvas.getBoundingClientRect();
        const w = Math.max(460, Math.floor(rect.width));
        const h = 296;
        if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
          canvas.width = w * dpr;
          canvas.height = h * dpr;
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.save();
          ctx.scale(dpr, dpr);
          ctx.clearRect(0, 0, w, h);

          const leads12 = analysis.leads_12 ?? {
            I: analysis.lead1_noisy,
          };
          const leadNames = Object.keys(leads12);
          const priors = LEAD_CLASS_PRIORS[analysis.focus_class] || LEAD_CLASS_PRIORS.MI;
          const rawRms = leadNames.map((ln) => {
            const sig = leads12[ln] || [];
            let acc = 0;
            const m = Math.min(250, sig.length);
            for (let i = 0; i < m; i++) acc += sig[i] * sig[i];
            return Math.sqrt(acc / Math.max(1, m));
          });
          const maxRms = Math.max(1e-3, ...rawRms);
          const attnWeights = leadNames.map((ln, idx) => {
            const p = priors[ln.toUpperCase()] ?? 0.6;
            const r = rawRms[idx] / maxRms;
            return Math.max(0.24, Math.min(1.0, 0.72 * p + 0.28 * r));
          });

          const labelX = 8;
          const traceX = 46;
          const traceW = Math.min(156, Math.max(106, w * 0.145));
          const emitX = traceX + traceW + 8;

          const nodeFloat = reducedMotion ? 0 : Math.sin(flowPhaseRef.current * 1.65) * 2.6;
          const prismX = w * 0.5;
          const prismY = h * 0.52 + nodeFloat;
          const pw = 204;
          const ph = 122;
          const px0 = prismX - pw / 2;
          const py0 = prismY - ph / 2;

          const rightX = Math.max(prismX + pw / 2 + 86, w * 0.69);
          const rightW = Math.max(160, w - rightX - 12);

          ctx.fillStyle = "#6e6e73";
          ctx.font = "600 12px -apple-system, BlinkMacSystemFont, sans-serif";
          ctx.fillText(
            leadNames.length > 1 ? "12 导联紧凑输入阵列 · Attention Weight" : "单导联 Lead I 输入阵列",
            labelX,
            14
          );
          ctx.fillText("对齐后 Lead I 特征波形 · 0.74M", rightX, 14);

          const inCurves: number[][][] = [];
          const rowTop = 32;
          const rowSpan = h - 46;

          leadNames.forEach((ln, idx) => {
            const cy =
              leadNames.length === 1
                ? h * 0.52
                : rowTop + (idx / Math.max(1, leadNames.length - 1)) * rowSpan;
            const wAttn = attnWeights[idx];
            const sig = leads12[ln];
            const isHigh = wAttn >= 0.76;
            const isMid = wAttn >= 0.56;
            const rgb = isHigh ? "255, 45, 110" : isMid ? "255, 159, 10" : "0, 113, 227";

            ctx.fillStyle = isHigh ? "#1d1d1f" : "#6e6e73";
            ctx.font = `${isHigh ? "600" : "500"} 11.5px -apple-system, sans-serif`;
            ctx.textAlign = "right";
            ctx.fillText(ln, labelX + 30, cy + 4);
            ctx.textAlign = "left";

            ctx.strokeStyle = `rgba(${rgb}, ${(0.28 + wAttn * 0.62).toFixed(3)})`;
            ctx.lineWidth = 0.8 + wAttn * 0.9;
            ctx.beginPath();
            for (let i = 0; i < Math.min(240, sig.length); i += 2) {
              const x = traceX + (i / 240) * traceW;
              const y = cy - Math.max(-2.4, Math.min(2.4, sig[i])) * 3.1;
              if (i === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            }
            ctx.stroke();

            const targetY = leadNames.length === 1 ? prismY : prismY + (idx - 5.5) * 6.8;
            const p0 = [emitX, cy];
            const p1 = [emitX + (px0 - emitX) * 0.46, cy];
            const p2 = [px0 - (px0 - emitX) * 0.36, targetY];
            const p3 = [px0 + 6, targetY];
            inCurves.push([p0, p1, p2, p3]);

            const bloomGrad = ctx.createLinearGradient(p0[0], p0[1], p3[0], p3[1]);
            bloomGrad.addColorStop(0, `rgba(${rgb}, ${(0.06 + wAttn * 0.16).toFixed(3)})`);
            bloomGrad.addColorStop(0.65, `rgba(0, 113, 227, ${(0.08 + wAttn * 0.18).toFixed(3)})`);
            bloomGrad.addColorStop(1, "rgba(88, 86, 214, 0.22)");
            ctx.strokeStyle = bloomGrad;
            ctx.lineWidth = 2.0 + wAttn * 5.6;
            ctx.lineCap = "round";
            ctx.beginPath();
            ctx.moveTo(p0[0], p0[1]);
            ctx.bezierCurveTo(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]);
            ctx.stroke();

            const coreGrad = ctx.createLinearGradient(p0[0], p0[1], p3[0], p3[1]);
            coreGrad.addColorStop(0, `rgba(${rgb}, ${(0.22 + wAttn * 0.62).toFixed(3)})`);
            coreGrad.addColorStop(1, `rgba(0, 113, 227, ${(0.25 + wAttn * 0.55).toFixed(3)})`);
            ctx.strokeStyle = coreGrad;
            ctx.lineWidth = 0.75 + wAttn * 2.25;
            ctx.beginPath();
            ctx.moveTo(p0[0], p0[1]);
            ctx.bezierCurveTo(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]);
            ctx.stroke();

            ctx.fillStyle = `rgba(${rgb}, ${(0.35 + wAttn * 0.6).toFixed(3)})`;
            ctx.beginPath();
            ctx.arc(emitX, cy, 1.8 + wAttn * 1.9, 0, Math.PI * 2);
            ctx.fill();
          });

          const s1 = analysis.lead1_noisy;
          const rightStartY = prismY - Math.max(-3.2, Math.min(3.8, s1[0] || 0)) * 22;
          const outCurves = [-22, 0, 22].map((dy, oi) => {
            const p0 = [px0 + pw - 6, prismY + dy * 0.7];
            const p1 = [px0 + pw + (rightX - (px0 + pw)) * 0.45, prismY + dy * 0.35];
            const p2 = [rightX - (rightX - (px0 + pw)) * 0.42, rightStartY + dy * 0.12];
            const p3 = [rightX, rightStartY];
            const outColor = oi === 0 ? "255, 45, 110" : oi === 1 ? "0, 113, 227" : "255, 159, 10";

            ctx.strokeStyle = `rgba(${outColor}, ${oi === 1 ? 0.22 : 0.14})`;
            ctx.lineWidth = oi === 1 ? 7.5 : 4.2;
            ctx.lineCap = "round";
            ctx.beginPath();
            ctx.moveTo(p0[0], p0[1]);
            ctx.bezierCurveTo(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]);
            ctx.stroke();

            ctx.strokeStyle = `rgba(${outColor}, ${oi === 1 ? 0.72 : 0.48})`;
            ctx.lineWidth = oi === 1 ? 2.4 : 1.4;
            ctx.beginPath();
            ctx.moveTo(p0[0], p0[1]);
            ctx.bezierCurveTo(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]);
            ctx.stroke();

            return [p0, p1, p2, p3];
          });

          for (const p of particlesRef.current) {
            if (!reducedMotion && playing) p.t = (p.t + dt * p.speed) % 1;
            const laneIdx = p.lane % attnWeights.length;
            const wAttn = attnWeights[laneIdx];
            const rgb = wAttn >= 0.76 ? [255, 45, 110] : wAttn >= 0.56 ? [255, 159, 10] : [0, 113, 227];
            const pts: [number, number][] = [];
            for (let k = 0; k < 9; k++) {
              const tk = Math.max(0, p.t - k * 0.015);
              if (tk < 0.56) {
                const cv = inCurves[laneIdx];
                pts.push(cubicPt(cv[0], cv[1], cv[2], cv[3], tk / 0.56));
              } else {
                const cv = outCurves[p.outLane % outCurves.length];
                pts.push(cubicPt(cv[0], cv[1], cv[2], cv[3], (tk - 0.56) / 0.44));
              }
            }

            for (let k = 0; k < pts.length - 1; k++) {
              const frac = 1 - k / (pts.length - 1);
              ctx.strokeStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${(frac * (0.45 + wAttn * 0.45)).toFixed(3)})`;
              ctx.lineWidth = 0.7 + frac * (1.8 + wAttn * 1.8);
              ctx.lineCap = "round";
              ctx.beginPath();
              ctx.moveTo(pts[k + 1][0], pts[k + 1][1]);
              ctx.lineTo(pts[k][0], pts[k][1]);
              ctx.stroke();
            }

            const [hx, hy] = pts[0];
            ctx.save();
            ctx.shadowColor = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0.9)`;
            ctx.shadowBlur = 10;
            ctx.fillStyle = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
            ctx.beginPath();
            ctx.arc(hx, hy, 2.3 + wAttn * 1.4, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();

            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            ctx.arc(hx, hy, 1.35, 0, Math.PI * 2);
            ctx.fill();
          }

          // Floating Glass Gating Node
          const auraGrad = ctx.createRadialGradient(prismX, prismY, 18, prismX, prismY, 128);
          auraGrad.addColorStop(0, "rgba(0, 113, 227, 0.22)");
          auraGrad.addColorStop(0.5, "rgba(255, 45, 120, 0.12)");
          auraGrad.addColorStop(1, "rgba(255, 255, 255, 0)");
          ctx.fillStyle = auraGrad;
          ctx.beginPath();
          ctx.arc(prismX, prismY, 128, 0, Math.PI * 2);
          ctx.fill();

          ctx.save();
          ctx.shadowColor = "rgba(0, 82, 180, 0.16)";
          ctx.shadowBlur = 28;
          ctx.shadowOffsetY = 12;
          const glassGrad = ctx.createLinearGradient(px0, py0, px0 + pw, py0 + ph);
          glassGrad.addColorStop(0, "rgba(255, 255, 255, 0.94)");
          glassGrad.addColorStop(0.55, "rgba(244, 249, 255, 0.78)");
          glassGrad.addColorStop(1, "rgba(235, 244, 255, 0.66)");
          ctx.fillStyle = glassGrad;
          ctx.beginPath();
          ctx.roundRect(px0, py0, pw, ph, 28);
          ctx.fill();
          ctx.restore();

          ctx.strokeStyle = "rgba(255, 255, 255, 0.96)";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.roundRect(px0, py0, pw, ph, 28);
          ctx.stroke();

          ctx.strokeStyle = "rgba(0, 113, 227, 0.24)";
          ctx.lineWidth = 1.0;
          ctx.beginPath();
          ctx.roundRect(px0 + 1, py0 + 1, pw - 2, ph - 2, 27);
          ctx.stroke();

          ctx.save();
          ctx.beginPath();
          ctx.roundRect(px0, py0, pw, ph, 28);
          ctx.clip();
          const sheenShift = ((flowPhaseRef.current * 0.44) % 1) * (pw + 140) - 70;
          const sheenGrad = ctx.createLinearGradient(px0 + sheenShift - 30, py0, px0 + sheenShift + 30, py0 + ph);
          sheenGrad.addColorStop(0, "rgba(255,255,255,0)");
          sheenGrad.addColorStop(0.5, "rgba(255,255,255,0.72)");
          sheenGrad.addColorStop(1, "rgba(255,255,255,0)");
          ctx.fillStyle = sheenGrad;
          ctx.fillRect(px0, py0, pw, ph);
          ctx.restore();

          ctx.textAlign = "center";
          ctx.fillStyle = "rgba(0, 113, 227, 0.12)";
          ctx.beginPath();
          ctx.roundRect(prismX - 66, py0 + 14, 132, 20, 10);
          ctx.fill();

          ctx.fillStyle = "#0071e3";
          ctx.font = "600 10.5px -apple-system, sans-serif";
          ctx.fillText("GATED DUAL-LAYER KD", prismX, py0 + 27.5);

          ctx.fillStyle = "#1d1d1f";
          ctx.font = "600 15px -apple-system, sans-serif";
          ctx.fillText("置信门控双层蒸馏", prismX, prismY + 2);

          ctx.fillStyle = "#0071e3";
          ctx.font = "600 12.5px -apple-system, sans-serif";
          ctx.fillText("2.97M → 0.74M · 推理零开销", prismX, prismY + 24);

          ctx.fillStyle = "#6e6e73";
          ctx.font = "500 11.5px -apple-system, sans-serif";
          ctx.fillText("响应蒸馏 + 空间特征对齐", prismX, prismY + 43);
          ctx.textAlign = "left";

          // Right aligned Lead I feature waveform
          const waveAura = ctx.createRadialGradient(
            rightX + rightW * 0.5,
            prismY,
            10,
            rightX + rightW * 0.5,
            prismY,
            rightW * 0.55
          );
          waveAura.addColorStop(0, "rgba(0, 113, 227, 0.085)");
          waveAura.addColorStop(1, "rgba(0, 113, 227, 0)");
          ctx.fillStyle = waveAura;
          ctx.fillRect(rightX - 10, 20, rightW + 20, h - 24);

          const sLen = Math.min(400, s1.length);
          const toRightXY = (idx: number): [number, number] => [
            rightX + (idx / Math.max(1, sLen - 1)) * rightW,
            prismY - Math.max(-3.2, Math.min(3.8, s1[idx] ?? 0)) * 22,
          ];

          const waveGrad = ctx.createLinearGradient(rightX, 0, rightX + rightW, 0);
          waveGrad.addColorStop(0, "#0071e3");
          waveGrad.addColorStop(0.55, "#5856d6");
          waveGrad.addColorStop(1, "#ff2d78");
          ctx.strokeStyle = waveGrad;
          ctx.lineWidth = 2.15;
          ctx.lineJoin = "round";
          ctx.beginPath();
          for (let i = 0; i < sLen; i += 2) {
            const [x, y] = toRightXY(i);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();

          if (!reducedMotion && playing && sLen > 4) {
            const pulseIdx = Math.floor(((flowPhaseRef.current * 0.45) % 1) * (sLen - 1));
            const pTail = Math.max(0, pulseIdx - 38);
            for (let k = pTail; k < pulseIdx; k += 2) {
              const frac = (k - pTail) / Math.max(1, pulseIdx - pTail);
              const [x0, y0] = toRightXY(k);
              const [x1, y1] = toRightXY(Math.min(sLen - 1, k + 2));
              ctx.save();
              ctx.shadowColor = frac > 0.6 ? "rgba(255, 45, 120, 0.85)" : "rgba(0, 113, 227, 0.82)";
              ctx.shadowBlur = 4 + frac * 10;
              ctx.strokeStyle =
                frac > 0.6
                  ? `rgba(255, 45, 120, ${(0.22 + frac * 0.74).toFixed(3)})`
                  : `rgba(0, 130, 255, ${(0.22 + frac * 0.72).toFixed(3)})`;
              ctx.lineWidth = 2.1 + frac * 3.2;
              ctx.lineCap = "round";
              ctx.beginPath();
              ctx.moveTo(x0, y0);
              ctx.lineTo(x1, y1);
              ctx.stroke();
              ctx.restore();
            }
            const [px, py] = toRightXY(pulseIdx);
            ctx.save();
            ctx.shadowColor = "rgba(255, 45, 120, 0.9)";
            ctx.shadowBlur = 12;
            ctx.fillStyle = "#ff2d78";
            ctx.beginPath();
            ctx.arc(px, py, 4.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            ctx.arc(px, py, 1.9, 0, Math.PI * 2);
            ctx.fill();
          }

          ctx.restore();
        }
      }

      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [analysis, playing, reducedMotion, flowPhaseRef]);

  const base = analysis.probabilities.baseline_1l;
  const kd = analysis.probabilities.cardiodistill_1l;
  const teacher = analysis.probabilities.teacher_12l;

  const cx = 170;
  const cy = 158;
  const rMax = 104;
  const pt = (idx: number, val: number): [number, number] => {
    const ang = -Math.PI / 2 + (idx * 2 * Math.PI) / CLASS_META.length;
    const r = val * rMax;
    return [cx + r * Math.cos(ang), cy + r * Math.sin(ang)];
  };
  const polyStr = (dict: Record<SuperclassCode, number>) =>
    CLASS_META.map((m, i) => pt(i, Math.max(0.06, dict[m.key] ?? 0)).map((v) => v.toFixed(1)).join(",")).join(" ");

  return (
    <section className="view-panel" aria-label="跨导联蒸馏解剖室">
      <div className="distill-fluid-stage">
        <div className="distill-stage-head">
          <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
            <h2 className="section-title">跨导联流体光束蒸馏拓扑</h2>
            <span className="arch-pill tabular">2.97M → 0.74M</span>
          </div>
          <span className="section-note">左侧 12 导联按空间注意力权重发射贝塞尔光丝，经悬浮门控节点输出对齐 Lead I 特征</span>
        </div>
        <canvas ref={canvasRef} className="distill-canvas" />
      </div>

      <div className="distill-split">
        <div className="card glass-surface">
          <div className="section-head">
            <h2 className="section-title">五类心电异常判别对比</h2>
            <span className="section-note">热力焦点：{analysis.focus_class}（点击切换真机 Grad-CAM++）</span>
          </div>

          <div className="prob-list">
            {CLASS_META.map((m) => {
              const bv = base[m.key] ?? 0;
              const kv = kd[m.key] ?? 0;
              const tv = teacher ? teacher[m.key] ?? 0 : null;
              const delta = (kv - bv) * 100;
              const focused = m.key === analysis.focus_class;
              return (
                <div
                  key={m.key}
                  className={`prob-row${focused ? " focused" : ""}`}
                  onClick={() => onSelectFocusClass(m.key)}
                >
                  <div className="prob-top">
                    <span style={{ fontWeight: 600 }}>{m.label}</span>
                    <span className="tabular" style={{ fontSize: 13, color: "var(--ink-secondary)" }}>
                      基线 {(bv * 100).toFixed(1)}% ·{" "}
                      <strong style={{ color: "var(--ink-primary)" }}>蒸馏 {(kv * 100).toFixed(1)}%</strong>
                      {tv !== null ? ` · 教师 ${(tv * 100).toFixed(1)}%` : ""}
                      {m.key === analysis.case_meta.primary_class && delta > 0.5 && (
                        <span style={{ color: "var(--apple-blue)", fontWeight: 600, marginLeft: 6 }}>
                          +{delta.toFixed(1)}%
                        </span>
                      )}
                    </span>
                  </div>
                  <div className="track-stack">
                    <div className="track">
                      <div className="bar-fill bar-base" style={{ width: `${(bv * 100).toFixed(1)}%` }} />
                      {tv !== null && <div className="teacher-tick" style={{ left: `calc(${(tv * 100).toFixed(1)}% - 1px)` }} />}
                    </div>
                    <div className="track">
                      <div
                        className={`bar-fill bar-kd${kv >= 0.45 && m.key !== "NORM" ? " alert" : ""}`}
                        style={{ width: `${(kv * 100).toFixed(1)}%` }}
                      />
                      {tv !== null && <div className="teacher-tick" style={{ left: `calc(${(tv * 100).toFixed(1)}% - 1px)` }} />}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          <div style={{ marginTop: 12, fontSize: 13, color: "var(--ink-secondary)", display: "flex", gap: 18, flexWrap: "wrap" }}>
            <span>灰条：单导联基线</span>
            <span style={{ color: "var(--apple-blue)" }}>蓝/红条：CardioDistill 1L</span>
            {teacher && <span style={{ color: "var(--ink-primary)" }}>黑竖线：12 导联教师上限</span>}
          </div>
        </div>

        <div className="card glass-surface">
          <div className="section-head">
            <h2 className="section-title">五维能力雷达分布</h2>
            <span className="section-note">蓝面贴合黑虚线代表蒸馏逼近 12 导联上限</span>
          </div>
          <div className="radar-wrap">
            <svg className="radar-svg" viewBox="0 0 340 310" aria-label="五类概率对比雷达图">
              {[0.25, 0.5, 0.75, 1.0].map((frac) => (
                <polygon
                  key={frac}
                  points={CLASS_META.map((_, i) => pt(i, frac).map((v) => v.toFixed(1)).join(",")).join(" ")}
                  fill="none"
                  stroke="rgba(0,0,0,0.08)"
                  strokeWidth={1}
                />
              ))}
              {CLASS_META.map((m, i) => {
                const [x2, y2] = pt(i, 1.0);
                const [lx, ly] = pt(i, 1.2);
                return (
                  <g key={m.key}>
                    <line x1={cx} y1={cy} x2={x2.toFixed(1)} y2={y2.toFixed(1)} stroke="rgba(0,0,0,0.08)" strokeWidth={1} />
                    <text x={lx.toFixed(1)} y={ly.toFixed(1)} textAnchor="middle" dominantBaseline="middle" fontSize={13} fontWeight={600} fill="#1d1d1f">
                      {m.key}
                    </text>
                  </g>
                );
              })}
              <polygon className="radar-poly" points={polyStr(base)} fill="rgba(142,142,147,0.16)" stroke="#8e8e93" strokeWidth={1.6} />
              <polygon className="radar-poly" points={polyStr(kd)} fill="rgba(0,113,227,0.22)" stroke="#0071e3" strokeWidth={2.2} />
              {teacher && (
                <polygon className="radar-poly" points={polyStr(teacher)} fill="none" stroke="#1d1d1f" strokeWidth={1.8} strokeDasharray="4 3" />
              )}
            </svg>
          </div>
        </div>
      </div>
    </section>
  );
};
