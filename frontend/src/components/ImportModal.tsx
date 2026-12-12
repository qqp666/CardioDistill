import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { extractWindow10s, parseEcgText, type ParsedEcgData } from "../engine/ecgParser";
import type { EngineMode } from "../types";

export interface ImportedEcgPayload {
  samples1000: number[];
  leads12?: number[][];
  label: string;
  metaSummary: string;
}

interface ImportModalProps {
  open: boolean;
  engineMode: EngineMode;
  initialFile: File | null;
  onClose: () => void;
  onApply: (payload: ImportedEcgPayload) => void;
}

const PRESET_FS = [100, 128, 250, 360, 500, 512];
const BASE = import.meta.env.BASE_URL || "./";

const FORMAT_LABELS: Record<ParsedEcgData["formatName"], string> = {
  apple_health: "Apple Watch / 健康 ECG CSV",
  csv_12lead: "标准 12 导联 CSV",
  csv_timeseries: "双列时间序列 CSV",
  csv_multi: "多通道 CSV",
  csv_single: "单导联数值 CSV / TXT",
  json: "JSON 波形数组",
};

export const ImportModal: React.FC<ImportModalProps> = ({
  open,
  engineMode,
  initialFile,
  onClose,
  onApply,
}) => {
  const [parsed, setParsed] = useState<ParsedEcgData | null>(null);
  const [fileLabel, setFileLabel] = useState<string>("");
  const [selectedChannel, setSelectedChannel] = useState<number>(0);
  const [samplingRateHz, setSamplingRateHz] = useState<number>(100);
  const [startSec, setStartSec] = useState<number>(0);
  const [dragHover, setDragHover] = useState<boolean>(false);
  const [loadingSample, setLoadingSample] = useState<boolean>(false);
  const [parseError, setParseError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const loadFromText = useCallback((text: string, name: string) => {
    try {
      const result = parseEcgText(text, name, 100);
      setParsed(result);
      setFileLabel(name);
      setSelectedChannel(result.selectedChannel);
      setSamplingRateHz(Math.round(result.samplingRateHz));
      setStartSec(0);
      setParseError(null);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleFileObject = useCallback(
    async (file: File) => {
      const text = await file.text();
      loadFromText(text, file.name);
    },
    [loadFromText]
  );

  useEffect(() => {
    if (open && initialFile) {
      void handleFileObject(initialFile);
    }
  }, [open, initialFile, handleFileObject]);

  const handleLoadSampleAppleWatch = async () => {
    setLoadingSample(true);
    setParseError(null);
    try {
      const url = `${BASE.replace(/\/?$/, "/")}sample_apple_watch_ecg.csv`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`加载示例文件失败 (${res.status})`);
      const text = await res.text();
      loadFromText(text, "sample_apple_watch_ecg.csv");
    } catch (err) {
      setParseError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingSample(false);
    }
  };

  const activeSamples = useMemo(() => {
    if (!parsed) return [];
    return parsed.matrixByChannel[selectedChannel] ?? parsed.samples;
  }, [parsed, selectedChannel]);

  const totalDurationSec = useMemo(() => {
    if (!activeSamples.length || samplingRateHz <= 0) return 0;
    return activeSamples.length / samplingRateHz;
  }, [activeSamples, samplingRateHz]);

  const maxStartSec = useMemo(() => {
    if (totalDurationSec <= 10.05) return 0;
    return Math.max(0, Math.floor((totalDurationSec - 10.0) * 10) / 10);
  }, [totalDurationSec]);

  useEffect(() => {
    if (startSec > maxStartSec) {
      setStartSec(maxStartSec);
    }
  }, [maxStartSec, startSec]);

  // Draw overview + highlighted 10-second selection window
  useEffect(() => {
    if (!open || !parsed || !activeSamples.length) return;
    const canvas = previewCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = 110;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Subtle background grid
    ctx.strokeStyle = "rgba(0, 0, 0, 0.045)";
    ctx.lineWidth = 1;
    for (let x = 0; x <= w; x += 40) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    // Decimate full recording to width pixels for fast crisp preview
    const n = activeSamples.length;
    let minV = Infinity;
    let maxV = -Infinity;
    const stride = Math.max(1, Math.floor(n / 600));
    for (let i = 0; i < n; i += stride) {
      const v = activeSamples[i];
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const span = Math.max(1e-6, maxV - minV);
    const toY = (v: number) => h - 14 - ((v - minV) / span) * (h - 28);

    const winStartFrac = totalDurationSec > 0 ? Math.min(1, startSec / totalDurationSec) : 0;
    const winEndFrac = totalDurationSec > 0 ? Math.min(1, (startSec + 10) / totalDurationSec) : 1;
    const wx0 = winStartFrac * w;
    const wx1 = Math.max(wx0 + 12, winEndFrac * w);

    // Highlighted 10s frosted selection window
    ctx.fillStyle = "rgba(255, 45, 85, 0.11)";
    ctx.fillRect(wx0, 4, wx1 - wx0, h - 8);
    ctx.strokeStyle = "rgba(255, 45, 85, 0.55)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(wx0, 4, wx1 - wx0, h - 8);

    // Full waveform trace
    ctx.strokeStyle = "rgba(29, 29, 31, 0.35)";
    ctx.lineWidth = 1.15;
    ctx.beginPath();
    for (let px = 0; px < w; px++) {
      const idx = Math.min(n - 1, Math.floor((px / (w - 1)) * (n - 1)));
      const y = toY(activeSamples[idx]);
      if (px === 0) ctx.moveTo(px, y);
      else ctx.lineTo(px, y);
    }
    ctx.stroke();

    // Active 10s portion in Apple Heart Red
    ctx.save();
    ctx.beginPath();
    ctx.rect(wx0, 0, wx1 - wx0, h);
    ctx.clip();
    ctx.strokeStyle = "#ff2d55";
    ctx.lineWidth = 1.7;
    ctx.beginPath();
    for (let px = Math.floor(wx0); px <= Math.ceil(wx1); px++) {
      const idx = Math.min(n - 1, Math.max(0, Math.floor((px / (w - 1)) * (n - 1))));
      const y = toY(activeSamples[idx]);
      if (px === Math.floor(wx0)) ctx.moveTo(px, y);
      else ctx.lineTo(px, y);
    }
    ctx.stroke();
    ctx.restore();

    ctx.restore();
  }, [open, parsed, activeSamples, startSec, totalDurationSec]);

  if (!open) return null;

  const handleConfirm = () => {
    if (!parsed || !activeSamples.length) return;
    const samples1000 = extractWindow10s(activeSamples, samplingRateHz, startSec, 100, 1000);
    let leads12Resampled: number[][] | undefined;
    if (parsed.leads12 && parsed.leads12.length === 12) {
      leads12Resampled = parsed.leads12.map((ch) => extractWindow10s(ch, samplingRateHz, startSec, 100, 1000));
    }
    const chLabel = parsed.channelNames[selectedChannel] || "Lead I";
    const metaParts = [
      FORMAT_LABELS[parsed.formatName],
      `${samplingRateHz} Hz`,
      `${totalDurationSec.toFixed(1)}s (${startSec.toFixed(1)}s-${Math.min(totalDurationSec, startSec + 10).toFixed(1)}s)`,
      chLabel,
    ];
    if (parsed.metadata.classification) {
      metaParts.push(parsed.metadata.classification);
    }
    onApply({
      samples1000,
      leads12: leads12Resampled,
      label: fileLabel.slice(0, 28),
      metaSummary: metaParts.join(" · "),
    });
  };

  const fsOptions = PRESET_FS.includes(samplingRateHz) ? PRESET_FS : [samplingRateHz, ...PRESET_FS];

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="导入真实心电文件">
      <div className="import-modal glass-surface">
        <div className="import-modal-head">
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <div className="glass-icon-3d" style={{ width: 38, height: 38, borderRadius: 12, "--icon-glow": "rgba(0, 113, 227, 0.35)" } as React.CSSProperties}>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0071e3" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="17 8 12 3 7 8" />
                <line x1="12" y1="3" x2="12" y2="15" />
              </svg>
            </div>
            <div>
              <h2 className="import-modal-title">导入心电波形文件</h2>
              <div className="import-modal-sub">
                兼容 Apple Watch 健康导出 CSV、单导联与 12 导联 CSV / TXT / JSON
              </div>
            </div>
          </div>
          <button type="button" className="glass-btn" onClick={onClose}>
            关闭
          </button>
        </div>

        <div
          className={`import-dropzone${dragHover ? " drag-active" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragHover(true);
          }}
          onDragLeave={() => setDragHover(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragHover(false);
            const f = e.dataTransfer.files?.[0];
            if (f) void handleFileObject(f);
          }}
          onClick={() => fileInputRef.current?.click()}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,.txt,.tsv,.json"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleFileObject(f);
              e.target.value = "";
            }}
          />
          <div className="dropzone-main">
            {fileLabel ? `已载入：${fileLabel}` : "拖拽心电文件到此处，或点击浏览本地文件"}
          </div>
          <div className="dropzone-hint">
            自动识别 Apple Watch 512 Hz 元数据头、欧美逗号小数及时间列
          </div>
        </div>

        <div className="import-quick-actions">
          <button
            type="button"
            className="glass-btn"
            onClick={handleLoadSampleAppleWatch}
            disabled={loadingSample}
          >
            {loadingSample ? "正在载入示例..." : "加载示例 Apple Watch 心电 CSV (30s · 512Hz)"}
          </button>
          <a
            className="glass-btn"
            href={`${BASE.replace(/\/?$/, "/")}sample_apple_watch_ecg.csv`}
            download="sample_apple_watch_ecg.csv"
            style={{ textDecoration: "none" }}
          >
            下载示例 CSV
          </a>
        </div>

        {parseError && (
          <div className="import-error">{parseError}</div>
        )}

        {parsed && (
          <div className="import-preview-card">
            <div className="import-meta-chips">
              <span className="meta-chip">{FORMAT_LABELS[parsed.formatName]}</span>
              <span className="meta-chip tabular">总时长 {totalDurationSec.toFixed(1)} s</span>
              <span className="meta-chip tabular">{activeSamples.length.toLocaleString()} 点</span>
              {parsed.metadata.unit && <span className="meta-chip">单位 {parsed.metadata.unit}</span>}
              {parsed.metadata.classification && (
                <span className="meta-chip">{parsed.metadata.classification}</span>
              )}
            </div>

            <div className="import-controls-grid">
              <label className="import-field">
                <span>采样率校正</span>
                <select
                  value={samplingRateHz}
                  onChange={(e) => setSamplingRateHz(Number(e.target.value))}
                >
                  {fsOptions.map((rate) => (
                    <option key={rate} value={rate}>
                      {rate} Hz
                    </option>
                  ))}
                </select>
              </label>

              <label className="import-field">
                <span>导联 / 数据列</span>
                <select
                  value={selectedChannel}
                  onChange={(e) => setSelectedChannel(Number(e.target.value))}
                  disabled={parsed.channelNames.length <= 1}
                >
                  {parsed.channelNames.map((nm, idx) => (
                    <option key={`${nm}-${idx}`} value={idx}>
                      {nm}
                    </option>
                  ))}
                </select>
              </label>

              {maxStartSec > 0 && (
                <label className="import-field import-field-wide">
                  <span className="tabular">
                    10 秒分析窗口：{startSec.toFixed(1)} s - {Math.min(totalDurationSec, startSec + 10).toFixed(1)} s
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={maxStartSec}
                    step={0.5}
                    value={startSec}
                    onChange={(e) => setStartSec(Number(e.target.value))}
                  />
                </label>
              )}
            </div>

            <div className="import-canvas-wrap">
              <canvas ref={previewCanvasRef} className="import-preview-canvas" />
            </div>
          </div>
        )}

        <div className="import-modal-foot">
          <div className="import-privacy-note">
            {engineMode === "onnx"
              ? "隐私保护：文件仅在当前浏览器本地解析与 ONNX 推理，数据不会离开您的设备"
              : "隐私提示：当前使用本地 PyTorch 后端推理，可随时切换右上角“离线 ONNX”模式"}
          </div>
          <div style={{ display: "flex", gap: 10 }}>
            <button type="button" className="glass-btn" onClick={onClose}>
              取消
            </button>
            <button
              type="button"
              className="glass-btn primary"
              onClick={handleConfirm}
              disabled={!parsed || !activeSamples.length}
            >
              应用并分析
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
