import type { SuperclassCode } from "../types";

export const LEAD_NAMES = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"] as const;
export const SUPERCLASSES: SuperclassCode[] = ["NORM", "MI", "STTC", "CD", "HYP"];

export interface ParsedEcgData {
  samples: number[];
  leads12: number[][] | null;
  matrixByChannel: number[][];
  samplingRateHz: number;
  durationSec: number;
  formatName: "apple_health" | "csv_12lead" | "csv_timeseries" | "csv_multi" | "csv_single" | "json";
  metadata: Record<string, string>;
  channelNames: string[];
  selectedChannel: number;
}

const APPLE_META_KEYS: Record<string, string> = {
  name: "name",
  姓名: "name",
  "date of birth": "dob",
  出生日期: "dob",
  "recorded date": "recorded_date",
  记录日期: "recorded_date",
  classification: "classification",
  分类: "classification",
  symptoms: "symptoms",
  症状: "symptoms",
  "software version": "software_version",
  软件版本: "software_version",
  device: "device",
  设备: "device",
  "sample rate": "sample_rate",
  采样率: "sample_rate",
  lead: "lead",
  导联: "lead",
  unit: "unit",
  单位: "unit",
};

function tryParseFloat(token: string, allowEuComma = false): number | null {
  const s = token.trim().replace(/^["']|["']$/g, "");
  if (!s) return null;
  const direct = Number(s);
  if (Number.isFinite(direct)) return direct;
  if (allowEuComma && /^[+-]?\d+,\d+$/.test(s)) {
    const eu = Number(s.replace(",", "."));
    if (Number.isFinite(eu)) return eu;
  }
  return null;
}

function splitDelimitedLine(line: string, delim: string): string[] {
  const out: string[] = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      inQuotes = !inQuotes;
    } else if (ch === delim && !inQuotes) {
      out.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

function parseSampleRate(raw: string, fallback = 512): number {
  const cleaned = raw.replace(",", ".").trim();
  const match = cleaned.match(/(\d+(?:\.\d+)?)/);
  if (match) {
    const val = Number(match[1]);
    if (val >= 10 && val <= 10000) return val;
  }
  return fallback;
}

function detectDelimiter(lines: string[]): string {
  const sample = lines.slice(0, 30).join("\n");
  const commaCount = (sample.match(/,/g) || []).length;
  const semiCount = (sample.match(/;/g) || []).length;
  const tabCount = (sample.match(/\t/g) || []).length;
  if (semiCount > commaCount && semiCount >= tabCount) return ";";
  if (tabCount > commaCount && tabCount > semiCount) return "\t";
  return commaCount > 0 ? "," : " ";
}

function median(arr: number[]): number {
  if (arr.length === 0) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? 0.5 * (s[mid - 1] + s[mid]) : s[mid];
}

export function parseEcgText(text: string, filename = "ecg.csv", defaultFs = 100): ParsedEcgData {
  const trimmed = text.replace(/^\uFEFF/, "").trim();
  if (!trimmed) {
    throw new Error("上传的文件为空。");
  }

  // JSON support
  if (filename.toLowerCase().endsWith(".json") || trimmed.startsWith("{") || trimmed.startsWith("[")) {
    try {
      const obj = JSON.parse(trimmed);
      let fs = defaultFs;
      let arr: number[] = [];
      let leads12: number[][] | null = null;
      if (Array.isArray(obj)) {
        arr = obj.map(Number).filter(Number.isFinite);
      } else if (obj && typeof obj === "object") {
        const rec = obj as Record<string, unknown>;
        if (typeof rec.sampling_rate_hz === "number" && rec.sampling_rate_hz > 0) fs = rec.sampling_rate_hz;
        else if (typeof rec.fs === "number" && rec.fs > 0) fs = rec.fs;
        const raw1 = rec.signal_1lead ?? rec.samples ?? rec.lead1;
        if (Array.isArray(raw1)) {
          arr = raw1.map(Number).filter(Number.isFinite);
        } else if (Array.isArray(rec.signals_12lead) && rec.signals_12lead.length === 12) {
          leads12 = (rec.signals_12lead as unknown[][]).map((row) => row.map(Number).filter(Number.isFinite));
          arr = leads12[0] || [];
        }
      }
      if (arr.length < 200) {
        throw new Error("JSON 文件中至少需要 200 个有效心电采样点。");
      }
      return {
        samples: arr,
        leads12,
        matrixByChannel: leads12 ?? [arr],
        samplingRateHz: fs,
        durationSec: arr.length / fs,
        formatName: "json",
        metadata: {},
        channelNames: leads12 ? [...LEAD_NAMES] : ["Lead I"],
        selectedChannel: 0,
      };
    } catch (err) {
      if (filename.toLowerCase().endsWith(".json")) {
        throw err instanceof Error ? err : new Error("无法解析 JSON 心电文件。");
      }
    }
  }

  const rawLines = trimmed.split(/\r?\n/).map((l) => l.trim());
  const nonEmpty = rawLines.filter((l) => l.length > 0);
  if (nonEmpty.length === 0) {
    throw new Error("文件中未检测到任何有效数据行。");
  }

  // 1) Detect Apple Health / Apple Watch ECG CSV metadata header
  const metadata: Record<string, string> = {};
  let appleHits = 0;
  let dataStartLine = 0;
  for (let i = 0; i < Math.min(35, rawLines.length); i++) {
    const line = rawLines[i];
    if (!line) {
      if (appleHits > 0) {
        dataStartLine = i + 1;
        break;
      }
      continue;
    }
    const sep = line.includes(";") && !line.includes(",") ? ";" : ",";
    const parts = splitDelimitedLine(line, sep);
    if (parts.length >= 2) {
      const kNorm = parts[0].toLowerCase();
      if (kNorm in APPLE_META_KEYS) {
        appleHits++;
        metadata[APPLE_META_KEYS[kNorm]] = parts.slice(1).join(",").trim();
        dataStartLine = i + 1;
        continue;
      }
    }
    if (appleHits > 0 && tryParseFloat(line, true) !== null) {
      dataStartLine = i;
      break;
    }
    if (i > 15 && appleHits === 0) break;
  }

  if (appleHits >= 2) {
    const fs = parseSampleRate(metadata.sample_rate || "", 512);
    const vals: number[] = [];
    for (let i = dataStartLine; i < rawLines.length; i++) {
      const line = rawLines[i];
      if (!line) continue;
      const parts = splitDelimitedLine(line, ",");
      let v: number | null = null;
      if (parts.length === 1) {
        v = tryParseFloat(parts[0], true);
      } else if (parts.length === 2 && /^[+-]?\d+,\d+$/.test(line)) {
        v = tryParseFloat(line, true);
      } else {
        v = tryParseFloat(parts[parts.length - 1], true);
      }
      if (v !== null) vals.push(v);
    }
    if (vals.length < 200) {
      throw new Error(`Apple Health CSV 仅解析出 ${vals.length} 个采样点，至少需要 200 个。`);
    }
    const leadLabel = metadata.lead || "Lead I";
    return {
      samples: vals,
      leads12: null,
      matrixByChannel: [vals],
      samplingRateHz: fs,
      durationSec: vals.length / fs,
      formatName: "apple_health",
      metadata,
      channelNames: [leadLabel],
      selectedChannel: 0,
    };
  }

  // 2) Generic CSV / TSV / Space-delimited waveform table
  const delim = detectDelimiter(nonEmpty);
  const rows = nonEmpty
    .map((line) =>
      delim === " " ? line.split(/\s+/).filter(Boolean) : splitDelimitedLine(line, delim).filter((c) => c !== "")
    )
    .filter((r) => r.length > 0);

  const allowEu = delim === ";";
  const row0Nums = rows[0].map((c) => tryParseFloat(c, allowEu));
  let headers: string[] | null = null;
  let bodyRows = rows;
  if (row0Nums.some((v) => v === null) && rows.length > 1) {
    headers = rows[0];
    bodyRows = rows.slice(1);
  }

  // Single-row or multi-token flat list
  if (bodyRows.length <= 3 && Math.max(...bodyRows.map((r) => r.length)) >= 200 && !headers) {
    const flat: number[] = [];
    for (const r of bodyRows) {
      for (const c of r) {
        const v = tryParseFloat(c, allowEu);
        if (v !== null) flat.push(v);
      }
    }
    if (flat.length < 200) {
      throw new Error("心电文件中有效采样点不足 200 个。");
    }
    return {
      samples: flat,
      leads12: null,
      matrixByChannel: [flat],
      samplingRateHz: defaultFs,
      durationSec: flat.length / defaultFs,
      formatName: "csv_single",
      metadata: {},
      channelNames: ["Lead I"],
      selectedChannel: 0,
    };
  }

  const targetCols = Math.max(...bodyRows.slice(0, 20).map((r) => r.length), 1);
  const numericRows: number[][] = [];
  for (const r of bodyRows) {
    if (r.length < targetCols) continue;
    const parsed: number[] = [];
    let ok = true;
    for (let c = 0; c < targetCols; c++) {
      const v = tryParseFloat(r[c], allowEu);
      if (v === null) {
        ok = false;
        break;
      }
      parsed.push(v);
    }
    if (ok) numericRows.push(parsed);
  }

  if (numericRows.length < 200) {
    throw new Error(`仅解析出 ${numericRows.length} 行有效波形数据，至少需要 200 个采样点。`);
  }

  const nSamples = numericRows.length;
  const colNames =
    headers && headers.length >= targetCols
      ? headers.slice(0, targetCols)
      : Array.from({ length: targetCols }, (_, i) => `Ch ${i + 1}`);

  // Build column arrays
  const cols: number[][] = Array.from({ length: targetCols }, () => new Array<number>(nSamples));
  for (let r = 0; r < nSamples; r++) {
    for (let c = 0; c < targetCols; c++) {
      cols[c][r] = numericRows[r][c];
    }
  }

  // Check for all 12 standard leads
  const upperMap = new Map<string, number>();
  colNames.forEach((nm, idx) => upperMap.set(nm.trim().toUpperCase(), idx));
  if (LEAD_NAMES.every((ld) => upperMap.has(ld))) {
    const leads12 = LEAD_NAMES.map((ld) => cols[upperMap.get(ld)!]);
    return {
      samples: leads12[0],
      leads12,
      matrixByChannel: leads12,
      samplingRateHz: defaultFs,
      durationSec: nSamples / defaultFs,
      formatName: "csv_12lead",
      metadata: {},
      channelNames: [...LEAD_NAMES],
      selectedChannel: 0,
    };
  }

  // Check if col 0 is strictly monotonic time/index axis
  let fs = defaultFs;
  let sigStartCol = 0;
  let fmt: ParsedEcgData["formatName"] = targetCols === 1 ? "csv_single" : "csv_multi";
  if (targetCols >= 2) {
    const col0 = cols[0];
    let strictlyInc = true;
    const diffs: number[] = [];
    for (let i = 1; i < col0.length; i++) {
      const d = col0[i] - col0[i - 1];
      if (d <= 0) {
        strictlyInc = false;
        break;
      }
      diffs.push(d);
    }
    if (strictlyInc && diffs.length > 0) {
      const h0 = colNames[0].toLowerCase();
      const timeHeader = ["time", "sec", "ms", "ts", "sample", "idx", "index", "时间"].some((tok) =>
        h0.includes(tok)
      );
      if (timeHeader || targetCols === 2) {
        sigStartCol = 1;
        fmt = "csv_timeseries";
        const dt = median(diffs);
        const isIntIndex =
          Math.abs(dt - 1.0) < 1e-4 &&
          Math.abs(col0[0] - Math.round(col0[0])) < 1e-4 &&
          diffs.slice(0, 50).every((d) => Math.abs(d - 1.0) < 1e-4);
        if (h0.includes("ms") && dt > 0) {
          fs = Math.round((1000 / dt) * 100) / 100;
        } else if (!isIntIndex && dt >= 0.0001 && dt <= 0.05) {
          fs = Math.round((1 / dt) * 100) / 100;
        }
      }
    }
  }

  const matrixByChannel = cols.slice(sigStartCol);
  const channelNames = colNames.slice(sigStartCol);
  return {
    samples: matrixByChannel[0],
    leads12: null,
    matrixByChannel,
    samplingRateHz: fs,
    durationSec: nSamples / fs,
    formatName: fmt,
    metadata: {},
    channelNames,
    selectedChannel: 0,
  };
}

export function extractWindow10s(
  signal1d: number[],
  fs: number,
  startSec = 0,
  targetFs = 100,
  targetLen = 1000
): number[] {
  const effFs = fs > 0 ? fs : targetFs;
  const winLen = Math.max(1, Math.round(10 * effFs));
  let segment: Float64Array;

  if (signal1d.length > winLen) {
    const maxStart = signal1d.length - winLen;
    const startIdx = Math.max(0, Math.min(Math.round(startSec * effFs), maxStart));
    segment = Float64Array.from(signal1d.slice(startIdx, startIdx + winLen));
  } else {
    segment = Float64Array.from(signal1d);
  }

  if (effFs > targetFs * 1.1) {
    const k = Math.max(1, Math.round(effFs / targetFs));
    if (k > 1 && segment.length > k * 2) {
      const smoothed = new Float64Array(segment.length);
      const half = Math.floor(k / 2);
      for (let i = 0; i < segment.length; i++) {
        let sum = 0;
        for (let j = 0; j < k; j++) {
          const idx = Math.max(0, Math.min(segment.length - 1, i + j - half));
          sum += segment[idx];
        }
        smoothed[i] = sum / k;
      }
      segment = smoothed;
    }
  }

  if (segment.length === targetLen) {
    return Array.from(segment);
  }

  const out = new Array<number>(targetLen);
  const scale = (segment.length - 1) / Math.max(1, targetLen - 1);
  for (let i = 0; i < targetLen; i++) {
    const pos = i * scale;
    const i0 = Math.floor(pos);
    const i1 = Math.min(segment.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = (1 - frac) * segment[i0] + frac * segment[i1];
  }
  return out;
}
