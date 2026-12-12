import type { SignalMetrics } from "../types";

interface BiquadCoeffs {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

function makeLowpassBiquad(fc: number, fs: number, q = 0.70710678): BiquadCoeffs {
  const w0 = (2 * Math.PI * Math.min(fc, fs * 0.48)) / fs;
  const cosw0 = Math.cos(w0);
  const sinw0 = Math.sin(w0);
  const alpha = sinw0 / (2 * q);
  const a0 = 1 + alpha;
  return {
    b0: ((1 - cosw0) / 2) / a0,
    b1: (1 - cosw0) / a0,
    b2: ((1 - cosw0) / 2) / a0,
    a1: (-2 * cosw0) / a0,
    a2: (1 - alpha) / a0,
  };
}

function makeHighpassBiquad(fc: number, fs: number, q = 0.70710678): BiquadCoeffs {
  const w0 = (2 * Math.PI * Math.max(0.1, fc)) / fs;
  const cosw0 = Math.cos(w0);
  const sinw0 = Math.sin(w0);
  const alpha = sinw0 / (2 * q);
  const a0 = 1 + alpha;
  return {
    b0: ((1 + cosw0) / 2) / a0,
    b1: (-(1 + cosw0)) / a0,
    b2: ((1 + cosw0) / 2) / a0,
    a1: (-2 * cosw0) / a0,
    a2: (1 - alpha) / a0,
  };
}

function applyBiquadDirect(x: Float64Array, c: BiquadCoeffs): Float64Array {
  const y = new Float64Array(x.length);
  let x1 = x[0] || 0;
  let x2 = x1;
  let y1 = 0;
  let y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const x0 = x[i];
    const y0 = c.b0 * x0 + c.b1 * x1 + c.b2 * x2 - c.a1 * y1 - c.a2 * y2;
    y[i] = y0;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
  }
  return y;
}

function filtfiltBiquad(x: Float64Array, c: BiquadCoeffs): Float64Array {
  const fwd = applyBiquadDirect(x, c);
  const revIn = new Float64Array(fwd.length);
  for (let i = 0; i < fwd.length; i++) {
    revIn[i] = fwd[fwd.length - 1 - i];
  }
  const bwd = applyBiquadDirect(revIn, c);
  const out = new Float64Array(bwd.length);
  for (let i = 0; i < bwd.length; i++) {
    out[i] = bwd[bwd.length - 1 - i];
  }
  return out;
}

export function bandpassZeroPhase(x: Float64Array, lowHz: number, highHz: number, fs: number): Float64Array {
  const hp = makeHighpassBiquad(lowHz, fs);
  const lp = makeLowpassBiquad(highHz, fs);
  return filtfiltBiquad(filtfiltBiquad(x, hp), lp);
}

function percentile(arr: Float64Array, p: number): number {
  const sorted = Float64Array.from(arr).sort();
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((p / 100) * (sorted.length - 1))));
  return sorted[idx];
}

function variance(arr: Float64Array): number {
  if (arr.length === 0) return 0;
  let mean = 0;
  for (let i = 0; i < arr.length; i++) mean += arr[i];
  mean /= arr.length;
  let v = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - mean;
    v += d * d;
  }
  return v / arr.length;
}

function medianSorted(arr: number[]): number {
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? 0.5 * (s[mid - 1] + s[mid]) : s[mid];
}

export function analyzeEcgSignal(lead1: number[], fs = 100): SignalMetrics {
  const n = lead1.length;
  if (n < fs * 2) {
    throw new Error(`ECG 信号过短 (${n} 样本)`);
  }

  const med = medianSorted(lead1);
  const centered = new Float64Array(n);
  for (let i = 0; i < n; i++) centered[i] = lead1[i] - med;

  const stdVal = Math.sqrt(variance(centered));
  if (stdVal < 1e-6) {
    return {
      r_peaks: [],
      heart_rate_bpm: 0,
      rr_mean_ms: 0,
      sdnn_ms: 0,
      rmssd_ms: 0,
      signal_quality: "poor",
      estimated_snr_db: 0,
    };
  }

  const filtered = bandpassZeroPhase(centered, 5.0, 15.0, fs);
  const squared = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const d = i === 0 ? 0 : filtered[i] - filtered[i - 1];
    squared[i] = d * d;
  }

  const win = Math.max(Math.round(0.15 * fs), 3);
  const half = Math.floor(win / 2);
  const mwa = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    let cnt = 0;
    for (let k = -half; k <= half; k++) {
      const idx = i + k;
      if (idx >= 0 && idx < n) {
        s += squared[idx];
        cnt++;
      }
    }
    mwa[i] = s / Math.max(1, cnt);
  }

  const p98 = percentile(mwa, 98);
  const heightThresh = Math.max(0.25 * p98, 1e-8);
  const minDist = Math.max(Math.round(0.32 * fs), 1);

  const candidates: number[] = [];
  for (let i = 1; i < n - 1; i++) {
    if (mwa[i] >= heightThresh && mwa[i] >= mwa[i - 1] && mwa[i] >= mwa[i + 1]) {
      if (candidates.length === 0 || i - candidates[candidates.length - 1] >= minDist) {
        candidates.push(i);
      } else if (mwa[i] > mwa[candidates[candidates.length - 1]]) {
        candidates[candidates.length - 1] = i;
      }
    }
  }

  const searchRad = Math.max(Math.round(0.08 * fs), 4);
  const refinedPeaks: number[] = [];
  for (const p of candidates) {
    const left = Math.max(0, p - searchRad);
    const right = Math.min(n - 1, p + searchRad);
    let bestIdx = left;
    let bestAmp = -1;
    for (let j = left; j <= right; j++) {
      const amp = Math.abs(centered[j]);
      if (amp > bestAmp) {
        bestAmp = amp;
        bestIdx = j;
      }
    }
    if (refinedPeaks.length === 0 || bestIdx - refinedPeaks[refinedPeaks.length - 1] >= minDist) {
      refinedPeaks.push(bestIdx);
    }
  }

  let rrMean = 0;
  let hrBpm = 0;
  let sdnn = 0;
  let rmssd = 0;
  if (refinedPeaks.length >= 2) {
    const rrAll: number[] = [];
    for (let i = 1; i < refinedPeaks.length; i++) {
      rrAll.push(((refinedPeaks[i] - refinedPeaks[i - 1]) / fs) * 1000);
    }
    const valid = rrAll.filter((v) => v >= 280 && v <= 2200);
    const rrUse = valid.length > 0 ? valid : rrAll;
    rrMean = rrUse.reduce((a, b) => a + b, 0) / rrUse.length;
    hrBpm = rrMean > 0 ? 60000 / rrMean : 0;
    if (rrUse.length >= 2) {
      let s2 = 0;
      for (const v of rrUse) s2 += (v - rrMean) ** 2;
      sdnn = Math.sqrt(s2 / (rrUse.length - 1));

      let d2 = 0;
      for (let i = 1; i < rrUse.length; i++) {
        d2 += (rrUse[i] - rrUse[i - 1]) ** 2;
      }
      rmssd = Math.sqrt(d2 / (rrUse.length - 1));
    }
  }

  const inBand = bandpassZeroPhase(centered, 0.67, 35.0, fs);
  const residual = new Float64Array(n);
  for (let i = 0; i < n; i++) residual[i] = centered[i] - inBand[i];
  const snrEst = 10 * Math.log10((variance(inBand) + 1e-8) / (variance(residual) + 1e-8));

  let quality: SignalMetrics["signal_quality"] = "poor";
  if (refinedPeaks.length >= 4 && snrEst >= 8.0 && hrBpm >= 35 && hrBpm <= 190) {
    quality = "good";
  } else if (refinedPeaks.length >= 2 && snrEst >= 3.0) {
    quality = "moderate";
  }

  return {
    r_peaks: refinedPeaks,
    heart_rate_bpm: Math.round(hrBpm * 10) / 10,
    rr_mean_ms: Math.round(rrMean * 10) / 10,
    sdnn_ms: Math.round(sdnn * 10) / 10,
    rmssd_ms: Math.round(rmssd * 10) / 10,
    signal_quality: quality,
    estimated_snr_db: Math.round(snrEst * 100) / 100,
  };
}
