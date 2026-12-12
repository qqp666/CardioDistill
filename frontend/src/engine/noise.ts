import type { NoiseType } from "../types";
import { bandpassZeroPhase } from "./signalMetrics";

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function uniform(rng: () => number, lo: number, hi: number): number {
  return lo + (hi - lo) * rng();
}

function gaussian(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function stdDev(arr: Float64Array): number {
  let m = 0;
  for (let i = 0; i < arr.length; i++) m += arr[i];
  m /= arr.length;
  let v = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - m;
    v += d * d;
  }
  return Math.sqrt(v / arr.length);
}

function generateNoise1D(length: number, noiseType: NoiseType, fs: number, rng: () => number): Float64Array {
  const out = new Float64Array(length);
  if (noiseType === "baseline_wander") {
    const f1 = uniform(rng, 0.15, 0.25);
    const f2 = uniform(rng, 0.28, 0.38);
    const p1 = uniform(rng, 0, 2 * Math.PI);
    const p2 = uniform(rng, 0, 2 * Math.PI);
    for (let i = 0; i < length; i++) {
      const t = i / fs;
      out[i] = Math.sin(2 * Math.PI * f1 * t + p1) + 0.6 * Math.sin(2 * Math.PI * f2 * t + p2);
    }
    return out;
  }

  if (noiseType === "emg") {
    const white = new Float64Array(length);
    for (let i = 0; i < length; i++) white[i] = gaussian(rng);
    const hf = bandpassZeroPhase(white, 20.0, 45.0, fs);
    const burstCenter = uniform(rng, 0.2, 0.8) * length;
    const burstWidth = Math.max(1.0, uniform(rng, 0.08, 0.22) * length);
    for (let i = 0; i < length; i++) {
      const env = 0.4 + 1.2 * Math.exp(-0.5 * ((i - burstCenter) / burstWidth) ** 2);
      out[i] = hf[i] * env;
    }
    return out;
  }

  if (noiseType === "powerline_50hz") {
    const p1 = uniform(rng, 0, 2 * Math.PI);
    const p2 = uniform(rng, 0, 2 * Math.PI);
    const fMain = uniform(rng, 49.4, 49.8);
    const fSide = 48.5;
    for (let i = 0; i < length; i++) {
      const t = i / fs;
      const ampMod = 1.0 + 0.25 * Math.sin(2 * Math.PI * 0.4 * t + p2);
      out[i] = ampMod * (Math.sin(2 * Math.PI * fMain * t + p1) + 0.35 * Math.sin(2 * Math.PI * fSide * t + p2));
    }
    return out;
  }

  if (noiseType === "combined") {
    const bw = generateNoise1D(length, "baseline_wander", fs, rng);
    const emg = generateNoise1D(length, "emg", fs, rng);
    const pl = generateNoise1D(length, "powerline_50hz", fs, rng);
    const sBw = Math.max(stdDev(bw), 1e-8);
    const sEmg = Math.max(stdDev(emg), 1e-8);
    const sPl = Math.max(stdDev(pl), 1e-8);
    for (let i = 0; i < length; i++) {
      out[i] = 0.45 * (bw[i] / sBw) + 0.35 * (emg[i] / sEmg) + 0.2 * (pl[i] / sPl);
    }
    return out;
  }

  return out;
}

export function injectWearableNoise(
  ecg: number[],
  noiseType: NoiseType,
  snrDb: number | null,
  fs = 100,
  seed = 42
): number[] {
  if (noiseType === "none" || snrDb === null) {
    return [...ecg];
  }
  const n = ecg.length;
  const sig = Float64Array.from(ecg);
  const sigStd = stdDev(sig);
  if (sigStd < 1e-8) return [...ecg];

  const rng = mulberry32(seed);
  const noise = generateNoise1D(n, noiseType, fs, rng);
  let mean = 0;
  for (let i = 0; i < n; i++) mean += noise[i];
  mean /= n;
  for (let i = 0; i < n; i++) noise[i] -= mean;
  const noiseStd = stdDev(noise);
  if (noiseStd < 1e-8) return [...ecg];

  const snrLinearAmp = Math.pow(10, snrDb / 20);
  const scale = sigStd / snrLinearAmp / noiseStd;
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    out[i] = sig[i] + noise[i] * scale;
  }
  return out;
}
