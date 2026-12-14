"""Generate CardioDistill's teacher-ready showcase pack:
1. Live 1440x900 CDP captures across PyTorch Workbench & pure-browser Offline ONNX Apple Watch CSV mode.
2. 6 crisp PNG screenshots + 3 smooth animated GIFs in docs/assets/.
3. Neural Chinese voiceover (edge-tts) across 8 chapters + procedural ambient audio bed & chimes.
4. Edited 24fps 1280x720 explainer MP4 with Ken Burns motion, live ECG cold open, transitions,
   top chapter tracker, callout badges, and sample-accurate synced subtitles.
5. Clickable video poster card docs/assets/video-poster.png + chapter manifest docs/assets/video_chapters.json.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from typing import Any

import edge_tts
import imageio_ffmpeg
import numpy as np
import websockets
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS_ASSETS = REPO_ROOT / "docs" / "assets"
EXPORTS_DIR = REPO_ROOT / "exports"
FIGURES_DIR = REPO_ROOT / "paper" / "figures"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FPS = 24
SIZE = (1280, 720)
SR_AUDIO = 48000

CHAPTERS: list[dict[str, Any]] = [
    {
        "id": "01",
        "title": "开场痛点",
        "tag": "01 开场痛点",
        "narration": "欢迎来到 CardioDistill 开源心脏筛查工作台。穿戴设备只有单导联，在心肌梗死与传导障碍识别上存在天然空间信息缺口。我们通过置信度门控跨导联知识蒸馏，将模型压缩至 0.74 兆参数，CPU 仅 5.48 毫秒即可完成筛查。",
        "callout": "2.97M → 0.74M · 参数减 74.98%",
    },
    {
        "id": "02",
        "title": "门控双层蒸馏",
        "tag": "02 门控双层蒸馏",
        "narration": "训练阶段我们冻结 12 导联教师模型，同时对齐响应概率与非线性隐层特征。样本级置信度门控会动态降低教师错判样本的权重，部署时教师网络完全剥离，单导联学生不增加任何额外推理开销。",
        "callout": "门控权重 g_i ∈ [0.2, 1.0] · 零推理开销",
    },
    {
        "id": "03",
        "title": "实时监护归因",
        "tag": "03 实时监护归因",
        "narration": "进入液态玻璃实时监护舱，60 帧荧光扫频光标实时追踪单导联心电，洋红与暖琥珀双色一维热力光柱直观高亮异常区间，右上角支持一键切换 12 导联全景对照，并同步测算心率与心率变异性。",
        "callout": "1D Grad-CAM++ · 心率 68 BPM · 全程可解释",
    },
    {
        "id": "04",
        "title": "蒸馏解剖室",
        "tag": "04 蒸馏解剖室",
        "narration": "在蒸馏解剖室，12 路导联信号沿着注意力加权贝塞尔光束汇聚至学生节点。在 3 号心肌梗死病例上，单导联蒸馏置信度从 63.5% 跃升至 94.4%，点击任意类别条即可实时刷新热点区间。",
        "callout": "MI 置信度跃升 +30.9% (63.5% → 94.4%)",
    },
    {
        "id": "05",
        "title": "噪声压力测试",
        "tag": "05 噪声压力测试",
        "narration": "噪声实验室支持正负 0.2 dB 精准注入基线漂移、肌电突发、近奈奎斯特工频与多源复合干扰。同轴叠绘结合残差斜线阴影直观展示波形畸变，同时也诚实揭示极低信噪比下的高频混叠边界。",
        "callout": "±0.2 dB 精准校准 · 同轴残差阴影实时评估",
    },
    {
        "id": "06",
        "title": "离线手表导入",
        "tag": "06 离线手表导入",
        "narration": "为了真正服务普通用户，我们将模型导出为不到 3 兆的自包含 ONNX。浏览器通过 WebAssembly 本地离线推理，无需安装 Python。拖入 Apple Watch 心电 CSV，系统自动识别 512 赫兹并支持 10 秒滑窗秒级分析。",
        "callout": "零 Python 安装 · Apple Watch 512Hz · ~17ms",
    },
    {
        "id": "07",
        "title": "基准与消融",
        "tag": "07 基准与消融",
        "narration": "在两万一千多条零重叠样本的 3 随机种子基准上，CardioDistill 取得最高宏平均 F1 并降低跨种子方差 70%。消融实验证实置信度门控与 Lead II 导联的有效性，双导联更进一步弥补 63.5% 空间差距。",
        "callout": "3-Seed 方差 ↓70.6% · I+II 双导联 0.8852",
    },
    {
        "id": "08",
        "title": "开源复现",
        "tag": "08 开源复现",
        "narration": "开发者还可通过命令行一键筛查本地文件并输出结构化 JSON，全部 25 项自动化测试已纳入持续集成。仓库已内置权重、示例与课程论文。请注意，系统仅用于教学科研演示，不作任何临床诊断依据。",
        "callout": "25/25 Pytest 通过 · CLI + 论文 + 静态网页全开源",
    },
]


def _find_browser() -> str:
    for p in CHROME_CANDIDATES:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("No Chromium/Edge executable found on system.")


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = FONT_BOLD if bold else FONT_REG
    if os.path.isfile(path):
        return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _http_get_json(url: str) -> Any:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=3) as resp:
        return json.loads(resp.read().decode("utf-8"))


class CDPClient:
    def __init__(self, ws_url: str) -> None:
        self.ws_url = ws_url
        self._msg_id = 0
        self._ws: Any = None

    async def __aenter__(self) -> "CDPClient":
        self._ws = await websockets.connect(self.ws_url, max_size=32 * 1024 * 1024, proxy=None)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._ws is not None:
            await self._ws.close()

    async def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._msg_id += 1
        cid = self._msg_id
        payload = {"id": cid, "method": method, "params": params or {}}
        await self._ws.send(json.dumps(payload))
        while True:
            raw = await self._ws.recv()
            msg = json.loads(raw)
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error for {method}: {msg['error']}")
                return msg.get("result", {})

    async def eval_js(self, expression: str) -> Any:
        res = await self.call(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    async def screenshot_png(self) -> bytes:
        res = await self.call("Page.captureScreenshot", {"format": "png"})
        return base64.b64decode(res["data"])


async def _wait_for_js(cdp: CDPClient, condition_js: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if await cdp.eval_js(f"Boolean({condition_js})"):
            return
        await asyncio.sleep(0.15)
    raise TimeoutError(f"Timed out waiting for JS condition: {condition_js}")


async def _capture_frames(cdp: CDPClient, count: int, interval_s: float) -> list[Image.Image]:
    frames: list[Image.Image] = []
    for i in range(count):
        t0 = time.monotonic()
        raw = await cdp.screenshot_png()
        frames.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        if i + 1 < count:
            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(0.02, interval_s - elapsed))
    return frames


async def capture_browser_scenes(url: str) -> dict[str, list[Image.Image]]:
    targets = _http_get_json("http://127.0.0.1:9224/json/list")
    page_target = next((t for t in targets if t.get("type") == "page"), targets[0])
    ws_url = page_target["webSocketDebuggerUrl"]

    scenes: dict[str, list[Image.Image]] = {}

    async with CDPClient(ws_url) as cdp:
        await cdp.call("Page.enable")
        await cdp.call("Runtime.enable")
        await cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False},
        )
        await cdp.call("Page.navigate", {"url": url})
        await _wait_for_js(
            cdp,
            "document.querySelector('.bpm-value') && document.querySelector('.ecg-canvas') && !document.body.innerText.includes('推理中')",
            timeout_s=25.0,
        )
        await asyncio.sleep(1.0)

        # Scene 1: Real-Time Monitor View
        scenes["monitor"] = await _capture_frames(cdp, count=18, interval_s=0.12)

        # Scene 2: 12-Lead Panorama
        await cdp.eval_js(
            """(() => {
                const btns = Array.from(document.querySelectorAll('.hero-controls .seg-btn'));
                const target = btns.find(b => b.textContent.includes('12 导联'));
                if (target) target.click();
                return Boolean(target);
            })()"""
        )
        await _wait_for_js(cdp, "document.querySelectorAll('.grid-12lead canvas').length >= 12", timeout_s=10.0)
        await asyncio.sleep(0.5)
        scenes["lead12"] = await _capture_frames(cdp, count=8, interval_s=0.15)

        # Scene 3: Distillation Anatomy (including live focus class toggle)
        await cdp.eval_js(
            """(() => {
                const tabs = Array.from(document.querySelectorAll('.nav-tab'));
                const target = tabs.find(b => b.textContent.includes('蒸馏解剖'));
                if (target) target.click();
                return Boolean(target);
            })()"""
        )
        await _wait_for_js(cdp, "document.querySelector('.distill-canvas') && document.querySelector('.radar-svg')", timeout_s=10.0)
        await asyncio.sleep(0.9)
        distill_part1 = await _capture_frames(cdp, count=9, interval_s=0.13)
        await cdp.eval_js(
            """(() => {
                const rows = Array.from(document.querySelectorAll('.prob-row'));
                const sttc = rows.find(r => r.textContent.includes('STTC'));
                if (sttc) sttc.click();
                return Boolean(sttc);
            })()"""
        )
        await _wait_for_js(cdp, "!document.body.innerText.includes('推理中')", timeout_s=12.0)
        await asyncio.sleep(0.5)
        distill_part2 = await _capture_frames(cdp, count=9, interval_s=0.13)
        scenes["distill"] = distill_part1 + distill_part2

        # Scene 4: Wearable Noise Lab across 3 artifacts
        await cdp.eval_js(
            """(() => {
                const tabs = Array.from(document.querySelectorAll('.nav-tab'));
                const target = tabs.find(b => b.textContent.includes('噪声实验室'));
                if (target) target.click();
                return Boolean(target);
            })()"""
        )
        await _wait_for_js(cdp, "document.querySelector('.noise-compare-canvas') && document.querySelectorAll('.noise-tile').length >= 4", timeout_s=10.0)
        await asyncio.sleep(0.35)
        await cdp.eval_js("document.querySelectorAll('.noise-tile')[0].click()")
        await _wait_for_js(cdp, "!document.body.innerText.includes('推理中') && document.body.innerText.includes('dB')", timeout_s=12.0)
        await asyncio.sleep(0.55)
        scenes["noise_bw"] = await _capture_frames(cdp, count=8, interval_s=0.14)

        await cdp.eval_js("document.querySelectorAll('.noise-tile')[1].click()")
        await asyncio.sleep(0.2)
        await cdp.eval_js(
            """(() => {
                const inp = document.querySelector('.apple-range');
                if (!inp) return false;
                const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
                setter.call(inp, '3');
                inp.dispatchEvent(new Event('input', { bubbles: true }));
                inp.dispatchEvent(new Event('change', { bubbles: true }));
                return true;
            })()"""
        )
        await _wait_for_js(cdp, "document.body.innerText.includes('10 dB') && !document.body.innerText.includes('推理中')", timeout_s=15.0)
        await asyncio.sleep(0.65)
        scenes["noise_emg"] = await _capture_frames(cdp, count=8, interval_s=0.14)

        await cdp.eval_js("document.querySelectorAll('.noise-tile')[3].click()")
        await _wait_for_js(cdp, "!document.body.innerText.includes('推理中')", timeout_s=12.0)
        await asyncio.sleep(0.55)
        scenes["noise_comb"] = await _capture_frames(cdp, count=8, interval_s=0.14)

        # Scene 5: Switch to Offline ONNX mode + ImportModal (30s 512Hz Apple Watch CSV + 10s slider)
        await cdp.eval_js("document.querySelectorAll('.noise-tile')[1].click()")  # no-op wait safe before switching tab
        await cdp.eval_js(
            """(() => {
                const tabs = Array.from(document.querySelectorAll('.nav-tab'));
                const mon = tabs.find(b => b.textContent.includes('实时监护'));
                if (mon) mon.click();
                const pill = document.querySelector('.engine-pill');
                if (pill && pill.textContent.includes('PyTorch')) pill.click();
                return true;
            })()"""
        )
        await _wait_for_js(
            cdp,
            "document.body.innerText.includes('离线 ONNX') && !document.body.innerText.includes('推理中') && document.querySelector('.bpm-value')",
            timeout_s=25.0,
        )
        await asyncio.sleep(0.5)

        await cdp.eval_js(
            """(() => {
                const btns = Array.from(document.querySelectorAll('.nav-actions .glass-btn'));
                const imp = btns.find(b => b.textContent.includes('导入波形'));
                if (imp) imp.click();
                return Boolean(imp);
            })()"""
        )
        await _wait_for_js(cdp, "Boolean(document.querySelector('.import-modal'))", timeout_s=8.0)
        await asyncio.sleep(0.35)
        modal_frames: list[Image.Image] = await _capture_frames(cdp, count=2, interval_s=0.25)

        await cdp.eval_js(
            """(() => {
                const btn = document.querySelector('.import-quick-actions button');
                if (btn) btn.click();
                return Boolean(btn);
            })()"""
        )
        await _wait_for_js(
            cdp,
            "document.body.innerText.includes('15,360') && Boolean(document.querySelector('.import-preview-canvas'))",
            timeout_s=12.0,
        )
        await asyncio.sleep(0.45)
        modal_frames.extend(await _capture_frames(cdp, count=4, interval_s=0.22))

        for pos in ("2.5", "5"):
            await cdp.eval_js(
                f"""(() => {{
                    const slider = document.querySelector('.import-field-wide input[type="range"]');
                    if (!slider) return false;
                    const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
                    setter.call(slider, '{pos}');
                    slider.dispatchEvent(new Event('input', {{ bubbles: true }}));
                    slider.dispatchEvent(new Event('change', {{ bubbles: true }}));
                    return true;
                }})()"""
            )
            await asyncio.sleep(0.3)
            modal_frames.extend(await _capture_frames(cdp, count=2, interval_s=0.22))
        scenes["offline_modal"] = modal_frames

        await cdp.eval_js(
            """(() => {
                const applyBtn = document.querySelector('.import-modal-foot .glass-btn.primary');
                if (applyBtn) applyBtn.click();
                return Boolean(applyBtn);
            })()"""
        )
        await _wait_for_js(
            cdp,
            "!document.querySelector('.import-modal') && document.body.innerText.includes('CUSTOM-1L') && !document.body.innerText.includes('推理中')",
            timeout_s=18.0,
        )
        await asyncio.sleep(0.85)
        scenes["offline_aw"] = await _capture_frames(cdp, count=14, interval_s=0.14)

    return scenes


def _save_screenshots(scenes: dict[str, list[Image.Image]]) -> None:
    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
    mapping = {
        "workbench-monitor.png": scenes["monitor"][6],
        "workbench-12lead.png": scenes["lead12"][3],
        "workbench-distill.png": scenes["distill"][5],
        "workbench-noiselab.png": scenes["noise_emg"][4],
        "workbench-import.png": scenes["offline_modal"][-1],
        "workbench-offline-aw.png": scenes["offline_aw"][5],
    }
    for name, img in mapping.items():
        out = DOCS_ASSETS / name
        img.save(out, format="PNG", optimize=True)
        print(f"[media] Screenshot saved: {out.name} ({out.stat().st_size / 1024:.1f} KB)")


def _save_gif(sequence: list[tuple[Image.Image, int]], dst_path: pathlib.Path, size_candidates: list[tuple[int, int]], max_mb: float) -> None:
    for size in size_candidates:
        resized = [
            im.resize(size, Image.Resampling.LANCZOS).quantize(colors=144, method=Image.Quantize.FASTOCTREE)
            for im, _ in sequence
        ]
        durations = [d for _, d in sequence]
        resized[0].save(
            dst_path,
            save_all=True,
            append_images=resized[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        mb = dst_path.stat().st_size / 1048576
        print(f"[media] GIF built: {dst_path.name} ({size[0]}x{size[1]}, {len(resized)} frames, {mb:.2f} MB)")
        if mb <= max_mb:
            return


def _build_all_gifs(scenes: dict[str, list[Image.Image]]) -> None:
    # 1) Full workbench tour GIF
    seq_full: list[tuple[Image.Image, int]] = []
    for seg_key, step, end_hold in [
        ("monitor", 3, 750),
        ("lead12", 2, 750),
        ("distill", 3, 850),
        ("noise_emg", 2, 750),
        ("offline_aw", 2, 950),
    ]:
        arr = scenes[seg_key][::step]
        for idx, im in enumerate(arr):
            seq_full.append((im, end_hold if idx == len(arr) - 1 else 150))
    _save_gif(seq_full, DOCS_ASSETS / "workbench-demo.gif", [(960, 600), (860, 538), (760, 475)], max_mb=3.8)

    # 2) Dedicated Apple Watch Offline Import GIF
    seq_aw: list[tuple[Image.Image, int]] = []
    for idx, im in enumerate(scenes["offline_modal"]):
        seq_aw.append((im, 700 if idx == len(scenes["offline_modal"]) - 1 else 360))
    aw_tail = scenes["offline_aw"][::2]
    for idx, im in enumerate(aw_tail):
        seq_aw.append((im, 1000 if idx == len(aw_tail) - 1 else 160))
    _save_gif(seq_aw, DOCS_ASSETS / "apple-watch-import.gif", [(900, 562), (800, 500)], max_mb=2.6)

    # 3) Dedicated Noise Lab Stress GIF
    seq_noise: list[tuple[Image.Image, int]] = []
    for seg_key in ("noise_bw", "noise_emg", "noise_comb"):
        arr = scenes[seg_key][::2]
        for idx, im in enumerate(arr):
            seq_noise.append((im, 700 if idx == len(arr) - 1 else 170))
    _save_gif(seq_noise, DOCS_ASSETS / "noise-stress-demo.gif", [(900, 562), (800, 500)], max_mb=2.6)


def _subdivide_event_to_tokens(text: str, start_s: float, end_s: float) -> list[dict[str, Any]]:
    """Split coarse sentence events into word/short-clause tokens if Edge TTS emitted sentences."""
    clean = text.strip()
    if not clean:
        return []
    parts = [p for p in re.findall(r"[A-Za-z0-9.%+-]+|[\u4e00-\u9fff]{1,2}|[，。；：、！？,.!?]", clean) if p.strip()]
    if len(parts) <= 1:
        return [{"text": clean, "start": start_s, "end": max(start_s + 0.08, end_s)}]
    dur = max(0.08, end_s - start_s)
    weights = [max(0.6, len(p) * (0.45 if p.isascii() else 1.0)) for p in parts]
    total_w = sum(weights)
    tokens: list[dict[str, Any]] = []
    cur = start_s
    for p, w in zip(parts, weights):
        dt = dur * (w / total_w)
        tokens.append({"text": p, "start": cur, "end": cur + dt})
        cur += dt
    return tokens


async def _synthesize_tts_async(cache_dir: pathlib.Path, force_refresh: bool = False) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    voices = ("zh-CN-YunxiNeural", "zh-CN-XiaoxiaoNeural")
    results: list[dict[str, Any]] = []
    for ch in CHAPTERS:
        mp3_path = cache_dir / f"ch_{ch['id']}.mp3"
        words_path = cache_dir / f"ch_{ch['id']}_words.json"
        if (
            not force_refresh
            and mp3_path.exists()
            and mp3_path.stat().st_size > 1000
            and words_path.exists()
        ):
            words = json.loads(words_path.read_text(encoding="utf-8"))
            if words:
                results.append({"id": ch["id"], "mp3": mp3_path, "words": words})
                continue

        last_err: Exception | None = None
        captured_words: list[dict[str, Any]] = []
        for v in voices:
            try:
                comm = edge_tts.Communicate(ch["narration"], voice=v, rate="+6%", boundary="WordBoundary")
                raw_events: list[dict[str, Any]] = []
                with mp3_path.open("wb") as fp:
                    async for chunk in comm.stream():
                        ctype = chunk.get("type")
                        if ctype == "audio":
                            fp.write(chunk["data"])
                        elif ctype in ("WordBoundary", "SentenceBoundary"):
                            s = float(chunk["offset"]) / 1e7
                            d = float(chunk["duration"]) / 1e7
                            raw_events.append({"text": str(chunk["text"]), "start": s, "end": s + d})
                captured_words = []
                for ev in raw_events:
                    if len(ev["text"]) > 5 and not ev["text"].isascii():
                        captured_words.extend(_subdivide_event_to_tokens(ev["text"], ev["start"], ev["end"]))
                    else:
                        captured_words.append(ev)
                if not captured_words:
                    raise RuntimeError("No WordBoundary/SentenceBoundary events received.")
                words_path.write_text(json.dumps(captured_words, ensure_ascii=False, indent=2), encoding="utf-8")
                last_err = None
                break
            except Exception as err:
                last_err = err
        if last_err is not None or not mp3_path.exists():
            raise RuntimeError(f"Failed TTS for chapter {ch['id']}: {last_err}")
        results.append({"id": ch["id"], "mp3": mp3_path, "words": captured_words})
    return results


def _probe_and_decode_audio(ffmpeg_exe: str, mp3_path: pathlib.Path, wav_path: pathlib.Path) -> tuple[np.ndarray, float, float]:
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(mp3_path),
        "-ac",
        "1",
        "-ar",
        str(SR_AUDIO),
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    trim_lead_sec = 0.0
    nz = np.flatnonzero(np.abs(pcm) > 0.004)
    if nz.size > 0:
        lo = max(0, int(nz[0]) - int(0.06 * SR_AUDIO))
        hi = min(pcm.size, int(nz[-1]) + int(0.16 * SR_AUDIO))
        trim_lead_sec = float(lo) / float(SR_AUDIO)
        pcm = pcm[lo:hi]
    return pcm, float(pcm.size) / float(SR_AUDIO), trim_lead_sec


def _group_word_cues(words: list[dict[str, Any]], max_units: int = 23) -> list[dict[str, Any]]:
    """Group word tokens into crisp real-time subtitle lines breaking on punctuation or length."""
    lines: list[dict[str, Any]] = []
    cur_tokens: list[dict[str, Any]] = []
    cur_units = 0.0
    stop_punct = set("，。；：！？,.!?")

    def flush() -> None:
        nonlocal cur_tokens, cur_units
        if not cur_tokens:
            return
        # Clean punctuation spacing and strip trailing period/comma on display
        display_tokens = [dict(t) for t in cur_tokens]
        while display_tokens and display_tokens[-1]["text"] in ("，", "。", ",", ".", "；", ";"):
            display_tokens.pop()
        if display_tokens:
            lines.append(
                {
                    "start": float(display_tokens[0]["start"]),
                    "end": float(display_tokens[-1]["end"]),
                    "tokens": display_tokens,
                }
            )
        cur_tokens = []
        cur_units = 0.0

    for tok in words:
        txt = str(tok["text"]).strip()
        if not txt:
            continue
        is_punct = txt in stop_punct or txt in ("、",)
        u = 0.4 if is_punct else (len(txt) * 0.62 if txt.isascii() else float(len(txt)))
        if cur_tokens and not is_punct and (cur_units + u > max_units):
            flush()
        cur_tokens.append({"text": txt, "start": float(tok["start"]), "end": float(tok["end"])})
        cur_units += u
        if txt in stop_punct:
            flush()
    flush()
    return lines


def _synth_ambient_audio(total_samples: int, chapter_starts_samples: list[int]) -> np.ndarray:
    """Warm, low-volume ambient chord pad + subtle chapter transition chimes (stereo)."""
    t = np.arange(total_samples, dtype=np.float64) / float(SR_AUDIO)
    # Slow warm chord progression: Cmaj9 -> Fmaj7 -> Am9 -> G6
    freqs_l = [130.81, 196.00, 293.66]
    freqs_r = [130.81, 246.94, 329.63]
    l_ch = np.zeros(total_samples, dtype=np.float64)
    r_ch = np.zeros(total_samples, dtype=np.float64)

    breathe = 0.72 + 0.28 * np.sin(2.0 * np.pi * 0.11 * t)
    for idx, (fl, fr) in enumerate(zip(freqs_l, freqs_r)):
        l_ch += (0.55 / (idx + 1)) * np.sin(2.0 * np.pi * fl * t + 0.4 * idx)
        r_ch += (0.55 / (idx + 1)) * np.sin(2.0 * np.pi * fr * t + 0.9 * idx)
    l_ch *= breathe
    r_ch *= breathe

    # Subtle soft bell chime at each chapter entry
    chime_len = int(0.9 * SR_AUDIO)
    ct = np.arange(chime_len, dtype=np.float64) / float(SR_AUDIO)
    chime_wave = (
        0.38 * np.sin(2.0 * np.pi * 587.33 * ct)
        + 0.22 * np.sin(2.0 * np.pi * 880.00 * ct)
    ) * np.exp(-ct * 5.2) * np.minimum(1.0, ct / 0.015)

    for s_idx in chapter_starts_samples:
        end_idx = min(total_samples, s_idx + chime_len)
        seg_n = end_idx - s_idx
        if seg_n > 0:
            l_ch[s_idx:end_idx] += chime_wave[:seg_n] * 0.55
            r_ch[s_idx:end_idx] += chime_wave[:seg_n] * 0.55

    # Gentle fade in/out over first/last 0.8s
    fade_n = min(int(0.8 * SR_AUDIO), total_samples // 4)
    if fade_n > 0:
        ramp = np.linspace(0.0, 1.0, fade_n)
        l_ch[:fade_n] *= ramp
        r_ch[:fade_n] *= ramp
        l_ch[-fade_n:] *= ramp[::-1]
        r_ch[-fade_n:] *= ramp[::-1]

    stereo = np.stack([l_ch, r_ch], axis=1)
    return stereo.astype(np.float32)


def _draw_top_chapter_bar(frame: Image.Image, active_idx: int, global_progress: float) -> None:
    draw = ImageDraw.Draw(frame, "RGBA")
    w, _ = frame.size
    bar_h = 38
    draw.rectangle((0, 0, w, bar_h), fill=(18, 20, 28, 222))
    # Subtle continuous progress underline
    draw.rectangle((0, bar_h - 3, w, bar_h), fill=(255, 255, 255, 34))
    draw.rectangle((0, bar_h - 3, int(w * max(0.0, min(1.0, global_progress))), bar_h), fill=(0, 132, 255, 255))

    font_item = _load_font(13, bold=True)
    slot_w = (w - 32) / len(CHAPTERS)
    for i, ch in enumerate(CHAPTERS):
        x0 = int(16 + i * slot_w)
        x1 = int(x0 + slot_w - 6)
        is_active = i == active_idx
        is_done = i < active_idx
        bg = (0, 113, 227, 230) if is_active else ((45, 52, 68, 185) if is_done else (32, 36, 46, 130))
        fg = (255, 255, 255, 255) if (is_active or is_done) else (182, 188, 202, 210)
        draw.rounded_rectangle((x0, 5, x1, bar_h - 7), radius=8, fill=bg)
        label = f"{ch['id']} {ch['title']}"
        tb = draw.textbbox((0, 0), label, font=font_item)
        tw = tb[2] - tb[0]
        tx = x0 + max(6, (x1 - x0 - tw) // 2)
        draw.text((tx, 9), label, font=font_item, fill=fg)


def _pick_active_line(lines: list[dict[str, Any]], t_speech: float) -> dict[str, Any] | None:
    if not lines:
        return None
    for idx, ln in enumerate(lines):
        next_start = lines[idx + 1]["start"] if idx + 1 < len(lines) else ln["end"] + 999.0
        if t_speech < next_start:
            return ln
    return lines[-1]


def _overlay_caption_and_callout(
    frame: Image.Image,
    chapter: dict[str, Any],
    active_line: dict[str, Any] | None,
    t_speech: float,
    active_idx: int,
    global_progress: float,
    callout_progress: float,
) -> Image.Image:
    out = frame.convert("RGBA")
    _draw_top_chapter_bar(out, active_idx, global_progress)
    draw = ImageDraw.Draw(out, "RGBA")
    w, h = out.size

    # Top-right floating spotlight callout pill with subtle slide-in
    callout_text = str(chapter["callout"])
    font_call = _load_font(16, bold=True)
    cb = draw.textbbox((0, 0), callout_text, font=font_call)
    cw = (cb[2] - cb[0]) + 32
    ease = 1.0 - (1.0 - min(1.0, callout_progress * 3.2)) ** 3
    cx = int(w - cw - 24 + (1.0 - ease) * 60)
    cy = 50
    draw.rounded_rectangle((cx, cy, cx + cw, cy + 36), radius=12, fill=(255, 45, 85, 226), outline=(255, 255, 255, 110), width=1)
    draw.text((cx + 16, cy + 7), callout_text, font=font_call, fill=(255, 255, 255, 255))

    # Lower-third frosted glass real-time karaoke subtitle bar
    font_tag = _load_font(16, bold=True)
    font_sub = _load_font(23, bold=True)
    tag = chapter["tag"]

    bar_h = 62
    mx = 32
    y1 = h - bar_h - 14
    y2 = h - 14
    draw.rounded_rectangle((mx, y1, w - mx, y2), radius=16, fill=(16, 18, 25, 224), outline=(255, 255, 255, 62), width=1)

    tb = draw.textbbox((0, 0), tag, font=font_tag)
    tag_w = (tb[2] - tb[0]) + 36
    draw.rounded_rectangle((mx + 12, y1 + 14, mx + 12 + tag_w, y2 - 14), radius=10, fill=(0, 113, 227, 238))
    # Subtle live speaking dot
    pulse = 0.55 + 0.45 * math.sin(t_speech * 8.0)
    draw.ellipse((mx + 22, y1 + 27, mx + 30, y1 + 35), fill=(82, 235, 148, int(170 + 85 * pulse)))
    draw.text((mx + 35, y1 + 19), tag, font=font_tag, fill=(255, 255, 255, 255))

    if active_line and active_line["tokens"]:
        tokens = active_line["tokens"]
        # Build spaced token strings so ASCII words separate cleanly from CJK
        render_items: list[tuple[str, float, float]] = []
        for idx, tok in enumerate(tokens):
            txt = tok["text"]
            prefix = ""
            if idx > 0:
                prev_t = tokens[idx - 1]["text"]
                if (prev_t.isascii() and prev_t[-1].isalnum() and not txt.isascii()) or (
                    not prev_t.isascii() and txt.isascii() and txt[0].isalnum()
                ) or (prev_t.isascii() and txt.isascii() and txt[0].isalnum()):
                    prefix = " "
            render_items.append((prefix + txt, tok["start"], tok["end"]))

        total_tw = sum(draw.textlength(s, font=font_sub) for s, _, _ in render_items)
        avail_left = mx + 12 + tag_w + 18
        avail_right = w - mx - 18
        tx = max(float(avail_left), avail_left + max(0.0, (avail_right - avail_left - total_tw) * 0.5))
        ty = y1 + 15
        for seg_str, w_s, w_e in render_items:
            if t_speech >= w_s and t_speech <= w_e:
                col = (255, 214, 10, 255)  # Currently spoken word: gold highlight
            elif t_speech > w_e:
                col = (255, 255, 255, 255)  # Already spoken: crisp bright white
            else:
                col = (196, 206, 226, 155)  # Upcoming in same phrase: muted frosted gray
            draw.text((tx, ty), seg_str, font=font_sub, fill=col)
            tx += draw.textlength(seg_str, font=font_sub)

    return out.convert("RGB")


def _render_cold_open_frame(progress: float) -> Image.Image:
    w, h = SIZE
    bg = Image.new("RGB", SIZE, (244, 246, 252))
    ov = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.ellipse((-140, -100, 560, 480), fill=(255, 45, 85, 32))
    od.ellipse((720, -60, 1440, 520), fill=(0, 113, 227, 28))
    od.rounded_rectangle((68, 72, w - 68, h - 92), radius=32, fill=(255, 255, 255, 228), outline=(255, 255, 255, 250), width=2)
    img = Image.alpha_composite(bg.convert("RGBA"), ov).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    # Animated sweeping ECG ribbon behind title
    pts: list[tuple[int, int]] = []
    max_x = int(110 + min(1.0, progress * 1.25) * (w - 220))
    for x in range(110, max_x, 4):
        phase = ((x - 110) % 150) / 150.0
        qrs = 0.0
        if 0.36 <= phase <= 0.42:
            qrs = -14.0 * math.sin((phase - 0.36) / 0.06 * math.pi)
        elif 0.42 < phase <= 0.48:
            qrs = 64.0 * math.sin((phase - 0.42) / 0.06 * math.pi)
        elif 0.48 < phase <= 0.54:
            qrs = -22.0 * math.sin((phase - 0.48) / 0.06 * math.pi)
        elif 0.65 <= phase <= 0.80:
            qrs = 16.0 * math.sin((phase - 0.65) / 0.15 * math.pi)
        y = int(345 - qrs)
        pts.append((x, y))
    if len(pts) > 2:
        draw.line(pts, fill=(255, 45, 85, 95), width=3)
        lx, ly = pts[-1]
        draw.ellipse((lx - 7, ly - 7, lx + 7, ly + 7), fill=(255, 45, 85, 230))

    font_k = _load_font(20, bold=True)
    font_t = _load_font(60, bold=True)
    font_s = _load_font(26, bold=False)
    font_v = _load_font(28, bold=True)
    font_l = _load_font(17, bold=False)

    draw.text((116, 114), "INTRODUCTION TO MEDICAL AI · OPEN-SOURCE ECG BENCHMARK & TOOLKIT", font=font_k, fill=(0, 113, 227, 255))
    draw.text((116, 154), "CardioDistill", font=font_t, fill=(24, 24, 28, 255))
    draw.text((116, 234), "置信度门控双层跨导联知识蒸馏 · 1D Grad-CAM++ · 浏览器离线推理工作台", font=font_s, fill=(68, 68, 74, 255))

    cards = [
        ("2.97M → 0.74M", "单导联参数压缩 74.98%", (0, 113, 227, 255)),
        ("5.48 ms CPU", "2.04× 加速 · 零推理附加开销", (255, 45, 85, 255)),
        ("512 Hz 离线分析", "Apple Watch CSV 浏览器秒级推理", (40, 167, 69, 255)),
    ]
    cw, gap, x0, y0 = 324, 24, 116, 424
    for i, (val, lbl, col) in enumerate(cards):
        appear = max(0.0, min(1.0, (progress * 2.2) - i * 0.22))
        dy = int((1.0 - appear) * 24)
        cx1 = x0 + i * (cw + gap)
        draw.rounded_rectangle((cx1, y0 + dy, cx1 + cw, y0 + 114 + dy), radius=20, fill=(247, 249, 253, int(240 * appear)), outline=(218, 222, 230, int(240 * appear)), width=1)
        if appear > 0.25:
            draw.text((cx1 + 22, y0 + 22 + dy), val, font=font_v, fill=col)
            draw.text((cx1 + 22, y0 + 68 + dy), lbl, font=font_l, fill=(92, 92, 98, 255))

    return img


def _render_ken_burns_figure(fig_img: Image.Image, title: str, subtitle: str, progress: float) -> Image.Image:
    w, h = SIZE
    canvas = Image.new("RGB", SIZE, (245, 246, 250))
    draw = ImageDraw.Draw(canvas)
    font_h = _load_font(28, bold=True)
    font_s = _load_font(18, bold=False)
    draw.text((54, 52), title, font=font_h, fill=(28, 28, 32))
    draw.text((54, 90), subtitle, font=font_s, fill=(96, 96, 104))

    box_w, box_h = 1172, 490
    box_x, box_y = 54, 128
    # Zoom gently from 1.00 -> 1.07 over chapter duration
    zoom = 1.0 + 0.07 * progress
    fw, fh = fig_img.size
    scale = min(box_w / fw, box_h / fh) * zoom
    nw, nh = int(fw * scale), int(fh * scale)
    scaled = fig_img.resize((nw, nh), Image.Resampling.LANCZOS)

    pane = Image.new("RGB", (box_w, box_h), (255, 255, 255))
    ox = (box_w - nw) // 2
    oy = int((box_h - nh) * (0.45 + 0.1 * progress))
    pane.paste(scaled, (ox, oy))
    canvas.paste(pane, (box_x, box_y))
    draw.rounded_rectangle((box_x - 2, box_y - 2, box_x + box_w + 2, box_y + box_h + 2), radius=14, outline=(218, 222, 232), width=2)
    return canvas


def _render_benchmark_split(fig2: Image.Image, fig4: Image.Image, fig5: Image.Image, progress: float) -> Image.Image:
    w, h = SIZE
    canvas = Image.new("RGB", SIZE, (246, 247, 251))
    draw = ImageDraw.Draw(canvas)
    font_h = _load_font(28, bold=True)
    font_s = _load_font(18, bold=False)
    draw.text((48, 52), "PTB-XL v1.0.3 严格零泄漏三随机种子基准与消融对比", font=font_h, fill=(28, 28, 32))
    draw.text((48, 88), "Macro-F1 达 0.6172 · 三种子方差降至 ±0.0005 · Lead II 0.8493 · I+II 达 0.8852", font=font_s, fill=(96, 96, 104))

    specs = [
        (fig2, 46, 130, 384, 480, 1.0 + 0.05 * progress),
        (fig4, 448, 130, 384, 480, 1.0 + 0.05 * (1.0 - abs(progress - 0.5) * 2)),
        (fig5, 850, 130, 384, 480, 1.0 + 0.05 * progress),
    ]
    for fig, x, y, bw, bh, z in specs:
        pane = Image.new("RGB", (bw, bh), (255, 255, 255))
        scale = min(bw / fig.width, bh / fig.height) * z
        nw, nh = int(fig.width * scale), int(fig.height * scale)
        sub = fig.resize((nw, nh), Image.Resampling.LANCZOS)
        pane.paste(sub, ((bw - nw) // 2, (bh - nh) // 2))
        canvas.paste(pane, (x, y))
        draw.rounded_rectangle((x - 1, y - 1, x + bw + 1, y + bh + 1), radius=14, outline=(220, 224, 232), width=2)
    return canvas


def _render_outro_cli_frame(progress: float) -> Image.Image:
    w, h = SIZE
    canvas = Image.new("RGB", SIZE, (242, 245, 250))
    draw = ImageDraw.Draw(canvas, "RGBA")
    font_h = _load_font(30, bold=True)
    font_s = _load_font(19, bold=False)
    font_code = _load_font(18, bold=False)
    font_badge = _load_font(20, bold=True)

    draw.text((64, 56), "命令行即插即用 · 25 项自动化测试 · 教学科研声明", font=font_h, fill=(24, 24, 28, 255))
    draw.text((64, 98), "github.com/qqp666/CardioDistill  ·  MIT License  ·  零数据集一键运行", font=font_s, fill=(90, 94, 102, 255))

    # Dark glass terminal card
    draw.rounded_rectangle((64, 146, w - 64, 526), radius=20, fill=(22, 26, 36, 245), outline=(92, 108, 138, 120), width=2)
    lines = [
        ("$ cardiodistill predict sample_apple_watch_ecg.csv --start-sec 5", (110, 210, 255, 255)),
        ("CardioDistill Screening Report (ONNX · 290.05 ms)", (245, 245, 248, 255)),
        ("Format: apple_health | fs=512.0 Hz | Window=5.0s..15.0s", (190, 198, 214, 255)),
        ("Physiology: HR=66.4 BPM | RR=904.0 ms | SDNN=24.6 ms", (130, 236, 175, 255)),
        ("Superclass: NORM 0.3% | MI 99.3% <-- Focus | STTC 2.7% | CD 4.5%", (255, 165, 180, 255)),
        ("$ pytest tests/test_core.py tests/test_api.py tests/test_onnx_and_io.py -q", (110, 210, 255, 255)),
        ("25 passed in 11.05s  [CI Verified]", (82, 232, 132, 255)),
    ]
    visible = max(1, int(math.ceil(progress * len(lines) * 1.15)))
    for i, (txt, col) in enumerate(lines[:visible]):
        draw.text((92, 176 + i * 46), txt, font=font_code, fill=col)

    draw.rounded_rectangle((64, 548, w - 64, 622), radius=16, fill=(255, 244, 232, 255), outline=(255, 159, 10, 180), width=2)
    draw.text((88, 571), "研究声明：系统全部概率与热力图仅反映公开数据统计特征，严禁用于任何真实临床诊断或医疗决策。", font=font_badge, fill=(166, 86, 0, 255))
    return canvas


def _transition_blend(prev_frame: Image.Image, next_frame: Image.Image, alpha: float, style: int) -> Image.Image:
    if style % 2 == 0:
        return Image.blend(prev_frame, next_frame, alpha)
    # Smooth horizontal slide-wipe with subtle dissolve
    w, h = prev_frame.size
    shift = int(w * (1.0 - alpha))
    comp = Image.new("RGB", (w, h))
    comp.paste(prev_frame, (-int(w * alpha * 0.25), 0))
    comp.paste(next_frame, (shift, 0))
    return Image.blend(Image.blend(prev_frame, next_frame, alpha), comp, 0.72)


def _generate_video_poster(scenes: dict[str, list[Image.Image]], total_dur_s: float) -> None:
    w, h = 1280, 680
    base = Image.new("RGB", (w, h), (236, 241, 249))
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.ellipse((-100, -120, 620, 460), fill=(255, 45, 85, 42))
    od.ellipse((680, -80, 1400, 520), fill=(0, 113, 227, 40))
    img = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")

    # 3-card collage tilted cleanly via perspective-like vertical stagger
    cards = [
        (scenes["monitor"][6], (54, 154, 410, 256)),
        (scenes["distill"][5], (435, 118, 410, 256)),
        (scenes["offline_aw"][5], (816, 154, 410, 256)),
    ]
    for shot, (x, y, cw, ch) in cards:
        thumb = shot.resize((cw, ch), Image.Resampling.LANCZOS)
        # Drop shadow
        sh_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh_ov)
        sd.rounded_rectangle((x + 6, y + 10, x + cw + 6, y + ch + 10), radius=18, fill=(20, 26, 40, 65))
        sh_ov = sh_ov.filter(ImageFilter.GaussianBlur(12))
        img = Image.alpha_composite(img.convert("RGBA"), sh_ov).convert("RGB")
        img.paste(thumb, (x, y))
        dr = ImageDraw.Draw(img)
        dr.rounded_rectangle((x, y, x + cw, y + ch), radius=16, outline=(255, 255, 255), width=3)

    # Central frosted play button + glass badge
    draw = ImageDraw.Draw(img, "RGBA")
    cx, cy, r = w // 2, 336, 52
    draw.ellipse((cx - r - 8, cy - r - 8, cx + r + 8, cy + r + 8), fill=(255, 255, 255, 95))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 45, 85, 240), outline=(255, 255, 255, 250), width=3)
    tri = [(cx - 14, cy - 22), (cx - 14, cy + 22), (cx + 24, cy)]
    draw.polygon(tri, fill=(255, 255, 255, 255))

    mins = int(total_dur_s // 60)
    secs = int(round(total_dur_s % 60))
    dur_str = f"{mins:02d}:{secs:02d}"

    font_title = _load_font(34, bold=True)
    font_sub = _load_font(19, bold=False)
    font_pill = _load_font(16, bold=True)

    draw.rounded_rectangle((46, 36, w - 46, 102), radius=18, fill=(255, 255, 255, 224), outline=(255, 255, 255, 250), width=1)
    draw.text((70, 48), "CardioDistill 全流程讲解视频 · 配音 + 动效剪辑版", font=font_title, fill=(24, 24, 28, 255))
    draw.rounded_rectangle((w - 292, 48, w - 66, 90), radius=13, fill=(0, 113, 227, 238))
    draw.polygon([(w - 270, 60), (w - 270, 78), (w - 256, 69)], fill=(255, 255, 255, 255))
    draw.text((w - 246, 58), f"点击播放  {dur_str} · 720p", font=font_pill, fill=(255, 255, 255, 255))

    # Bottom chapter strip
    draw.rounded_rectangle((46, 462, w - 46, 636), radius=22, fill=(255, 255, 255, 232), outline=(255, 255, 255, 250), width=2)
    draw.text((74, 480), "8 章节全貌导览 · 专为课程评阅与开源社区打造", font=_load_font(22, bold=True), fill=(24, 24, 28, 255))
    draw.text((74, 514), "痛点引入 · 门控双层蒸馏 · 实时监护 · 光纤蒸馏解剖 · 校准噪声测试 · Apple Watch 离线 ONNX · 三种子基准 · CLI 实测", font=_load_font(17, bold=False), fill=(88, 92, 100, 255))

    chip_w = 140
    for i, ch in enumerate(CHAPTERS):
        px = 72 + i * (chip_w + 8)
        py = 562
        draw.rounded_rectangle((px, py, px + chip_w, py + 44), radius=11, fill=(240, 244, 252, 255), outline=(208, 218, 238, 255), width=1)
        draw.text((px + 12, py + 11), f"{ch['id']} {ch['title']}", font=_load_font(15, bold=True), fill=(0, 96, 200, 255))

    poster_path = DOCS_ASSETS / "video-poster.png"
    img.save(poster_path, format="PNG", optimize=True)
    print(f"[media] Video poster saved: {poster_path.name} ({poster_path.stat().st_size / 1024:.1f} KB)")


def _format_srt_ts(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000.0)))
    hrs = ms_total // 3_600_000
    mins = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _render_srt_text(global_lines: list[tuple[float, float, str]]) -> str:
    blocks: list[str] = []
    for idx, (s, e, txt) in enumerate(global_lines, start=1):
        blocks.append(f"{idx}\n{_format_srt_ts(s)} --> {_format_srt_ts(max(s + 0.25, e))}\n{txt}\n")
    return "\n".join(blocks)


def _build_edited_video(scenes: dict[str, list[Image.Image]]) -> None:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)

    tts_cache_dir = EXPORTS_DIR / "_tts_cache"
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="cardiodistill_av_"))
    try:
        tts_items = asyncio.run(_synthesize_tts_async(tts_cache_dir))

        chapter_pcms: list[np.ndarray] = []
        chapter_durations: list[float] = []
        chapter_frames_counts: list[int] = []
        chapter_lines: list[list[dict[str, Any]]] = []
        chapter_trim_leads: list[float] = []

        for idx, item in enumerate(tts_items):
            wav_p = tmp_dir / f"ch_{item['id']}.wav"
            pcm, audio_dur, trim_lead = _probe_and_decode_audio(ffmpeg_exe, item["mp3"], wav_p)
            seg_dur = audio_dur + 0.50
            n_frames = max(int(FPS * 3), int(math.ceil(seg_dur * FPS)))
            exact_dur = n_frames / float(FPS)
            chapter_pcms.append(pcm)
            chapter_durations.append(exact_dur)
            chapter_frames_counts.append(n_frames)
            chapter_trim_leads.append(trim_lead)
            cues = _group_word_cues(item["words"], max_units=23)
            chapter_lines.append(cues)
            print(f"[tts] Chapter {item['id']} ({CHAPTERS[idx]['title']}): speech={audio_dur:.2f}s, cues={len(cues)}, trim={trim_lead:.2f}s -> {n_frames}f")

        resized_scenes = {
            k: [im.resize(SIZE, Image.Resampling.LANCZOS) for im in v]
            for k, v in scenes.items()
        }
        fig1 = Image.open(FIGURES_DIR / "fig1_architecture.png").convert("RGB")
        fig2 = Image.open(FIGURES_DIR / "fig2_main_comparison.png").convert("RGB")
        fig4 = Image.open(FIGURES_DIR / "fig4_ablation_leads.png").convert("RGB")
        fig5 = Image.open(FIGURES_DIR / "fig5_noise_robustness.png").convert("RGB")

        def render_base(ch_idx: int, local_p: float, frame_i: int) -> Image.Image:
            if ch_idx == 0:
                return _render_cold_open_frame(local_p)
            if ch_idx == 1:
                return _render_ken_burns_figure(
                    fig1,
                    "样本级置信度门控双层跨导联知识蒸馏架构",
                    "响应概率分布对齐 + 非线性特征空间投影 · 推理阶段零附加计算",
                    local_p,
                )
            if ch_idx == 2:
                pool = resized_scenes["monitor"] + resized_scenes["lead12"]
                return pool[(frame_i // 4) % len(pool)]
            if ch_idx == 3:
                pool = resized_scenes["distill"]
                return pool[(frame_i // 4) % len(pool)]
            if ch_idx == 4:
                pool = resized_scenes["noise_bw"] + resized_scenes["noise_emg"] + resized_scenes["noise_comb"]
                return pool[(frame_i // 4) % len(pool)]
            if ch_idx == 5:
                pool = resized_scenes["offline_modal"] + resized_scenes["offline_aw"]
                if local_p > 0.55:
                    aw_only = resized_scenes["offline_aw"]
                    return aw_only[(frame_i // 4) % len(aw_only)]
                idx_pos = min(len(pool) - 1, int(local_p * len(pool) * 1.15))
                return pool[idx_pos]
            if ch_idx == 6:
                return _render_benchmark_split(fig2, fig4, fig5, local_p)
            return _render_outro_cli_frame(local_p)

        fade_n = 10
        raw_segments: list[list[Image.Image]] = []
        total_frames = sum(chapter_frames_counts)
        chapter_start_frames: list[int] = []
        cursor = 0
        for ch_idx, n_frames in enumerate(chapter_frames_counts):
            chapter_start_frames.append(cursor)
            ch = CHAPTERS[ch_idx]
            lines = chapter_lines[ch_idx]
            trim_lead = chapter_trim_leads[ch_idx]
            seg: list[Image.Image] = []
            for f_i in range(n_frames):
                local_p = f_i / float(max(1, n_frames - 1))
                global_p = (cursor + f_i) / float(max(1, total_frames - 1))
                # Audio speech starts at local_t = 0.15s with original trim_lead offset
                t_local = f_i / float(FPS)
                t_speech = max(0.0, (t_local - 0.15) + trim_lead)
                active_line = _pick_active_line(lines, t_speech)
                base = render_base(ch_idx, local_p, f_i)
                framed = _overlay_caption_and_callout(
                    base,
                    chapter=ch,
                    active_line=active_line,
                    t_speech=t_speech,
                    active_idx=ch_idx,
                    global_progress=global_p,
                    callout_progress=local_p,
                )
                seg.append(framed)
            raw_segments.append(seg)
            cursor += n_frames

        # Apply smooth visual transitions across boundary WITHOUT changing total frame count!
        timeline: list[Image.Image] = []
        for ch_idx, seg in enumerate(raw_segments):
            if ch_idx > 0 and len(timeline) >= fade_n and len(seg) >= fade_n:
                prev_tail = timeline[-fade_n:]
                timeline = timeline[:-fade_n]
                for k in range(fade_n):
                    alpha = (k + 1) / float(fade_n + 1)
                    timeline.append(_transition_blend(prev_tail[k], seg[k], alpha, style=ch_idx))
                timeline.extend(seg[fade_n:])
                # Restore exact count using tail frames so length equals sum(chapter_frames_counts)
                extra_needed = fade_n
                for k in range(extra_needed):
                    timeline.append(seg[min(len(seg) - 1, len(seg) - extra_needed + k)])
            else:
                timeline.extend(seg)

        # Re-align timeline length strictly to total_frames
        if len(timeline) > total_frames:
            timeline = timeline[:total_frames]
        elif len(timeline) < total_frames:
            timeline.extend([timeline[-1]] * (total_frames - len(timeline)))

        total_dur_s = total_frames / float(FPS)
        total_audio_samples = int(round(total_dur_s * SR_AUDIO))

        # Assemble sample-locked stereo mix (voiceover + soft ambient bed + chimes)
        voice_mono = np.zeros(total_audio_samples, dtype=np.float32)
        chapter_start_samples: list[int] = []
        manifest_chapters: list[dict[str, Any]] = []

        for ch_idx, (pcm, start_f, n_f) in enumerate(zip(chapter_pcms, chapter_start_frames, chapter_frames_counts)):
            start_s = int(round((start_f / float(FPS)) * SR_AUDIO)) + int(0.15 * SR_AUDIO)
            start_s = min(total_audio_samples - 1, start_s)
            end_s = min(total_audio_samples, start_s + pcm.size)
            voice_mono[start_s:end_s] = pcm[: end_s - start_s]
            chapter_start_samples.append(int(round((start_f / float(FPS)) * SR_AUDIO)))

            t0_s = start_f / float(FPS)
            t1_s = (start_f + n_f) / float(FPS)
            manifest_chapters.append(
                {
                    "id": CHAPTERS[ch_idx]["id"],
                    "title": CHAPTERS[ch_idx]["title"],
                    "tag": CHAPTERS[ch_idx]["tag"],
                    "start": f"{int(t0_s // 60):02d}:{int(t0_s % 60):02d}",
                    "end": f"{int(t1_s // 60):02d}:{int(t1_s % 60):02d}",
                    "duration_s": round(n_f / float(FPS), 2),
                }
            )

        ambient_stereo = _synth_ambient_audio(total_audio_samples, chapter_start_samples)
        mix_stereo = np.stack([voice_mono, voice_mono], axis=1) * 0.92 + ambient_stereo * 0.085
        peak = float(np.max(np.abs(mix_stereo)))
        if peak > 0.92:
            mix_stereo = mix_stereo * (0.90 / peak)

        audio_wav = tmp_dir / "full_mix.wav"
        pcm_int16 = np.clip(mix_stereo * 32767.0, -32768.0, 32767.0).astype(np.int16)
        with wave.open(str(audio_wav), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SR_AUDIO)
            wf.writeframes(pcm_int16.tobytes())

        docs_mp4 = DOCS_ASSETS / "cardiodistill-explainer-zh.mp4"
        exp_mp4 = EXPORTS_DIR / "cardiodistill-demo-zh.mp4"

        cmd = [
            ffmpeg_exe,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{SIZE[0]}x{SIZE[1]}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            str(audio_wav),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "medium",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "112k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(docs_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for frame in timeline:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        _, err = proc.communicate(timeout=240)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg mux failed ({proc.returncode}): {err.decode('utf-8', errors='ignore')}")

        shutil.copy2(docs_mp4, exp_mp4)
        mb = docs_mp4.stat().st_size / 1048576
        print(f"[media] Edited MP4 built: {docs_mp4.name} ({total_dur_s:.1f}s @ {FPS}fps, {mb:.2f} MB)")

        manifest = {
            "total_duration_s": round(total_dur_s, 2),
            "total_duration_str": f"{int(total_dur_s // 60):02d}:{int(round(total_dur_s % 60)):02d}",
            "size_mb": round(mb, 2),
            "fps": FPS,
            "resolution": f"{SIZE[0]}x{SIZE[1]}",
            "chapters": manifest_chapters,
        }
        (DOCS_ASSETS / "video_chapters.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Write synchronized global .srt subtitles
        global_srt_lines: list[tuple[float, float, str]] = []
        for ch_idx, (start_f, lines, trim_lead) in enumerate(zip(chapter_start_frames, chapter_lines, chapter_trim_leads)):
            ch_offset = (start_f / float(FPS)) + 0.15 - trim_lead
            for ln in lines:
                txt = "".join(t["text"] for t in ln["tokens"])
                global_srt_lines.append((max(0.0, ch_offset + ln["start"]), max(0.25, ch_offset + ln["end"]), txt))
        srt_text = _render_srt_text(global_srt_lines)
        (DOCS_ASSETS / "cardiodistill-explainer-zh.srt").write_text(srt_text, encoding="utf-8")
        (EXPORTS_DIR / "cardiodistill-demo-zh.srt").write_text(srt_text, encoding="utf-8")
        print(f"[media] Synced SRT subtitles written ({len(global_srt_lines)} cues)")

        _generate_video_poster(scenes, total_dur_s)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    browser_exe = _find_browser()
    user_data_dir = tempfile.mkdtemp(prefix="cardiodistill_cdp_v2_")

    server_env = os.environ.copy()
    server_env["PYTHONPATH"] = f"{REPO_ROOT / 'src'};{REPO_ROOT}"
    server_env["CARDIODISTILL_DEVICE"] = "cpu"

    uvicorn_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "8012"],
        cwd=str(REPO_ROOT),
        env=server_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    chrome_proc = None

    try:
        health = None
        for _ in range(80):
            if uvicorn_proc.poll() is not None:
                break
            try:
                health = _http_get_json("http://127.0.0.1:8012/api/health")
                if health.get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.25)
        if not health or health.get("status") != "ok":
            out, _ = uvicorn_proc.communicate(timeout=3)
            raise RuntimeError(f"Uvicorn failed to start:\n{out}")
        print("[media] Backend ready on 8012:", health)

        chrome_cmd = [
            browser_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-proxy-server",
            "--disable-dev-shm-usage",
            "--remote-debugging-port=9224",
            "--window-size=1440,900",
            "--force-device-scale-factor=1",
            f"--user-data-dir={user_data_dir}",
            "about:blank",
        ]
        chrome_proc = subprocess.Popen(chrome_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        cdp_ready = False
        for _ in range(40):
            try:
                targets = _http_get_json("http://127.0.0.1:9224/json/list")
                if targets:
                    cdp_ready = True
                    break
            except Exception:
                time.sleep(0.25)
        if not cdp_ready:
            raise RuntimeError("Headless browser CDP endpoint failed to respond on port 9224.")

        scenes = asyncio.run(capture_browser_scenes("http://127.0.0.1:8012/"))
        _save_screenshots(scenes)
        _build_all_gifs(scenes)
        _build_edited_video(scenes)
    finally:
        if chrome_proc is not None:
            chrome_proc.terminate()
            try:
                chrome_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                chrome_proc.kill()
        uvicorn_proc.terminate()
        try:
            uvicorn_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            uvicorn_proc.kill()
        shutil.rmtree(user_data_dir, ignore_errors=True)


if __name__ == "__main__":
    if "--tts-only" in sys.argv:
        cache = EXPORTS_DIR / "_tts_cache"
        refresh = "--refresh-tts" in sys.argv
        items = asyncio.run(_synthesize_tts_async(cache, force_refresh=refresh))
        print(f"[tts] Synthesized {len(items)} chapters into {cache} (refresh={refresh})")
    else:
        main()
