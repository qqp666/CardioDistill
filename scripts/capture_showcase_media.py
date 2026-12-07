"""Capture live CardioDistill workbench screenshots, animated Hero GIF, and narrated demo MP4."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any

import imageio_ffmpeg
import websockets
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS_ASSETS = REPO_ROOT / "docs" / "assets"
EXPORTS_DIR = REPO_ROOT / "exports"
FIGURES_DIR = REPO_ROOT / "paper" / "figures"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_REG = r"C:\Windows\Fonts\msyh.ttc"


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


async def _wait_for_js(cdp: CDPClient, condition_js: str, timeout_s: float = 15.0) -> None:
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
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        frames.append(img)
        if i + 1 < count:
            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(0.02, interval_s - elapsed))
    return frames


async def capture_browser_scenes(url: str) -> dict[str, list[Image.Image]]:
    targets = _http_get_json("http://127.0.0.1:9223/json/list")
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
            "document.querySelector('.bpm-value') && document.querySelector('.ecg-canvas') && !document.body.innerText.includes('PyTorch 实时推理中')",
            timeout_s=25.0,
        )
        await asyncio.sleep(1.1)

        # Scene 1: Real-time Monitor View (Lead I + Grad-CAM++ + sweeping cursor)
        mon_frames = await _capture_frames(cdp, count=14, interval_s=0.14)
        scenes["monitor"] = mon_frames

        # Scene 2: 12-Lead Panorama View
        await cdp.eval_js(
            """(() => {
                const btns = Array.from(document.querySelectorAll('.hero-controls .seg-btn'));
                const target = btns.find(b => b.textContent.includes('12 导联'));
                if (target) target.click();
                return Boolean(target);
            })()"""
        )
        await _wait_for_js(cdp, "document.querySelectorAll('.grid-12lead canvas').length >= 12", timeout_s=10.0)
        await asyncio.sleep(0.55)
        lead12_frames = await _capture_frames(cdp, count=6, interval_s=0.16)
        scenes["lead12"] = lead12_frames

        # Scene 3: Cross-Lead Fluid Distillation Anatomy View
        await cdp.eval_js(
            """(() => {
                const tabs = Array.from(document.querySelectorAll('.nav-tab'));
                const target = tabs.find(b => b.textContent.includes('蒸馏解剖'));
                if (target) target.click();
                return Boolean(target);
            })()"""
        )
        await _wait_for_js(cdp, "document.querySelector('.distill-canvas') && document.querySelector('.radar-svg')", timeout_s=10.0)
        await asyncio.sleep(0.95)
        distill_frames = await _capture_frames(cdp, count=12, interval_s=0.14)
        scenes["distill"] = distill_frames

        # Scene 4a: Wearable Noise Lab (Baseline Wander @ 15 dB)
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
        await _wait_for_js(cdp, "!document.body.innerText.includes('PyTorch 实时推理中') && document.body.innerText.includes('dB')", timeout_s=12.0)
        await asyncio.sleep(0.65)
        noise_bw_frames = await _capture_frames(cdp, count=5, interval_s=0.16)

        # Scene 4b: Wearable Noise Lab (EMG @ 10 dB)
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
        await _wait_for_js(cdp, "document.body.innerText.includes('10 dB') && !document.body.innerText.includes('PyTorch 实时推理中')", timeout_s=15.0)
        await asyncio.sleep(0.85)
        noise_emg_frames = await _capture_frames(cdp, count=8, interval_s=0.15)
        scenes["noise_bw"] = noise_bw_frames
        scenes["noise_emg"] = noise_emg_frames

    return scenes


def _save_screenshots(scenes: dict[str, list[Image.Image]]) -> None:
    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
    mapping = {
        "workbench-monitor.png": scenes["monitor"][4],
        "workbench-12lead.png": scenes["lead12"][2],
        "workbench-distill.png": scenes["distill"][5],
        "workbench-noiselab.png": scenes["noise_emg"][4],
    }
    for name, img in mapping.items():
        out = DOCS_ASSETS / name
        img.save(out, format="PNG", optimize=True)
        print(f"[media] Saved screenshot: {out} ({out.stat().st_size / 1024:.1f} KB)")


def _build_hero_gif(scenes: dict[str, list[Image.Image]]) -> None:
    sequence: list[tuple[Image.Image, int]] = []
    for idx, im in enumerate(scenes["monitor"][::2]):
        sequence.append((im, 900 if idx == len(scenes["monitor"][::2]) - 1 else 160))
    for idx, im in enumerate(scenes["lead12"][::2]):
        sequence.append((im, 850 if idx == len(scenes["lead12"][::2]) - 1 else 180))
    for idx, im in enumerate(scenes["distill"][::2]):
        sequence.append((im, 900 if idx == len(scenes["distill"][::2]) - 1 else 160))
    for idx, im in enumerate(scenes["noise_bw"][::2]):
        sequence.append((im, 550 if idx == len(scenes["noise_bw"][::2]) - 1 else 160))
    for idx, im in enumerate(scenes["noise_emg"][::2]):
        sequence.append((im, 1000 if idx == len(scenes["noise_emg"][::2]) - 1 else 160))

    for size in [(1000, 625), (900, 562)]:
        resized = [
            im.resize(size, Image.Resampling.LANCZOS).quantize(colors=160, method=Image.Quantize.FASTOCTREE)
            for im, _ in sequence
        ]
        durations = [d for _, d in sequence]
        gif_path = DOCS_ASSETS / "workbench-demo.gif"
        resized[0].save(
            gif_path,
            save_all=True,
            append_images=resized[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        mb = gif_path.stat().st_size / 1048576
        print(f"[media] Built Hero GIF ({size[0]}x{size[1]}, {len(resized)} frames): {gif_path} ({mb:.2f} MB)")
        if mb <= 5.5:
            return


def _draw_rounded_rect(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], radius: int, fill, outline=None, width: int = 1) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _overlay_subtitle(frame: Image.Image, tag: str, subtitle: str) -> Image.Image:
    base = frame.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size

    font_tag = _load_font(20, bold=True)
    font_sub = _load_font(24, bold=False)

    bar_h = 68
    margin_x = 42
    y1 = h - bar_h - 18
    y2 = h - 18
    _draw_rounded_rect(draw, (margin_x, y1, w - margin_x, y2), radius=18, fill=(22, 24, 30, 212), outline=(255, 255, 255, 48), width=1)

    # Tag pill
    tag_bbox = draw.textbbox((0, 0), tag, font=font_tag)
    tag_w = (tag_bbox[2] - tag_bbox[0]) + 28
    _draw_rounded_rect(draw, (margin_x + 16, y1 + 16, margin_x + 16 + tag_w, y2 - 16), radius=11, fill=(0, 113, 227, 235))
    draw.text((margin_x + 30, y1 + 19), tag, font=font_tag, fill=(255, 255, 255, 255))

    # Subtitle text
    draw.text((margin_x + 16 + tag_w + 18, y1 + 17), subtitle, font=font_sub, fill=(245, 245, 247, 255))

    out = Image.alpha_composite(base, overlay)
    return out.convert("RGB")


def _make_title_slide(size: tuple[int, int] = (1280, 720)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, (245, 246, 250))
    draw = ImageDraw.Draw(img)

    # Soft liquid glass ambient accents
    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse((-120, -100, 560, 480), fill=(255, 45, 85, 28))
    od.ellipse((720, -80, 1420, 520), fill=(0, 113, 227, 26))
    od.ellipse((320, 420, 960, 860), fill=(40, 205, 65, 16))
    _draw_rounded_rect(od, (76, 78, w - 76, h - 78), radius=34, fill=(255, 255, 255, 225), outline=(255, 255, 255, 245), width=2)
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    font_kicker = _load_font(22, bold=True)
    font_title = _load_font(62, bold=True)
    font_sub = _load_font(28, bold=False)
    font_pill_v = _load_font(28, bold=True)
    font_pill_l = _load_font(18, bold=False)
    font_foot = _load_font(19, bold=False)

    draw.text((130, 128), "MEDICAL AI RESEARCH & OPEN-SOURCE WORKBENCH", font=font_kicker, fill=(0, 113, 227))
    draw.text((130, 174), "CardioDistill", font=font_title, fill=(29, 29, 31))
    draw.text((130, 266), "基于置信度门控双层跨导联知识蒸馏的", font=font_sub, fill=(66, 66, 70))
    draw.text((130, 308), "轻量单导联心电异常筛查与 1D Grad-CAM++ 波形归因平台", font=font_sub, fill=(66, 66, 70))

    cards = [
        ("2.97M → 0.74M", "模型参数缩减 74.98%", (0, 113, 227)),
        ("5.48 ms CPU", "推理零附加开销 (2.04× 加速)", (255, 45, 85)),
        ("0 重叠患者", "PTB-XL Fold-10 严格互斥验证", (40, 167, 69)),
    ]
    cw = 310
    gap = 26
    x0 = 130
    y0 = 398
    for i, (val, lbl, col) in enumerate(cards):
        cx1 = x0 + i * (cw + gap)
        _draw_rounded_rect(draw, (cx1, y0, cx1 + cw, y0 + 124), radius=20, fill=(248, 249, 252), outline=(222, 225, 232), width=1)
        draw.text((cx1 + 24, y0 + 26), val, font=font_pill_v, fill=col)
        draw.text((cx1 + 24, y0 + 74), lbl, font=font_pill_l, fill=(95, 95, 102))

    draw.text((130, 578), "github.com/qqp666/CardioDistill  ·  仅供医学人工智能教学研究演示，不作临床诊断依据", font=font_foot, fill=(110, 110, 118))
    return img


def _make_benchmark_slide(size: tuple[int, int] = (1280, 720)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, (248, 249, 252))
    draw = ImageDraw.Draw(img)

    font_h = _load_font(32, bold=True)
    font_s = _load_font(20, bold=False)
    font_foot = _load_font(20, bold=True)

    draw.text((54, 28), "PTB-XL v1.0.3 三随机种子实测基准与可穿戴噪声鲁棒性边界", font=font_h, fill=(29, 29, 31))
    draw.text((54, 72), "Macro-F1 达 0.6172 · 三种子方差降至 ±0.0005 · I+II 双导联 AUROC 跃升至 0.8852", font=font_s, fill=(95, 95, 102))

    fig2 = Image.open(FIGURES_DIR / "fig2_main_comparison.png").convert("RGB")
    fig5 = Image.open(FIGURES_DIR / "fig5_noise_robustness.png").convert("RGB")

    for idx, (fig, x_pos, box_w, box_h) in enumerate([(fig2, 48, 572, 490), (fig5, 650, 582, 490)]):
        fig.thumbnail((box_w, box_h), Image.Resampling.LANCZOS)
        _draw_rounded_rect(draw, (x_pos - 6, 118, x_pos + box_w + 6, 118 + box_h + 12), radius=18, fill=(255, 255, 255), outline=(222, 225, 232), width=1)
        px = x_pos + (box_w - fig.width) // 2
        py = 124 + (box_h - fig.height) // 2
        img.paste(fig, (px, py))

    _draw_rounded_rect(draw, (48, 634, w - 48, 694), radius=16, fill=(29, 29, 31))
    draw.text((78, 650), "开源地址：https://github.com/qqp666/CardioDistill  |  克隆后无需下载数据集，3 步即可本地启动", font=font_foot, fill=(255, 255, 255))
    return img


def _build_demo_mp4(scenes: dict[str, list[Image.Image]]) -> None:
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = EXPORTS_DIR / "cardiodistill-demo-zh.mp4"
    size = (1280, 720)
    fps = 15

    def prep(raw_frames: list[Image.Image], count: int, tag: str, sub: str) -> list[Image.Image]:
        out: list[Image.Image] = []
        n = len(raw_frames)
        # Repeat smoothly back-and-forth or cyclically across count frames
        for i in range(count):
            src = raw_frames[(i // 2) % n].resize(size, Image.Resampling.LANCZOS)
            out.append(_overlay_subtitle(src, tag, sub))
        return out

    title_slide = _make_title_slide(size)
    bench_slide = _make_benchmark_slide(size)

    segments: list[list[Image.Image]] = [
        [title_slide] * 60,  # 0-4s
        prep(
            scenes["monitor"],
            120,
            "实时监护舱",
            "Lead I 毫秒级 CPU 推理 · 1D Grad-CAM++ 定位异常 QRS/ST-T 间期",
        ),  # 4-12s
        prep(
            scenes["lead12"],
            75,
            "12 导联全景",
            "一键切换完整 12 导联同步波形 · 实时计算心率、RR 间期与 SDNN",
        ),  # 12-17s
        prep(
            scenes["distill"],
            120,
            "蒸馏解剖室",
            "12 导联空间注意力光束经样本置信度门控对齐 0.74M 学生特征",
        ),  # 17-25s
        prep(
            scenes["noise_bw"] + scenes["noise_emg"],
            120,
            "噪声实验室",
            "±0.2 dB 校准可穿戴伪影注入 · 同轴残差阴影与概率保持率对比",
        ),  # 25-33s
        [bench_slide] * 75,  # 33-38s
    ]

    # Stitch with 6-frame (0.4s) cross-dissolves
    timeline: list[Image.Image] = []
    fade_n = 6
    for seg_idx, seg in enumerate(segments):
        if seg_idx == 0:
            timeline.extend(seg)
            continue
        prev_tail = timeline[-fade_n:]
        timeline = timeline[:-fade_n]
        for k in range(fade_n):
            alpha = (k + 1) / (fade_n + 1)
            timeline.append(Image.blend(prev_tail[k], seg[k], alpha))
        timeline.extend(seg[fade_n:])

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{size[0]}x{size[1]}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "medium",
        "-crf",
        "21",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for frame in timeline:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    _, err = proc.communicate(timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err.decode('utf-8', errors='ignore')}")

    duration_s = len(timeline) / fps
    mb = mp4_path.stat().st_size / 1048576
    print(f"[media] Built demo MP4 ({size[0]}x{size[1]}, {fps}fps, {duration_s:.1f}s): {mp4_path} ({mb:.2f} MB)")


def main() -> None:
    browser_exe = _find_browser()
    user_data_dir = tempfile.mkdtemp(prefix="cardiodistill_cdp_")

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
        print("[media] Backend ready:", health)

        chrome_cmd = [
            browser_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-proxy-server",
            "--disable-dev-shm-usage",
            "--remote-debugging-port=9223",
            "--window-size=1440,900",
            "--force-device-scale-factor=1",
            f"--user-data-dir={user_data_dir}",
            "about:blank",
        ]
        chrome_proc = subprocess.Popen(chrome_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        cdp_ready = False
        for _ in range(40):
            try:
                targets = _http_get_json("http://127.0.0.1:9223/json/list")
                if targets:
                    cdp_ready = True
                    break
            except Exception:
                time.sleep(0.25)
        if not cdp_ready:
            raise RuntimeError("Headless browser CDP endpoint failed to respond on port 9223.")

        scenes = asyncio.run(capture_browser_scenes("http://127.0.0.1:8012/"))
        _save_screenshots(scenes)
        _build_hero_gif(scenes)
        _build_demo_mp4(scenes)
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
    main()
