# -*- coding: utf-8 -*-
"""
engine.py —— 《八个人，八种想象》系列共用渲染引擎（重建版）

说明
----
仓库里 01–12 版的原始脚本（work/、work2/）从未提交入库，本文件是按
`成片/剪辑说明.md` 的逐版描述 + 对成片做 OCR／音频分析后**重建**的引擎。
它复刻的是：暖白纸面、纸张卡片＋胶带、单行字幕、缓推镜头、纸色闪白转场、
以及「八个人依次出场 → 老师集中点评 → 自画像 → 落版」这条主线的结构。

像素级的细节（手账红圈、印章、弹出缓动的具体曲线）无法从成品反推，
这里给的是同一套视觉语言下的合理实现，并非逐帧复刻。

依赖
----
    pip install opencv-python-headless numpy pillow
    # 中文字体（Debian/Ubuntu）
    apt install fonts-noto-cjk
    # 编码用 ffmpeg（libx264 / aac / rubberband）

作者：第五组 · 新闻采访（重建）
"""

from __future__ import annotations

import ctypes
import gc
import os
import subprocess
import tempfile
from dataclasses import dataclass, field

import cv2
import numpy as np

# ---------------------------------------------------------------- 常量

W, H = 1920, 1080
FPS = 30

# 视频自带的暖白纸面（从第 12 版纸色帧采样：BGR ≈ (210, 218, 224)）
PAPER_BGR = np.array([210, 218, 224], dtype=np.float32)
PAPER_WARM = (240, 234, 224)  # 卡片纸色 RGB

FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_SERIF_BOLD = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"


def ffmpeg_exe() -> str:
    """返回可用的 ffmpeg 路径（优先 imageio-ffmpeg 自带的二进制）。"""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


# ---------------------------------------------------------------- 基础画面


def paper_bg(w: int = W, h: int = H, seed: int = 7) -> np.ndarray:
    """暖白纸面：底色 + 细颗粒噪声 + 四角轻微压暗。"""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    img[:] = PAPER_BGR
    # 细颗粒
    noise = rng.normal(0, 2.2, (h, w, 1)).astype(np.float32)
    img = np.clip(img + noise, 0, 255)
    # 四角 vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2, h / 2
    d = np.sqrt(((xx - cx) / (w * 0.72)) ** 2 + ((yy - cy) / (h * 0.72)) ** 2)
    vig = 1.0 - 0.10 * np.clip(d, 0, 1) ** 2
    img *= vig[..., None]
    return img.astype(np.uint8)


def solid_bg(color_rgb, w: int = W, h: int = H) -> np.ndarray:
    """纯色底（第 14 版落版用）。"""
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = np.array(color_rgb, dtype=np.uint8)[::-1]  # RGB->BGR
    return img


def _font(size: int, bold: bool = False, serif: bool = False):
    path = FONT_SERIF_BOLD if serif else (FONT_BOLD if bold else FONT_REGULAR)
    if not os.path.exists(path):
        path = FONT_REGULAR
    return cv2.freetype.createFreeType2() if False else None  # 见下


# OpenCV 自带 putText 不支持中文，这里用 Pillow 绘制
from PIL import Image, ImageDraw, ImageFont


def _pil_font(size: int, bold: bool = False, serif: bool = False):
    path = FONT_SERIF_BOLD if serif else (FONT_BOLD if bold else FONT_REGULAR)
    if not os.path.exists(path):
        path = FONT_REGULAR
    if not os.path.exists(path):
        # 退化为文泉驿
        path = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    return ImageFont.truetype(path, size)


def draw_text(
    img: np.ndarray,
    text: str,
    center_xy,
    size: int = 44,
    color=(255, 255, 255),
    bold: bool = False,
    serif: bool = False,
    outline=(0, 0, 0),
    outline_width: int = 0,
    alpha: float = 1.0,
) -> np.ndarray:
    """在 img 上居中绘制一行中文（支持描边/透明）。返回新数组。"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil, "RGBA")
    font = _pil_font(size, bold, serif)
    l, t, r, b = dr.textbbox((0, 0), text, font=font)
    tw, th = r - l, b - t
    x = int(center_xy[0] - tw / 2) - l
    y = int(center_xy[1] - th / 2) - t
    if outline_width > 0:
        for dx in range(-outline_width, outline_width + 1):
            for dy in range(-outline_width, outline_width + 1):
                if dx * dx + dy * dy <= outline_width * outline_width:
                    dr.text((x + dx, y + dy), text, font=font,
                            fill=outline + (int(255 * alpha),))
    dr.text((x, y), text, font=font, fill=color + (int(255 * alpha),))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_subtitle(img: np.ndarray, text: str, size: int = 40) -> np.ndarray:
    """底部居中的单行字幕：白字 + 黑色描边（全片统一）。"""
    return draw_text(img, text, (W / 2, H - 70), size=size,
                     color=(255, 255, 255), outline=(0, 0, 0), outline_width=3)


def draw_speaker_subtitle(img: np.ndarray, speaker: str, text: str,
                          size: int = 40) -> np.ndarray:
    """带说话人前缀的字幕，如「受访者：我只会画豆豆眼睛。」"""
    return draw_subtitle(img, f"{speaker}：{text}", size=size)


# ---------------------------------------------------------------- 卡片 / 贴画


def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), borderValue=(0, 0, 0))


def artwork_card(art: np.ndarray, width: int, angle: float = 0.0,
                 tape: bool = True, shadow: bool = True) -> np.ndarray:
    """把一张画作贴成「纸卡 + 胶带」的卡片（透明底 PNG）。"""
    h, w = art.shape[:2]
    scale = (width - 48) / w
    card = cv2.resize(art, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_AREA)
    # 白边
    pad = 24
    card = cv2.copyMakeBorder(card, pad, pad, pad, pad,
                              cv2.BORDER_CONSTANT, value=(252, 250, 246))
    if angle:
        card = _rotate(card, angle)
    ch, cw = card.shape[:2]
    out = np.zeros((ch + 80, cw + 80, 4), np.uint8)
    y0, x0 = 40, 40
    if shadow:
        sh = np.zeros((ch, cw, 4), np.uint8)
        sh[..., 3] = 255
        sh[..., :3] = 0
        sh = cv2.GaussianBlur(sh, (0, 0), 12)
        fa = sh[..., 3:4].astype(np.float32) / 255 * 0.35
        roi = out[y0:y0 + ch, x0:x0 + cw, :3].astype(np.float32)
        out[y0:y0 + ch, x0:x0 + cw, :3] = (sh[..., :3] * fa + roi * (1 - fa)).astype(np.uint8)
        out[y0:y0 + ch, x0:x0 + cw, 3] = np.maximum(
            out[y0:y0 + ch, x0:x0 + cw, 3], sh[..., 3])
    a = card.shape[2] == 4
    if not a:
        card = cv2.cvtColor(card, cv2.COLOR_BGR2BGRA)
    alpha = card[..., 3:4].astype(np.float32) / 255
    roi = out[y0:y0 + ch, x0:x0 + cw, :3].astype(np.float32)
    out[y0:y0 + ch, x0:x0 + cw, :3] = (
        card[..., :3] * alpha + roi * (1 - alpha)).astype(np.uint8)
    out[y0:y0 + ch, x0:x0 + cw, 3] = np.maximum(
        out[y0:y0 + ch, x0:x0 + cw, 3], card[..., 3])
    if tape:
        t = np.zeros((46, 150, 4), np.uint8)
        t[..., :3] = (214, 200, 150)
        t[..., 3] = 210
        t = _rotate(t, -8)
        tx, ty = cw // 2 - 70, -12
        _overlay(out, t, (tx, ty))
    return out


def _overlay(dst: np.ndarray, src_rgba: np.ndarray, xy) -> None:
    x, y = int(xy[0]), int(xy[1])
    h, w = src_rgba.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    s = src_rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[..., 3:4].astype(np.float32) / 255
    roi = dst[y0:y1, x0:x1, :3].astype(np.float32)
    dst[y0:y1, x0:x1, :3] = (s[..., :3] * a + roi * (1 - a)).astype(np.uint8)


def paste_rgba(canvas: np.ndarray, rgba: np.ndarray, center_xy) -> np.ndarray:
    h, w = rgba.shape[:2]
    x = int(center_xy[0] - w / 2)
    y = int(center_xy[1] - h / 2)
    out = canvas.copy()
    _overlay(out, rgba, (x, y))
    return out


# ---------------------------------------------------------------- 镜头运动


def slow_zoom(img: np.ndarray, scale: float, center=None,
              angle: float = 0.0) -> np.ndarray:
    h, w = img.shape[:2]
    c = center or (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(c, angle, scale)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def ease(t: float) -> float:
    """ease-out cubic。"""
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


# ---------------------------------------------------------------- 视频片段封装


class VideoSource:
    """一段视频素材（代理），支持取任意时刻的一帧。"""

    def __init__(self, path: str, cache_size: int = 10):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or FPS
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.dur = self.n / self.fps if self.fps else 0
        self.path = path
        self._pos = 0          # 下一帧序号
        self._cache: dict[int, np.ndarray] = {}

    def _seek(self, idx: int):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        self._pos = idx

    def frame_at(self, t: float) -> np.ndarray:
        t = max(0.0, min(self.dur - 1e-3, t))
        idx = int(t * self.fps)
        if idx in self._cache:
            return self._cache[idx]
        if idx < self._pos:
            self._seek(idx)
        # 顺序读到 idx（渲染逐帧向前，比每帧 seek 快几十倍）
        fr = None
        while self._pos <= idx:
            ok, f = self.cap.read()
            if not ok:
                fr = np.zeros((H, W, 3), np.uint8)
                self._pos += 1
                break
            if self._pos == idx:
                fr = f
            self._pos += 1
        if fr is None:
            fr = np.zeros((H, W, 3), np.uint8)
        if fr.shape[1] != W or fr.shape[0] != H:
            fr = cv2.resize(fr, (W, H))
        if len(self._cache) > 6:
            self._cache.clear()
        self._cache[idx] = fr
        return fr

    def close(self):
        self.cap.release()


# ---------------------------------------------------------------- 编码


def encode_frames(frames, out_path: str, fps: int = FPS, crf: int = 18,
                  audio_path: str | None = None, audio_bitrate: int = 192,
                  threads: int = 0):
    """把 BGR 帧序列编码成 mp4。frames 可以是 list 或生成器。

    走 stdin 管道直送 ffmpeg（rawvideo），不落 PNG 序列，快且不占盘。
    """
    ff = ffmpeg_exe()
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
    if audio_path:
        cmd += ["-i", audio_path]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
            "-pix_fmt", "yuv420p"]
    if threads:
        cmd += ["-threads", str(threads)]
    if audio_path:
        cmd += ["-c:a", "aac", "-b:a", f"{audio_bitrate}k", "-shortest"]
    cmd += ["-movflags", "+faststart", out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    try:
        for i, fr in enumerate(frames):
            fr = np.ascontiguousarray(fr, dtype=np.uint8)
            if fr.shape[0] != H or fr.shape[1] != W:
                fr = cv2.resize(fr, (W, H))
            proc.stdin.write(fr.tobytes())
            if i % 30 == 0:
                # 每 10 秒回收一次，避免大数组频繁分配导致 RSS 只涨不跌
                gc.collect()
                try:
                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except Exception:
                    pass
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "ignore")
        rc = proc.wait()
    finally:
        if proc.stdin and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except Exception:
                pass
    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed ({rc}):\n{err[-2000:]}")
