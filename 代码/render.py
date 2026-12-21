# -*- coding: utf-8 -*-
"""
render.py —— 通用渲染入口（重建版）

读取 timelines.py 里某一版的时间轴，逐帧合成并编码。

    from render import render_version
    render_version("v12", repo="/path/to/News-Interview-202612",
                   assets="work/assets", out="out.mp4")

时间轴由三类对象组成：
  Shot    : 一段时间的全屏底（paper / campus / clip）+ 若干叠加层
  Overlay : art(画作卡片) / text(标题或名字) / logo(校徽)
  Sub     : 单行字幕
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from engine import (W, H, FPS, VideoSource, paper_bg, solid_bg, draw_text,
                    draw_subtitle, artwork_card, paste_rgba, slow_zoom, ease,
                    encode_frames, draw_speaker_subtitle)


@dataclass
class Overlay:
    kind: str                 # "art" | "text" | "logo"
    src: str = ""             # art 图片路径 / logo 图片路径
    text: str = ""            # text 内容
    cx: float = W / 2
    cy: float = H / 2
    w: int = 520              # art 卡片宽度
    angle: float = 0.0
    size: int = 64
    serif: bool = False
    color: tuple = (40, 40, 40)
    alpha: float = 1.0
    zoom: float = 1.0
    tape: bool = True


@dataclass
class Shot:
    t0: float
    t1: float
    bg: str = "paper"         # "paper" | "black" | 视频路径
    push: float = 1.0         # 结束时的缓推倍率
    push_cx: float = W / 2
    push_cy: float = H / 2
    overlays: list = field(default_factory=list)
    dip_out: bool = False     # 结尾闪一下纸色
    src_offset: float = 0.0   # 源素材起点（成片 t0 对应源内 src_offset）


@dataclass
class Sub:
    t0: float
    t1: float
    text: str
    speaker: str = ""


@dataclass
class Ending:
    style: str = "paper_logo"  # paper_logo | solid_logo | campus_logo
    color: tuple = (245, 240, 232)   # solid_logo 的底色 RGB
    logo: str = ""             # 校徽 png 路径
    logo_size: int = 380
    dur: float = 4.5
    campus: str = ""           # campus_logo 的校园空镜


@dataclass
class Version:
    key: str
    title: str
    shots: list
    subs: list
    ending: Ending
    music_bpm: float = 76.0
    music_style: str = "pluck"
    music_gain: float = 0.9


# ---------------------------------------------------------------- 渲染

class Renderer:
    def __init__(self, repo: str, assets: str):
        self.repo = repo
        self.assets = assets
        self._srcs: dict[str, VideoSource] = {}
        self._art: dict[str, np.ndarray] = {}
        self._card: dict[tuple, np.ndarray] = {}
        self._patch: dict[tuple, np.ndarray] = {}
        self._logo: np.ndarray | None = None
        self._paper = paper_bg()

    def _resolve(self, p: str) -> str:
        """素材路径解析：绝对路径 → assets → repo。"""
        if os.path.isabs(p) and os.path.exists(p):
            return p
        for base in (self.assets, self.repo):
            q = os.path.join(base, p)
            if os.path.exists(q):
                return q
        return os.path.join(self.repo, p)

    def src(self, path: str) -> VideoSource:
        if path not in self._srcs:
            self._srcs[path] = VideoSource(path)
        return self._srcs[path]

    def art(self, key_or_path: str) -> np.ndarray:
        p = key_or_path
        if not os.path.isabs(p) and not os.path.exists(p):
            p = os.path.join(self.assets, key_or_path)
        if p not in self._art:
            img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise RuntimeError(f"art not found: {p}")
            self._art[p] = img
        return self._art[p]

    def logo(self, path: str) -> np.ndarray:
        if self._logo is None:
            p = path if os.path.isabs(path) else os.path.join(self.repo, path)
            self._logo = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        return self._logo

    def card(self, ov: Overlay) -> np.ndarray:
        key = (ov.src, ov.w, ov.angle, ov.tape)
        if key not in self._card:
            self._card[key] = artwork_card(self.art(ov.src), ov.w, ov.angle,
                                           tape=ov.tape)
        return self._card[key]

    def text_patch(self, text, size, color, serif, alpha, bold=False) -> np.ndarray:
        """把一行字渲染成 BGRA 贴片（只算一次），返回 (贴片, 宽, 高)。"""
        key = (text, size, color, serif, alpha, bold)
        if key not in self._patch:
            from PIL import Image, ImageDraw, ImageFont
            from engine import _pil_font
            font = _pil_font(size, bold, serif)
            tmp = Image.new("RGBA", (10, 10))
            dr = ImageDraw.Draw(tmp)
            l, t, r, b = dr.textbbox((0, 0), text, font=font)
            tw, th = r - l, b - t
            pad = size // 2 + 8
            Wp, Hp = tw + pad * 2, th + pad * 2
            img = Image.new("RGBA", (Wp, Hp), (0, 0, 0, 0))
            dr = ImageDraw.Draw(img)
            x, y = pad - l, pad - t
            ow = 3 if size >= 30 else 2
            for dx in range(-ow, ow + 1):
                for dy in range(-ow, ow + 1):
                    if dx * dx + dy * dy <= ow * ow:
                        dr.text((x + dx, y + dy), text, font=font,
                                fill=(0, 0, 0, int(255 * alpha)))
            dr.text((x, y), text, font=font,
                    fill=tuple(color) + (int(255 * alpha),))
            self._patch[key] = cv2.cvtColor(np.array(img),
                                            cv2.COLOR_RGBA2BGRA)
        return self._patch[key]

    def release_unused(self, ver: Version, t: float) -> None:
        """关掉不再用到的视频源（cv2 解码器很吃内存，1GB 机器必须及时释放）。"""
        keep = set()
        for s in ver.shots:
            if s.t1 > t and s.bg not in ("paper", "black", ""):
                keep.add(self._resolve(s.bg))
        if ver.ending and ver.ending.style == "campus_logo" and ver.ending.campus:
            keep.add(self._resolve(ver.ending.campus))
        for p in list(self._srcs):
            if p not in keep:
                self._srcs[p].close()
                del self._srcs[p]

    # ------------------------------------------------------------ 单帧

    def render_frame(self, ver: Version, t: float) -> np.ndarray:
        shot = None
        for s in ver.shots:
            if s.t0 <= t < s.t1:
                shot = s
                break
        if shot is None:
            if ver.shots:
                shot = ver.shots[-1] if t >= ver.shots[-1].t1 else ver.shots[0]
            else:
                return self._paper.copy()

        # ---- 底
        if shot.bg == "paper":
            frame = self._paper.copy()
        elif shot.bg in ("black", ""):
            frame = np.zeros((H, W, 3), np.uint8)
        else:
            path = self._resolve(shot.bg)
            fr = self.src(path).frame_at(t - shot.t0 + shot.src_offset)
            fr = cv2.resize(fr, (W, H))
            if shot.push and shot.push != 1.0:
                k = 1.0 + (shot.push - 1.0) * ease((t - shot.t0) / (shot.t1 - shot.t0))
                fr = slow_zoom(fr, k, (shot.push_cx, shot.push_cy))
            frame = fr

        # ---- 叠加层
        for ov in shot.overlays:
            if ov.kind == "art":
                card = self.card(ov)
                if ov.zoom != 1.0:
                    card = cv2.resize(card, None, fx=ov.zoom, fy=ov.zoom,
                                      interpolation=cv2.INTER_AREA)
                a = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
                if a.max() == a.min():
                    continue
                frame = paste_rgba(frame, card, (ov.cx, ov.cy))
            elif ov.kind == "text":
                patch = self.text_patch(ov.text, ov.size, ov.color, ov.serif,
                                        ov.alpha, bold=True)
                ph, pw = patch.shape[:2]
                frame = paste_rgba(frame, patch,
                                   (ov.cx + pw / 2, ov.cy + ph / 2))
            elif ov.kind == "logo":
                lg = self.logo(ov.src)
                s = ov.w
                lg = cv2.resize(lg, (s, s), interpolation=cv2.INTER_AREA)
                frame = paste_rgba(frame, lg, (ov.cx, ov.cy))

        # ---- 字幕
        for sb in ver.subs:
            if sb.t0 <= t < sb.t1:
                txt = f"{sb.speaker}：{sb.text}" if sb.speaker else sb.text
                patch = self.text_patch(txt, 40, (255, 255, 255), False, 1.0)
                ph, pw = patch.shape[:2]
                frame = paste_rgba(frame, patch, (W / 2 + pw / 2, H - 70 + ph / 2))
                break

        # ---- 结尾落版
        return frame

    def render_ending(self, ver: Version):
        """逐帧产出落版（生成器，不要把上百帧攒在内存里）。"""
        e = ver.ending
        n = int(e.dur * FPS)
        if e.style == "solid_logo":
            base = solid_bg(e.color)
        elif e.style == "campus_logo" and e.campus:
            base = None
        else:
            base = self._paper.copy()
        logo = self.logo(e.logo)
        s = e.logo_size
        logo = cv2.resize(logo, (s, s), interpolation=cv2.INTER_AREA)
        for k in range(n):
            t = k / FPS
            if base is None:
                path = self._resolve(e.campus)
                fr = self.src(path).frame_at(t)
                fr = cv2.resize(fr, (W, H))
                fr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                fr = cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR)
                fr = (fr.astype(np.float32) * 0.64).astype(np.uint8)
            else:
                fr = base.copy()
            fi, fo = 0.6, 0.7
            al = t / fi if t < fi else ((e.dur - t) / fo if t > e.dur - fo else 1.0)
            al = max(0.0, min(1.0, al))
            tmp = paste_rgba(fr, logo, (W / 2, H / 2))
            if al < 1.0:
                fr = cv2.addWeighted(fr, 1 - al, tmp, al, 0)
            else:
                fr = tmp
            if t > e.dur - fo:
                g = max(0.0, (e.dur - t) / fo)
                fr = (fr.astype(np.float32) * g).astype(np.uint8)
            yield fr

    def render(self, ver: Version, out: str, with_ending: bool = True,
               audio_path: str | None = None, max_sec: float | None = None):
        total = ver.shots[-1].t1 if ver.shots else 0
        if max_sec is not None:
            total = min(total, max_sec)
            with_ending = False
        n = int(total * FPS)

        def gen():
            for i in range(n):
                if i % 30 == 0:
                    self.release_unused(ver, i / FPS)
                yield self.render_frame(ver, i / FPS)
            if with_ending:
                self.release_unused(ver, n / FPS + 1e-6)
                for fr in self.render_ending(ver):
                    yield fr

        encode_frames(gen(), out, fps=FPS, audio_path=audio_path)


def render_version(key: str, repo: str, assets: str, out: str,
                   audio_path: str | None = None, max_sec: float | None = None):
    import timelines
    ver = timelines.get(key)
    r = Renderer(repo, assets)
    r.render(ver, out, audio_path=audio_path, max_sec=max_sec)
    print("wrote", out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("version")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--assets", default="work/assets")
    ap.add_argument("--out", default="out.mp4")
    ap.add_argument("--audio", default=None)
    ap.add_argument("--max-sec", type=float, default=None,
                    help="只渲染前 N 秒（自检用）")
    a = ap.parse_args()
    render_version(a.version, a.repo, a.assets, a.out, a.audio, a.max_sec)
