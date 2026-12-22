# -*- coding: utf-8 -*-
"""
make_v19.py —— 第 19 版：寻找李一杰（圣诞版，57 秒）

按组里 12 月的新创意重做：

  * **以绘画为主**：八张画是主角，每张画 = 一个「嫌疑人」；
  * 结构：标题「寻找李一杰」→ 三条线索 → 八位嫌疑人逐一登场（路人一句原声）
          → 悬念「到底谁才是李一杰？」→ 老师现场画自画像 → 揭露「这就是本尊」
          → 圣诞祝福收尾；
  * **字幕严格对齐音频**：每一段声音都取自原片真实素材，字幕文本按原片逐句
    转写稿人工校对（faster-whisper 做时间点对齐 + 逐条能量校验），不再沿用
    老版本里和音频对不上的旧烧入字幕；
  * **BGM**：自制「铃儿响叮当」旋律（公有领域）+ 雪橇铃 + 驱动低音，
    说话时自动下压（ducking）；
  * 时长 57.0 秒（< 60 秒），1920×1080 / 30fps / CRF 16。

用法：
    python3 make_v19.py --repo . --src 成片/新闻采访-第五组2.mp4 \
        --assets work/assets --out 成片/19_寻找李一杰_圣诞版_1080p.mp4
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile

import cv2
import numpy as np
import soundfile as sf

from audio_tool import (FPS_AUDIO, ffmpeg_exe, pluck, pad, note_freq, place,
                        mix, write_wav, sfx_pop, sfx_whoosh, chord_ending)
from engine import FPS, W, H, encode_frames, draw_text, draw_subtitle, paper_bg

# ================================================================ 结构
TITLE = "寻找李一杰"
MERRY = "Merry Christmas！"
JOKE = "我们不是来抓小三的，是来送圣诞祝福的"
GROUP_LINE = "新闻采访 · 第五组"
CREDITS = [
    "采访路人：谷紫贝、陈颖琳、史翔伊",
    "采访老师：翟绮琦、叶秋仪",
    "后期剪辑：陈冠臻",
]

# 场景表：dur 单位秒。kind 决定渲染方式。
# audio: (源 v16 时间 t0, 时长) —— 从 --src 里切；也可写 (None, None) 表示无。
SCENES = [
    dict(kind="title",   dur=1.5),
    dict(kind="campus",  dur=5.0, audio=(0.0, 5.0),
         sub="我们找了八个人，请他们画一个从没见过的人。"),
    dict(kind="clues",   dur=7.0, audio=(5.0, 7.5),
         sub="能告诉他们的只有三件事：李一杰、大学老师、学美术的。",
         clues=["李一杰", "大学老师", "学美术的"]),
    # —— 八位嫌疑人：画 + 一句路人原声 ——
    dict(kind="suspect", dur=3.0, art="art_mid4.jpg", no="①",
         sub="年轻有为的艺术家", audio=(30.68, 2.08)),
    dict(kind="suspect", dur=3.0, art="art_mid3.jpg", no="②",
         sub="所以他应该戴个眼镜", audio=(21.54, 1.24)),
    dict(kind="suspect", dur=3.0, art="art_mid2.jpg", no="③",
         sub="这就是刻板印象的画法", audio=(36.80, 3.00)),
    dict(kind="suspect", dur=3.0, art="art_mid1.jpg", no="④",
         sub="很会开玩笑的那种教授", audio=(44.80, 1.48)),
    dict(kind="suspect", dur=3.0, art="art1.jpg", no="⑤",
         sub="我只会画豆豆眼睛", audio=(48.30, 2.40)),
    dict(kind="suspect", dur=3.0, art="art2.jpg", no="⑥",
         sub="都比较喜欢宠物", audio=(60.70, 1.54)),
    dict(kind="suspect", dur=3.0, art="art3.jpg", no="⑦",
         sub="凭空想象，也画不来", audio=(65.90, 2.90)),
    dict(kind="suspect", dur=3.0, art="art4.jpg", no="⑧",
         sub="这个看着就很温文儒雅", audio=(13.40, 3.00)),
    dict(kind="suspense", dur=5.0),
    dict(kind="draw",    dur=7.0, video="px_t5.mp4", audio=(109.5, 7.0),
         sub="就是画呢，多久都能画，画一分钟也行。"),
    dict(kind="reveal",  dur=7.5),
]

TOTAL = sum(s["dur"] for s in SCENES)          # 57.0
CARD_COLOR = (243, 244, 234)
INK = (46, 44, 40)
RED = (178, 34, 44)


def _ff() -> str:
    return ffmpeg_exe()


def _run(cmd):
    subprocess.run(cmd, check=True)


# ================================================================ 素材
def load_art(path: str, box_h: int = 720) -> np.ndarray:
    """读画（白底黑笔），等比缩放到 box_h 高。"""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise SystemExit(f"读不到画作: {path}")
    if im.shape[2] == 4:
        a = im[:, :, 3:4].astype(np.float32) / 255
        im = (im[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    h, w = im.shape[:2]
    s = box_h / h
    return cv2.resize(im, (max(1, int(w * s)), box_h), interpolation=cv2.INTER_AREA)


def rotate_img(img: np.ndarray, angle: float, scale: float = 1.0) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    bv = (255, 255, 255, 0) if img.ndim == 3 and img.shape[2] == 4 else (255, 255, 255)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=bv)


def paste_center(bg: np.ndarray, fg: np.ndarray, cx: int, cy: int,
                 alpha: float = 1.0) -> np.ndarray:
    """把 fg 居中贴到 bg 上（alpha 混合）。"""
    h, w = fg.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    x1, y1 = x0 + w, y0 + h
    bx0, by0 = max(0, x0), max(0, y0)
    bx1, by1 = min(bg.shape[1], x1), min(bg.shape[0], y1)
    if bx1 <= bx0 or by1 <= by0:
        return bg
    fx0, fy0 = bx0 - x0, by0 - y0
    roi = bg[by0:by1, bx0:bx1].astype(np.float32)
    f = fg[fy0:fy0 + (by1 - by0), fx0:fx0 + (bx1 - bx0)].astype(np.float32)
    bg[by0:by1, bx0:bx1] = (f * alpha + roi * (1 - alpha)).astype(np.uint8)
    return bg


def draw_santa_hat(img: np.ndarray, cx: int, cy: int, scale: float = 1.0,
                   alpha: float = 1.0) -> np.ndarray:
    """在 (cx,cy) 画一顶圣诞帽（帽尖朝右上）。"""
    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    dr = ImageDraw.Draw(pil, "RGBA")
    s = scale
    # 帽身（红）
    dr.polygon([(cx - 70 * s, cy), (cx + 60 * s, cy - 8 * s),
                (cx + 95 * s, cy - 95 * s)], fill=(198, 40, 48, int(255 * alpha)))
    # 帽尖白球
    dr.ellipse([cx + 78 * s, cy - 128 * s, cx + 128 * s, cy - 78 * s],
               fill=(245, 245, 245, int(255 * alpha)))
    # 帽檐
    dr.rounded_rectangle([cx - 86 * s, cy - 14 * s, cx + 72 * s, cy + 26 * s],
                         radius=16 * s, fill=(245, 245, 245, int(255 * alpha)))
    return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


def tape(bg: np.ndarray, x: int, y: int, w: int = 150, h: int = 40,
         angle: float = -8) -> np.ndarray:
    """贴一条半透明胶带（PIL 旋转，避免 4 通道 warpAffine 的边界问题）。"""
    from PIL import Image, ImageDraw
    t = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(t).rectangle([0, 0, w - 1, h - 1], fill=(238, 232, 210, 175))
    t = t.rotate(angle, expand=True, resample=Image.BICUBIC)
    ta = np.array(t)
    h2, w2 = ta.shape[:2]
    x0, y0 = int(x - w2 / 2), int(y - h2 / 2)
    bx0, by0 = max(0, x0), max(0, y0)
    bx1, by1 = min(bg.shape[1], x0 + w2), min(bg.shape[0], y0 + h2)
    if bx1 <= bx0 or by1 <= by0:
        return bg
    a = ta[by0 - y0:by0 - y0 + (by1 - by0), bx0 - x0:bx0 - x0 + (bx1 - bx0), 3:4].astype(np.float32) / 255
    fg = ta[by0 - y0:by0 - y0 + (by1 - by0), bx0 - x0:bx0 - x0 + (bx1 - bx0), :3].astype(np.float32)
    roi = bg[by0:by1, bx0:bx1].astype(np.float32)
    bg[by0:by1, bx0:bx1] = (fg * a + roi * (1 - a)).astype(np.uint8)
    return bg


# ================================================================ BGM
_JINGLE = [
    (76, .5), (76, .5), (76, 1.0),
    (76, .5), (76, .5), (76, 1.0),
    (76, .5), (79, .5), (72, .5), (74, .5), (76, 1.5),
    (77, .5), (77, .5), (77, .5), (77, .5), (77, .5), (76, .5), (76, .5), (76, .5),
    (76, .5), (74, .5), (74, .5), (76, .5), (74, 1.0), (79, 1.0),
    (76, .5), (76, .5), (76, 1.0),
    (76, .5), (76, .5), (76, 1.0),
    (76, .5), (79, .5), (72, .5), (74, .5), (76, 1.5),
    (77, .75), (77, .25), (77, .5), (77, .5), (77, .5), (76, .5), (76, .5), (76, .5),
    (79, .5), (79, .5), (77, .5), (74, .5), (72, 1.5),
]
_JINGLE_BASS = [48, 48, 45, 41, 48, 48, 45, 43]   # C C A F C C A G


def sleigh_bell(dur: float = 0.09, sr: int = FPS_AUDIO) -> np.ndarray:
    n = int(dur * sr)
    rng = np.random.default_rng(11)
    y = rng.normal(0, 1, n).astype(np.float32)
    t = np.arange(n) / sr
    y = y * 0.5 + np.sin(2 * np.pi * 3200 * t) * 0.5 + np.sin(2 * np.pi * 4500 * t) * 0.35
    y *= np.exp(-t * 35)
    return y / (np.abs(y).max() + 1e-9) * 0.35


def jingle_bells(duration: float, bpm: float = 126.0,
                 sr: int = FPS_AUDIO) -> np.ndarray:
    """自制《铃儿响叮当》主题曲（公有领域旋律）：拨弦 + 雪橇铃 + 驱动低音。"""
    n = int(duration * sr)
    out = np.zeros(n, np.float32)
    beat = 60.0 / bpm
    t = 0.0
    bar = 0
    while t < duration:
        for midi, b in _JINGLE:
            d = b * beat
            if t >= duration:
                break
            s = int(t * sr)
            L = min(int(d * sr), n - s)
            if L <= 0:
                break
            out[s:s + L] += pluck(note_freq(midi), d, sr, gain=0.20)[:L]
            # 雪橇铃：每个八分音符的后半拍
            sb = int((t + beat * 0.5) * sr)
            bell = sleigh_bell(0.09, sr)
            if sb + len(bell) <= n:
                out[sb:sb + len(bell)] += bell * 0.5
            t += d
        # 每小节一个低音
        root = _JINGLE_BASS[bar % len(_JINGLE_BASS)]
        s = int((bar * 4 * beat) * sr)
        if s < n:
            seg = pad(note_freq(root), min(4 * beat, duration - bar * 4 * beat), sr, gain=0.30)
            out[s:s + len(seg)] += seg[:n - s]
        bar += 1
        if t > duration + 4 * beat:
            break
    # 轻限幅 + 整体音量
    out = out / (np.abs(out).max() + 1e-9) * 0.75
    # 首尾淡入淡出
    fi = int(0.05 * sr)
    fo = min(int(1.2 * sr), n)
    out[:fi] *= np.linspace(0, 1, fi)
    out[-fo:] *= np.linspace(1, 0, fo)
    return out.astype(np.float32)


# ================================================================ 渲染
class Vid:
    """顺序解码视频（内存只留一帧）。"""

    def __init__(self, path: str):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.idx = -1
        self.buf = None

    def at(self, t: float):
        j = int(t * self.fps)
        while self.idx < j:
            ok, f = self.cap.read()
            if not ok:
                break
            self.buf = f
            self.idx += 1
        return self.buf

    def close(self):
        self.cap.release()


def _ease_out_back(x: float) -> float:
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def render_frames(scenes, arts, teacher, vids, papers, dst, crf=16):
    """流式渲染。papers 是预生成的纸底，循环使用。"""
    # 场景时间轴
    t0s = []
    t = 0.0
    for s in scenes:
        t0s.append(t)
        t += s["dur"]

    def scene_at(t):
        for i, s in enumerate(scenes):
            if t0s[i] <= t < t0s[i] + s["dur"] - 1e-9:
                return i, t - t0s[i]
        return len(scenes) - 1, scenes[-1]["dur"]

    n = int(round(TOTAL * FPS))

    def gen():
        for k in range(n):
            t = k / FPS
            i, st = scene_at(t)
            s = scenes[i]
            knd = s["kind"]
            bg = papers[k % len(papers)].copy()

            if knd == "title":
                bg = _frame_title(bg, st, s)
            elif knd == "campus":
                v = vids["campus"].at(st)
                if v is not None:
                    bg = cv2.resize(v, (W, H), interpolation=cv2.INTER_LINEAR)
                bg = _dim(bg, 0.45)
            elif knd == "clues":
                bg = _frame_clues(bg, st, s)
            elif knd == "suspect":
                bg = _frame_suspect(bg, st, s, arts)
            elif knd == "suspense":
                bg = _frame_suspense(bg, st, s, arts)
            elif knd == "draw":
                v = vids["draw"].at(st)
                if v is not None:
                    bg = cv2.resize(v, (W, H), interpolation=cv2.INTER_LINEAR)
                bg = _frame_draw_overlay(bg, st, s)
            elif knd == "reveal":
                bg = _frame_reveal(bg, st, s, teacher)

            if s.get("sub"):
                bg = draw_subtitle(bg, s["sub"], size=46)
            yield bg

    encode_frames(gen(), dst, fps=FPS, crf=crf, threads=1)
    for v in vids.values():
        v.close()
    return dst


def _dim(img, a):
    return (img.astype(np.float32) * (1 - a) + np.array([20, 20, 24], np.float32) * a).astype(np.uint8)


def _frame_title(bg, st, s):
    # 大标题砸入 + 圣诞帽 + 问号
    p = min(1.0, st / 0.45)
    sc = 0.6 + 0.4 * _ease_out_back(p)
    bg = draw_text(bg, TITLE, (W / 2, 430), size=int(150 * sc),
                   color=INK, serif=True, bold=True,
                   outline=(243, 244, 234), outline_width=3)
    bg = draw_text(bg, "八个人 · 八张画 · 八个「李一杰」", (W / 2, 600),
                   size=44, color=(110, 106, 98), serif=True)
    if st > 0.5:
        bg = draw_text(bg, "？", (W / 2 + 430, 300), size=170,
                       color=RED, serif=True, bold=True, alpha=min(1, (st - 0.5) / 0.3))
    bg = draw_santa_hat(bg, W // 2, 330, scale=1.15, alpha=min(1, st / 0.4))
    return bg


def _frame_clues(bg, st, s):
    clues = s.get("clues", [])
    n = len(clues)
    for i, c in enumerate(clues):
        t_in = 0.35 + i * 1.1
        p = np.clip((st - t_in) / 0.4, 0, 1)
        if p <= 0:
            continue
        sc = 0.5 + 0.5 * _ease_out_back(p)
        w = 420
        x = W / 2 + (i - (n - 1) / 2) * (w + 60)
        y = 520
        # 卡片
        card = np.full((240, w, 3), 252, np.uint8)
        card = cv2.copyMakeBorder(card, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(226, 220, 205))
        card = rotate_img(card, (-1) ** i * 2.0, sc)
        bg = paste_center(bg, card, int(x), int(y), alpha=p)
        bg = draw_text(bg, c, (int(x), int(y)), size=int(64 * sc),
                       color=INK, serif=True, bold=True, alpha=p,
                       outline=(255, 255, 255), outline_width=2)
        if p > 0.6:
            bg = tape(bg, int(x), int(y) - 130 * sc, angle=-10 * (-1) ** i)
    bg = draw_text(bg, "线 索", (W / 2, 220), size=58, color=(120, 116, 108), serif=True)
    return bg


def _frame_suspect(bg, st, s, arts):
    art = arts[s["art"]]
    p = min(1.0, st / 0.4)
    sc = 0.62 + 0.38 * _ease_out_back(p)
    ang = -3.0 * (1 - p)
    rot = rotate_img(art, ang, sc)
    # 卡片底
    ch, cw = rot.shape[:2]
    card = np.full((ch + 90, cw + 90, 3), 255, np.uint8)
    card = cv2.copyMakeBorder(card, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(228, 222, 208))
    card = rotate_img(card, ang, sc)
    bg = paste_center(bg, card, W // 2, 500, alpha=0.96)
    bg = paste_center(bg, rot, W // 2, 500, alpha=min(1, p * 1.4))
    bg = tape(bg, W // 2, 500 - ch * sc / 2 - 40, angle=-8)
    # 嫌疑人编号（红色印章风）
    lab = f"嫌疑人 {s['no']}"
    bg = draw_text(bg, lab, (120, 140), size=50, color=RED, serif=True, bold=True,
                   outline=(255, 255, 255), outline_width=3, alpha=min(1, p * 1.5))
    return bg


def _frame_suspense(bg, st, s, arts):
    bg = _dim(bg, 0.75)
    order = ["art_mid4.jpg", "art_mid3.jpg", "art_mid2.jpg", "art_mid1.jpg",
             "art1.jpg", "art2.jpg", "art3.jpg", "art4.jpg"]
    per = 0.42
    idx = int(st / per)
    if idx < len(order):
        local = st - idx * per
        a = min(1.0, local / 0.12) * (1 - np.clip((local - per + 0.12) / 0.12, 0, 1))
        art = arts[order[idx]]
        h, w = art.shape[:2]
        s2 = 520 / h
        art2 = cv2.resize(art, (int(w * s2), 520))
        bg = paste_center(bg, art2, W // 2, 480, alpha=a)
        bg = draw_text(bg, f"嫌疑人 {['①','②','③','④','⑤','⑥','⑦','⑧'][idx]}",
                       (W - 190, 170), size=46, color=(240, 240, 240), alpha=a)
    if st > 3.6:
        a = min(1.0, (st - 3.6) / 0.4)
        bg = draw_text(bg, "到底谁才是李一杰？", (W / 2, 880), size=72,
                       color=(245, 243, 235), serif=True, bold=True, alpha=a,
                       outline=(20, 20, 24), outline_width=4)
    return bg


def _frame_draw_overlay(bg, st, s):
    # 右上角倒计时（呼应「限时一分钟」）
    total = s["dur"]
    remain = max(0.0, total - st)
    txt = f"0:{int(remain):02d}"
    bg = draw_text(bg, "限时挑战", (W - 190, 130), size=40,
                   color=(245, 243, 235), outline=(20, 20, 24), outline_width=3)
    col = (220, 60, 60) if remain < 2.5 else (245, 243, 235)
    bg = draw_text(bg, txt, (W - 190, 210), size=72, color=col, bold=True,
                   outline=(20, 20, 24), outline_width=3)
    return bg


def _frame_reveal(bg, st, s, teacher):
    p = min(1.0, st / 0.5)
    sc = 0.5 + 0.5 * _ease_out_back(p)
    th, tw = teacher.shape[:2]
    s2 = 620 / th
    t2 = cv2.resize(teacher, (int(tw * s2), 620))
    bg = paste_center(bg, t2, W // 2, 470, alpha=p)
    if st > 0.35:
        bg = draw_santa_hat(bg, W // 2 + int(tw * s2 * 0.28), 470 - 310,
                            scale=0.85, alpha=min(1, (st - 0.35) / 0.3))
    if st > 0.9:
        a = min(1.0, (st - 0.9) / 0.4)
        bg = draw_text(bg, "原来这就是李一杰！", (W / 2, 850), size=66,
                       color=RED, serif=True, bold=True, alpha=a,
                       outline=(255, 255, 255), outline_width=3)
    if st > 2.2:
        a = min(1.0, (st - 2.2) / 0.4)
        bg = draw_text(bg, MERRY, (W / 2, 130), size=80, color=(178, 34, 44),
                       serif=True, bold=True, alpha=a,
                       outline=(255, 255, 255), outline_width=3)
    if st > 3.2:
        a = min(1.0, (st - 3.2) / 0.4)
        bg = draw_text(bg, JOKE, (W / 2, 900), size=40, color=(90, 88, 80),
                       serif=True, alpha=a)
    if st > 4.2:
        a = min(1.0, (st - 4.2) / 0.4)
        bg = draw_text(bg, GROUP_LINE, (W / 2, 960), size=30,
                       color=(120, 116, 108), serif=True, alpha=a)
        for j, line in enumerate(CREDITS):
            bg = draw_text(bg, line, (W / 2, 1000 + 38 * j), size=28,
                           color=(96, 92, 84), alpha=a)
    return bg


# ================================================================ 音频
def build_audio(src, dst, tmp, scenes):
    # 1) BGM（立体声）
    m1 = jingle_bells(TOTAL + 1.0)[:int(TOTAL * FPS_AUDIO)]
    music = np.stack([m1, m1], axis=1).astype(np.float32)

    # 2) 人声切片
    speech = np.zeros((len(music), 2), np.float32)
    t = 0.0
    regions = []
    for s in scenes:
        a = s.get("audio")
        if a:
            t0, dur = a
            wav = os.path.join(tmp, f"sp_{t:.2f}.wav")
            _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
                  "-ss", f"{t0:.2f}", "-t", f"{dur:.2f}", "-i", src,
                  "-vn", "-ar", "48000", "-ac", "2", wav])
            y, sr = sf.read(wav, dtype="float32")
            if y.ndim == 1:
                y = np.stack([y, y], 1)
            st = int(t * sr)
            m = min(len(y), len(speech) - st)
            if m > 0:
                speech[st:st + m] += y[:m]
            regions.append((t, t + dur))
        t += s["dur"]

    # 3) 配乐按人声下压
    gain = np.ones(len(music), np.float32)
    for a, b in regions:
        i0, i1 = int(a * FPS_AUDIO), int(b * FPS_AUDIO)
        i0, i1 = max(0, i0 - 900), min(len(gain), i1 + 900)
        gain[i0:i1] = 0.34
    k = int(0.06 * FPS_AUDIO)
    gain = np.convolve(gain, np.ones(k) / k, mode="same")
    music = music * gain[:, None]

    # 4) 音效（单声道 → 立体声）
    def st(x):
        return np.stack([x, x], axis=1).astype(np.float32)

    t = 0.0
    for s in scenes:
        if s["kind"] == "title":
            place(music, st(sfx_pop(0.14, FPS_AUDIO, 520)), t + 0.05, gain=0.8)
        if s["kind"] == "suspect":
            place(music, st(sfx_pop(0.12, FPS_AUDIO, 700)), t + 0.02, gain=0.7)
        if s["kind"] in ("suspense", "reveal"):
            place(music, st(sfx_whoosh(0.4, FPS_AUDIO)), t + 0.02, gain=0.8)
        if s["kind"] == "clues":
            for j in range(3):
                place(music, st(sfx_pop(0.1, FPS_AUDIO, 600 + j * 120)),
                      t + 0.35 + j * 1.1, gain=0.6)
        t += s["dur"]
    place(music, st(chord_ending(2.2, FPS_AUDIO)), TOTAL - 2.6, gain=0.8)

    out = music + speech
    out = out / (np.abs(out).max() + 1e-9) * 0.92
    # 末尾 0.8s 淡出
    fo = int(0.8 * FPS_AUDIO)
    out[-fo:] *= np.linspace(1, 0, fo)[:, None]
    write_wav(out, dst, FPS_AUDIO)
    return dst


# ================================================================ 主流程
def build(src, out, repo, assets_dir, workdir=None, crf=20):
    tmp = workdir or tempfile.mkdtemp(prefix="v19_")
    try:
        arts = {os.path.splitext(f)[0] + ".jpg": load_art(os.path.join(assets_dir, f))
                for f in sorted(os.listdir(assets_dir))
                if f.startswith("art") and f.endswith(".jpg")}
        teacher = cv2.imread(os.path.join(tmp, "teacher_self.png")) \
            if os.path.exists(os.path.join(tmp, "teacher_self.png")) else None
        if teacher is None:
            teacher = load_art(os.path.join(repo, "老师对自己的简笔画.jpg"), 620)

        papers = [paper_bg(W, H, seed=100 + i) for i in range(4)]
        vids = {
            "campus": Vid(os.path.join(assets_dir, "cam8.mp4")),
            "draw": Vid(os.path.join(assets_dir, "px_t5.mp4")),
        }
        body = os.path.join(tmp, "body.mp4")
        render_frames(SCENES, arts, teacher, vids, papers, body, crf=crf)

        wav = os.path.join(tmp, "audio.wav")
        build_audio(src, wav, tmp, SCENES)

        aac = os.path.join(tmp, "audio.m4a")
        import soundfile as _sf
        dur = _sf.info(wav).frames / _sf.info(wav).samplerate
        _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
              "-i", wav, "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
              "-ac", "2", "-af", f"apad=whole_dur={dur}", "-t", f"{dur}", aac])

        cap = cv2.VideoCapture(body)
        n_vid = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        dur_v = n_vid / FPS
        _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
              "-i", body, "-i", aac, "-c:v", "copy", "-c:a", "copy",
              "-t", f"{dur_v}", "-movflags", "+faststart", out])
    finally:
        if workdir is None:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--crf", type=int, default=20)
    a = ap.parse_args()
    build(a.src, a.out, a.repo, a.assets, a.workdir, a.crf)


if __name__ == "__main__":
    main()
