# -*- coding: utf-8 -*-
"""

make_v14.py —— 第 14 版：原速 + 旁白 1.25× + 纯色底校徽落版

    基于第 12 版：
      1. 画面整体**不加速**（保持原速）；
      2. 只有三段旁白（TTS）用 rubberband 保调变速到 1.25×，
         段落缩短后空出来的时间用紧随其后的配乐补齐，总时长不变；
      3. 旁白字幕按新的（缩短后的）时间重烧，避免字幕拖在声音后面；
      4. 片尾换成**纯色底 + 居中校徽**（不再是纸感/笔记框，也不是压暗的校园空镜）。

用法：
    python3 make_v14.py --repo /path/to/News-Interview-202612 \
                        --src 成片/12_八个人八种想象_校徽落版_1080p.mp4 \
                        --out 成片/14_八个人八种想象_校徽落版_1080p.mp4
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile

import cv2
import numpy as np
import soundfile as sf

from audio_tool import ffmpeg_exe
from engine import FPS, W, H, encode_frames, draw_subtitle

# 三段旁白的**语音**窗口（用 250–3500Hz 包络实测）+ 字幕文案
NARRATION = [
    (0.65, 3.55, "我们找了八个人，请他们画一个从没见过的人。"),
    (4.70, 10.85, "能告诉他们的只有三件事：李一杰、大学老师、学美术的。"),
    (72.70, 75.40, "现在，我们把画拿给他本人看看。"),
]
NARR_TEMPO = 1.25

# 片尾：从这一帧（12 版的纸色帧）之后全部替换
CUT = 125.333

# 第 12 版里旁白字幕实际占据的范围（比语音宽，实测亮度掩码得到）。
# 擦字幕只在这两段里做，避免误伤采访字幕。
ERASE_WINS = [(0.60, 13.40), (72.40, 78.80)]

# 字幕带（画面底部；第 12 版字幕在 y≈985–1035）
BAND_Y0, BAND_Y1 = 960, 1055


def _ff() -> str:
    return ffmpeg_exe()


def _speed(src, dst, tempo):
    subprocess.run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
                    "-i", src, "-af", f"rubberband=tempo={tempo}",
                    "-ar", "48000", "-ac", "2", dst], check=True)


def build_plan(regions, tempo: float, total: float):
    """把成片时间轴切成 copy / sped 段，返回 [(类型, 源t0, 源t1, 新t0, 新t1)]。

    sped 段末尾多出来的时间用紧随其后的配乐补齐（copy 段），
    因此**总时长不变**，后续画面/声音仍然对得上。
    """
    plan = []
    prev = 0.0
    new = 0.0
    for s, e in regions:
        if s > prev:
            plan.append(("copy", prev, s, new, new + (s - prev)))
            new += s - prev
        d = e - s
        nd = d / tempo
        plan.append(("sped", s, e, new, new + nd))
        new += nd
        gap = d - nd
        if gap > 1e-3:
            plan.append(("copy", e, min(total, e + gap), new, new + gap))
            new += gap
        prev = e
    if prev < total:
        plan.append(("copy", prev, total, new, new + (total - prev)))
        new += total - prev
    return plan


def rebuild_audio(src: str, dst: str, regions, tempo: float):
    """按 plan 重建音频，返回 (总时长, plan)。"""
    tmp = tempfile.mkdtemp(prefix="a14_")
    try:
        full = os.path.join(tmp, "full.wav")
        subprocess.run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
                        "-i", src, "-vn", "-ar", "48000", "-ac", "2", full],
                       check=True)
        y, sr = sf.read(full, dtype="float32")
        total = len(y) / sr
        plan = build_plan(regions, tempo, total)

        final = []
        for i, (kind, a0, a1, _, _) in enumerate(plan):
            seg = y[int(a0 * sr):int(a1 * sr)]
            if kind == "copy":
                final.append(seg)
            else:
                wav = os.path.join(tmp, f"seg{i}.wav")
                spd = os.path.join(tmp, f"spd{i}.wav")
                sf.write(wav, seg, sr, subtype="PCM_16")
                _speed(wav, spd, tempo)
                ys, _ = sf.read(spd, dtype="float32")
                final.append(ys)
                os.remove(wav)
                os.remove(spd)
        y2 = np.concatenate(final) if final else y
        sf.write(dst, y2, sr, subtype="PCM_16")
        return len(y2) / sr, plan
    finally:
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)


# ---------------------------------------------------------------- 字幕重烧

def erase_subtitle(fr: np.ndarray) -> np.ndarray:
    """擦掉底部字幕。

    字幕是「亮字 + 黑描边」，背景（校园）偏暗、纸面虽亮但没有描边，
    所以用「亮 且 邻近有暗」作为掩码，能只框住文字、不碰纸面。
    """
    band = fr[BAND_Y0:BAND_Y1]
    g = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    dark = (g < 110).astype(np.uint8)
    near_dark = cv2.dilate(dark, np.ones((7, 7), np.uint8))
    m = ((g > 195) & (near_dark > 0)).astype(np.uint8) * 255
    if m.sum() < 200:
        return fr
    m = cv2.dilate(m, np.ones((5, 5), np.uint8), iterations=2)
    full = np.zeros(fr.shape[:2], np.uint8)
    full[BAND_Y0:BAND_Y1] = m
    return cv2.inpaint(fr, full, 7, cv2.INPAINT_TELEA)


def reburn_body(src: str, dst: str, cut: float, plan, tempo: float):
    """逐帧处理片身：擦掉旧旁白字幕，按新时间重烧。"""
    new_subs = []
    for s, e, txt in NARRATION:
        for kind, a0, a1, n0, n1 in plan:
            if kind == "sped" and abs(a0 - s) < 1e-6 and abs(a1 - e) < 1e-6:
                new_subs.append((n0, n1, txt))
                break

    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS

    def gen():
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            t = i / fps
            if t >= cut:
                break
            if any(a <= t < b for a, b in ERASE_WINS):
                fr = erase_subtitle(fr)
            for a, b, txt in new_subs:
                if a <= t < b:
                    fr = draw_subtitle(fr, txt)
                    break
            yield fr
            i += 1
        cap.release()

    encode_frames(gen(), dst, fps=fps)
    return new_subs


# ---------------------------------------------------------------- 落版

def make_solid_logo_card(color_rgb, logo_path, out_mp4, dur, logo_size=380,
                         fade_in=0.8, fade_out=1.0):
    lg = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
    lg = cv2.resize(lg, (logo_size, logo_size), interpolation=cv2.INTER_AREA)
    a = lg[:, :, 3:4].astype(np.float32) / 255.0
    bgr = lg[:, :, :3].astype(np.float32)
    base = np.zeros((H, W, 3), np.float32)
    base[:] = np.array(color_rgb, np.float32)[::-1]
    y0, x0 = H // 2 - logo_size // 2, W // 2 - logo_size // 2
    n = int(dur * FPS)

    def gen():
        for k in range(n):
            t = k / FPS
            al = t / fade_in if t < fade_in else (
                max(0.0, (dur - t) / fade_out) if t > dur - fade_out else 1.0)
            frame = base.copy()
            roi = frame[y0:y0 + logo_size, x0:x0 + logo_size]
            frame[y0:y0 + logo_size, x0:x0 + logo_size] = (
                bgr * a * al + roi * (1 - a * al))
            if t > dur - fade_out:
                frame *= max(0.0, (dur - t) / fade_out)
            yield np.clip(frame, 0, 255).astype(np.uint8)

    encode_frames(gen(), out_mp4, fps=FPS)


# ---------------------------------------------------------------- 主流程

def build(src, out, repo, color=(247, 245, 240), tempo=NARR_TEMPO):
    ff = _ff()
    tmp = tempfile.mkdtemp(prefix="v14_")
    try:
        # 1) 音频
        audio = os.path.join(tmp, "audio.wav")
        total, plan = rebuild_audio(src, audio,
                                    [(s, e) for s, e, _ in NARRATION], tempo)
        aac = os.path.join(tmp, "audio.m4a")
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y",
                        "-i", audio, "-c:a", "aac", "-b:a", "192k", aac],
                       check=True)
        # 2) 片身：原速，重烧旁白字幕
        body = os.path.join(tmp, "body.mp4")
        new_subs = reburn_body(src, body, CUT, plan, tempo)
        print("新字幕窗口:", [(round(a, 2), round(b, 2)) for a, b, _ in new_subs])
        # 3) 纯色底校徽落版
        card_dur = total - CUT
        card = os.path.join(tmp, "card.mp4")
        make_solid_logo_card(color, os.path.join(repo, "参考资料/标识/广外校徽.png"),
                             card, card_dur)
        # 4) 拼接 + 音频
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w") as f:
            f.write(f"file '{body}'\nfile '{card}'\n")
        vfinal = os.path.join(tmp, "video.mp4")
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "concat", "-safe", "0", "-i", lst,
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-an", vfinal], check=True)
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y",
                        "-i", vfinal, "-i", aac, "-c:v", "copy", "-c:a", "copy",
                        "-movflags", "+faststart", out], check=True)
    finally:
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tempo", type=float, default=NARR_TEMPO)
    a = ap.parse_args()
    build(a.src, a.out, a.repo, tempo=a.tempo)


if __name__ == "__main__":
    main()
