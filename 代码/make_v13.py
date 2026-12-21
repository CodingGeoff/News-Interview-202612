# -*- coding: utf-8 -*-
"""
make_v13.py —— 第 13 版：基于第 12 版再编辑

    成片 = 12 版全片 1.5×（保调变速）+ 重做片尾（暖白纸面 + 校徽，去掉压暗的校园空镜）

用法：
    python3 make_v13.py --repo /path/to/News-Interview-202612 \
                        --src 成片/12_八个人八种想象_校徽落版_1080p.mp4 \
                        --out 成片/13_八个人八种想象_校徽落版_1080p.mp4
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile

import cv2
import numpy as np

from audio_tool import ffmpeg_exe
from engine import FPS


def speed_up(src: str, dst: str, tempo: float):
    """画面 setpts + 声音 rubberband，保调变速。"""
    ff = ffmpeg_exe()
    tmp_v = dst + ".v.mp4"
    tmp_a = dst + ".a.m4a"
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", src, "-an", "-vf", f"setpts=PTS/{tempo}",
                    "-r", str(FPS), "-c:v", "libx264", "-preset", "medium",
                    "-crf", "18", "-pix_fmt", "yuv420p", tmp_v], check=True)
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", src, "-vn", "-af", f"rubberband=tempo={tempo}",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", tmp_a],
                   check=True)
    return tmp_v, tmp_a


def make_paper_logo_card(bg_frame: np.ndarray, logo_path: str,
                         out_mp4: str, dur: float = 4.5,
                         logo_size: int = 380, fade_in: float = 0.6,
                         fade_out: float = 0.7):
    """纸面 + 居中的校徽，淡入淡出。"""
    lg = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
    lg = cv2.resize(lg, (logo_size, logo_size), interpolation=cv2.INTER_AREA)
    a = lg[:, :, 3:4].astype(np.float32) / 255.0
    bgr = lg[:, :, :3].astype(np.float32)
    y0 = bg_frame.shape[0] // 2 - logo_size // 2
    x0 = bg_frame.shape[1] // 2 - logo_size // 2
    n = int(dur * FPS)
    tmpdir = tempfile.mkdtemp(prefix="card_")
    try:
        for k in range(n):
            t = k / FPS
            frame = bg_frame.astype(np.float32).copy()
            if t < fade_in:
                al = t / fade_in
            elif t > dur - fade_out:
                al = max(0.0, (dur - t) / fade_out)
            else:
                al = 1.0
            roi = frame[y0:y0 + logo_size, x0:x0 + logo_size]
            comp = bgr * a * al + roi * (1 - a * al)
            frame[y0:y0 + logo_size, x0:x0 + logo_size] = comp
            if t > dur - fade_out:
                frame *= max(0.0, (dur - t) / fade_out)
            cv2.imwrite(os.path.join(tmpdir, f"f{k:04d}.png"),
                        np.clip(frame, 0, 255).astype(np.uint8))
        ff = ffmpeg_exe()
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y",
                        "-framerate", str(FPS), "-i", os.path.join(tmpdir, "f%04d.png"),
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                        "-pix_fmt", "yuv420p", out_mp4], check=True)
    finally:
        for f in os.listdir(tmpdir):
            os.remove(os.path.join(tmpdir, f))
        os.rmdir(tmpdir)


def build(src: str, out: str, repo: str, tempo: float = 1.5,
          cut: float = 125.333, card_dur: float = 4.5):
    ff = ffmpeg_exe()
    tmp = tempfile.mkdtemp(prefix="v13_")
    try:
        body_v, body_a = speed_up(src, os.path.join(tmp, "sped"), tempo)
        # 取片身（切到纸色帧）
        body_trim = os.path.join(tmp, "body_trim.mp4")
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y",
                        "-i", body_v, "-vf", f"trim=0:{cut/tempo},setpts=PTS-STARTPTS",
                        "-r", str(FPS), "-c:v", "libx264", "-preset", "medium",
                        "-crf", "18", "-pix_fmt", "yuv420p", "-an", body_trim],
                       check=True)
        # 纸色底帧
        bg_png = os.path.join(tmp, "bg.png")
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y",
                        "-sseof", "-0.05", "-i", body_trim, "-update", "1",
                        "-q:v", "2", bg_png], check=True)
        bg = cv2.imread(bg_png)
        logo = os.path.join(repo, "参考资料/标识/广外校徽.png")
        card = os.path.join(tmp, "card.mp4")
        make_paper_logo_card(bg, logo, card, dur=card_dur)
        # 拼接
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w") as f:
            f.write(f"file '{body_trim}'\nfile '{card}'\n")
        vfinal = os.path.join(tmp, "video.mp4")
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "concat", "-safe", "0", "-i", lst,
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-an", vfinal], check=True)
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y",
                        "-i", vfinal, "-i", body_a, "-c:v", "copy",
                        "-c:a", "copy", "-movflags", "+faststart", out], check=True)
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
    ap.add_argument("--tempo", type=float, default=1.5)
    a = ap.parse_args()
    build(a.src, a.out, a.repo, tempo=a.tempo)


if __name__ == "__main__":
    main()
