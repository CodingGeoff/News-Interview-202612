# -*- coding: utf-8 -*-
"""
verify_v16.py —— 第 16 版自测

检查四件事：
  1. 规格：时长 / 帧率 / 分辨率 / 音轨与第 15 版一致；
  2. 画面：原来的硬切点不再是「一帧跳变」，全片最大帧差显著下降；
  3. 配乐：11.4–13.8s、78.0–79.8s 两处不再有深坑（80–800Hz 包络）；
  4. 内容：非切换区画面与第 15 版一致，字幕仍在。

用法：
    python3 代码/tools/verify_v16.py --repo /path/to/News-Interview-202612 \
                                     --v15 成片/15_...mp4 --v16 成片/16_...mp4
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from make_v16 import CUTS, MUSIC_HOLES, _ff, _music_env  # noqa: E402


def probe(path: str) -> dict:
    cmd = [_ff(), "-hide_banner", "-i", path]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stderr
    d = {}
    for line in out.splitlines():
        if "Duration" in line:
            d["duration"] = line.split("Duration:")[1].split(",")[0].strip()
        if "Stream #0:0" in line:
            d["video"] = line.strip()
        if "Stream #0:1" in line:
            d["audio"] = line.strip()
    return d


def frame_diffs(path: str) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    prev = None
    d = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            d.append(float(np.abs(g.astype(np.int32) - prev.astype(np.int32)).mean()))
        prev = g
    cap.release()
    return np.array(d)


def music_env(path: str) -> np.ndarray:
    import librosa
    tmp = tempfile.mkdtemp(prefix="vfy_")
    try:
        wav = os.path.join(tmp, "a.wav")
        subprocess.run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
                        "-i", path, "-vn", "-ar", "16000", "-ac", "1", wav],
                       check=True)
        y, _ = librosa.load(wav, sr=16000)
        return _music_env(y)
    finally:
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)


def content_match(v15: str, v16: str, cuts, fade_card=0.5, fade_video=0.3):
    """比较非切换区的画面差异。"""
    ca, cb = cv2.VideoCapture(v15), cv2.VideoCapture(v16)
    skip = []
    for t, kind in cuts:
        L = (fade_card if kind == "card" else fade_video)
        skip.append((int((t - L) * 30), int((t + L) * 30)))
    diffs = []
    i = 0
    while True:
        oa, ra = ca.read()
        ob, rb = cb.read()
        if not oa or not ob:
            break
        if not any(a <= i < b for a, b in skip):
            diffs.append(float(np.abs(ra.astype(np.int32) - rb.astype(np.int32)).mean()))
        i += 1
    ca.release()
    cb.release()
    return float(np.mean(diffs)), float(np.max(diffs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--v15", required=True)
    ap.add_argument("--v16", required=True)
    a = ap.parse_args()
    p15 = os.path.join(a.repo, a.v15)
    p16 = os.path.join(a.repo, a.v16)

    print("== 1. 规格 ==")
    for tag, p in (("v15", p15), ("v16", p16)):
        d = probe(p)
        print(f"  {tag}: {d.get('duration')}")
        print(f"       {d.get('video')}")
        print(f"       {d.get('audio')}")

    print("== 2. 画面切换 ==")
    d15 = frame_diffs(p15)
    d16 = frame_diffs(p16)
    print(f"  v15 最大帧差 {d15.max():.1f}   v16 最大帧差 {d16.max():.1f}")
    for t, kind in CUTS:
        i = int(t * 30)
        lo, hi = max(0, i - 20), min(len(d16), i + 20)
        print(f"   t={t:6.2f} ({kind:5s})  v15 窗口峰值 {d15[lo:hi].max():6.1f}"
              f"   v16 窗口峰值 {d16[lo:hi].max():6.1f}")

    print("== 3. 配乐 ==")
    e15 = music_env(p15)
    e16 = music_env(p16)
    n = min(len(e15), len(e16))
    e15, e16 = e15[:n], e16[:n]
    for a, b in MUSIC_HOLES:
        i0, i1 = int(a * 100), int(b * 100)
        print(f"   {a:5.1f}-{b:5.1f}s  最低 v15 {e15[i0:i1].min():6.1f} dB"
              f"   v16 {e16[i0:i1].min():6.1f} dB")
    base = np.median(e16[int(20 * 100):int(120 * 100)])
    print(f"   v16 全片中位 {base:.1f} dB，最低 {e16[int(5*100):int(128*100)].min():.1f} dB")

    print("== 4. 内容 ==")
    m, mx = content_match(p15, p16, CUTS)
    print(f"   非切换区与 v15 平均差 {m:.2f} / 255，最大 {mx:.1f}")


if __name__ == "__main__":
    main()
