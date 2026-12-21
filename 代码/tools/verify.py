# -*- coding: utf-8 -*-
"""
tools/verify.py —— 成片自检

检查项：
  1. 时长 / 分辨率 / 帧率 / 音轨；
  2. 响度（EBU R128 综合响度）；
  3. 字幕是否落在人声上（字幕窗口内的实测语音能量）；
  4. 片尾是否过暗（末段平均亮度）；
  5. 片尾校徽是否存在（中央区域暗像素）。

    python3 verify.py 成片/14_xxx.mp4 --subs subs.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--subs", default=None, help="JSON: [[t0,t1], ...] 字幕窗口")
    a = ap.parse_args()
    from audio_tool import ffmpeg_exe
    ff = ffmpeg_exe()

    print("== 基本信息 ==")
    r = subprocess.run([ff, "-hide_banner", "-i", a.video],
                       capture_output=True, text=True)
    for line in r.stderr.splitlines():
        if "Duration" in line or "Stream" in line:
            print("  " + line.strip())

    print("== 响度 ==")
    r = subprocess.run([ff, "-hide_banner", "-i", a.video, "-af",
                        "loudnorm=print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    tail = r.stderr.strip().splitlines()[-12:]
    for line in tail:
        if any(k in line for k in ("input_i", "input_tp", "input_lra", "input_thresh")):
            print("  " + line.strip())

    print("== 画面 ==")
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    last = None
    dark = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        last = fr
    g = cv2.cvtColor(last, cv2.COLOR_BGR2GRAY)
    print(f"  末帧平均亮度={g.mean():.1f}（<120 可能偏暗）")
    cen = g[int(g.shape[0] * 0.35):int(g.shape[0] * 0.65),
            int(g.shape[1] * 0.35):int(g.shape[1] * 0.65)]
    print(f"  末帧中央 30% 暗像素={int((cen < 180).sum())}（校徽存在则 >10000）")
    cap.release()

    if a.subs:
        print("== 字幕落在人声上？ ==")
        wav = a.video + ".chk.wav"
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y",
                        "-i", a.video, "-vn", "-ac", "1", "-ar", "16000", wav],
                       check=True)
        import librosa
        y, sr = librosa.load(wav, sr=16000)
        hop = 160
        rms = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2))
                        for i in range(0, len(y) - hop, hop)])
        db = 20 * np.log10(rms + 1e-9)
        bad = 0
        for t0, t1 in json.load(open(a.subs)):
            seg = db[int(t0 * 100):int(t1 * 100)]
            if len(seg) == 0:
                continue
            peak = seg.max()
            if peak < -45:
                bad += 1
                print(f"  [{t0}-{t1}] 峰值 {peak:.1f} dB  ← 可能落在静音上")
        print(f"  共 {len(json.load(open(a.subs)))} 条，可疑 {bad} 条")
        os.remove(wav)


if __name__ == "__main__":
    main()
