# -*- coding: utf-8 -*-
"""
tools/align_audio.py —— 把成片里每句原声对齐回原始素材

用 10ms 帧包络做归一化互相关，找出「成片第几秒 ← 源素材第几秒」，
相关度 > 0.84 的基本可以确定。第 12 版的完整结果见 `技术文档.md`。

    python3 align_audio.py --repo /path/to/News-Interview-202612 \
                           --video 成片/12_xxx.mp4 \
                           --segs segs.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess

import librosa
import numpy as np

HOP = 160  # 10ms @16k


def env(y):
    return np.array([np.sqrt(np.mean(y[i:i + HOP] ** 2))
                     for i in range(0, len(y) - HOP, HOP)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--segs", required=True, help="JSON: [[name,t0,t1], ...]")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from audio_tool import ffmpeg_exe
    tmp = os.path.dirname(os.path.abspath(a.out or "align")) or "."
    os.makedirs(tmp, exist_ok=True)

    def to_wav(src, key):
        out = os.path.join(tmp, key + ".wav")
        if not os.path.exists(out):
            subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                            "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000", out],
                           check=True)
        return out

    clips = {}
    for p in sorted(glob.glob(os.path.join(a.repo, "采访路人*.mp4"))) + \
             sorted(glob.glob(os.path.join(a.repo, "[1234]*.mp4"))) + \
             [os.path.join(a.repo, "采访老师视频（和AI逐字稿对应）.mp4")]:
        key = os.path.basename(p).replace(".mp4", "")
        clips[key] = env(librosa.load(to_wav(p, key), sr=16000)[0])

    vid = os.path.abspath(a.video)
    e12 = env(librosa.load(to_wav(vid, "__video__"), sr=16000)[0])
    segs = json.load(open(a.segs))
    out = []
    for name, t0, t1 in segs:
        seg = e12[int(t0 * 100):int(t1 * 100)]
        seg = (seg - seg.mean()) / (seg.std() + 1e-9)
        L = len(seg)
        res = []
        for k, e in clips.items():
            if len(e) < L:
                continue
            best = (-2, 0)
            for off in range(0, len(e) - L, 4):
                w = e[off:off + L]
                w = (w - w.mean()) / (w.std() + 1e-9)
                c = float(np.mean(w * seg))
                if c > best[0]:
                    best = (c, off)
            res.append((best[0], k, best[1] * 160 / 16000))
        res.sort(reverse=True)
        out.append((name, t0, t1, res[:3]))
        print(f"{name} [{t0}-{t1}]")
        for c, k, o in res[:3]:
            print(f"    {c:.3f}  {k}  @{o:.2f}s")
    if a.out:
        json.dump([(n, t0, t1, [(round(c, 3), k, round(o, 2)) for c, k, o in r])
                   for n, t0, t1, r in out], open(a.out, "w"),
                  ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
