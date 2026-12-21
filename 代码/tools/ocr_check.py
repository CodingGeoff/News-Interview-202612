# -*- coding: utf-8 -*-
"""
tools/ocr_check.py —— 用 OCR 把成片字幕抽出来，人工/自动核对

    python3 ocr_check.py 成片/12_xxx.mp4 --fps 1 --out ocr.txt
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rapidocr_onnxruntime import RapidOCR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from audio_tool import ffmpeg_exe
    tmp = tempfile.mkdtemp(prefix="ocr_")
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                    "-i", a.video, "-vf", f"fps={a.fps}", os.path.join(tmp, "f%06d.jpg")],
                   check=True)
    files = sorted(glob.glob(os.path.join(tmp, "*.jpg")))
    engine = RapidOCR()
    lines_out = []
    prev = None
    for i, f in enumerate(files):
        res, _ = engine(f)
        rows = []
        if res:
            for box, text, score in res:
                ys = [p[1] for p in box]
                rows.append((round(min(ys)), text))
        rows.sort()
        key = " | ".join(t for _, t in rows)
        if key != prev:
            t = i / a.fps
            lines_out.append(f"[{t:.0f}s] " + " || ".join(t for _, t in rows))
            prev = key
    text = "\n".join(lines_out)
    print(text)
    if a.out:
        open(a.out, "w").write(text)
    for f in files:
        os.remove(f)
    os.rmdir(tmp)


if __name__ == "__main__":
    main()
