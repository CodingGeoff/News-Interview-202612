# -*- coding: utf-8 -*-
"""
asr_tool.py —— 本地中文语音识别（faster-whisper，CTranslate2，无需 torch）

用途：给第 19 版做「字幕跟实际音频严格对齐」——
    不再沿用老版本烧进的旧字幕，而是对真正选用的每一段音频重新识别，
    按识别出的时间戳生成字幕。

模型：whisper-small（int8，CPU），language="zh"，initial_prompt 强制简体中文。
模型会缓存到 ~/.cache/huggingface，首次运行需联网下载（约 500 MB）。
"""

from __future__ import annotations

import os

import numpy as np
import soundfile as sf

_MODEL = None
_MODEL_NAME = os.environ.get("ASR_MODEL", "small")


def _model():
    global _MODEL
    if _MODEL is None:
        from faster_whisper import WhisperModel
        _MODEL = WhisperModel(_MODEL_NAME, device="cpu",
                              compute_type="int8")
    return _MODEL


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    """读成单声道 float32（16 kHz）。mp4/mov 等先交给 ffmpeg 解码。"""
    import subprocess
    from audio_tool import ffmpeg_exe
    ext = os.path.splitext(str(path))[1].lower()
    if ext in (".wav", ".flac", ".ogg"):
        y, s = sf.read(path, dtype="float32", always_2d=False)
        if y.ndim == 2:
            y = y.mean(axis=1)
    else:
        r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                            "-i", str(path), "-vn", "-ar", str(sr), "-ac", "1",
                            "-f", "f32le", "-"],
                           capture_output=True, check=True)
        y = np.frombuffer(r.stdout, np.float32)
        s = sr
    if s != sr:
        import cv2  # 用 cv2 做重采样（线性），避免额外依赖
        n = int(len(y) * sr / s)
        y = cv2.resize(y.reshape(1, -1), (n, 1),
                       interpolation=cv2.INTER_LINEAR).ravel()
    return y.astype(np.float32)


def transcribe(audio, language: str = "zh", beam_size: int = 5,
               vad_filter: bool = True, prompt: str = "以下是简体中文口述：",
               hotwords: str | None = None, **kw):
    """返回 [(t0, t1, text), ...]（秒）。audio 可为路径或 ndarray。"""
    m = _model()
    if isinstance(audio, str):
        y = load_audio(audio)
    else:
        y = np.asarray(audio, np.float32)
        if y.ndim == 2:
            y = y.mean(axis=1)
    if hotwords:
        kw["hotwords"] = hotwords
    segs, info = m.transcribe(y, language=language, beam_size=beam_size,
                              vad_filter=vad_filter, initial_prompt=prompt, **kw)
    out = []
    for s in segs:
        t = s.text.strip().replace(" ", "")
        if t:
            out.append((float(s.start), float(s.end), t))
    return out


def transcribe_file(path: str, **kw):
    return transcribe(path, **kw)


if __name__ == "__main__":
    import sys
    import json
    for p in sys.argv[1:]:
        print("==", p)
        for t0, t1, t in transcribe_file(p):
            print(f"  {t0:6.2f} {t1:6.2f}  {t}")
