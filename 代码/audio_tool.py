# -*- coding: utf-8 -*-
"""
audio_tool.py —— 音频合成 / 处理工具（重建版）

包含：
  * 简易配乐合成（拨弦／电钢琴琶音 + 低音垫 + 可选鼓组），全部程序生成，无版权问题；
  * 音效（pop / whoosh / 和弦收尾）；
  * 人声处理（高通 + 降噪 + 响度归一）；
  * 变速不变调（ffmpeg rubberband）；
  * 多轨混音 + 侧链ducking（说话时配乐自动下压）。
"""

from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np

FPS_AUDIO = 48000


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


# ---------------------------------------------------------------- 合成

def _env(n: int, attack: float, release: float, sr: int = FPS_AUDIO) -> np.ndarray:
    a = max(1, int(attack * sr))
    r = max(1, int(release * sr))
    e = np.ones(n, np.float32)
    a = min(a, n)
    r = min(r, n)
    e[:a] = np.linspace(0, 1, a)
    e[-r:] *= np.linspace(1, 0, r)
    return e


def pluck(freq: float, dur: float, sr: int = FPS_AUDIO,
          gain: float = 0.3) -> np.ndarray:
    """拨弦音色：基频 + 泛音，指数衰减。"""
    n = int(dur * sr)
    t = np.arange(n) / sr
    y = np.zeros(n, np.float32)
    for k, amp in [(1, 1.0), (2, 0.45), (3, 0.2), (4, 0.08)]:
        y += amp * np.sin(2 * np.pi * freq * k * t)
    y *= np.exp(-t * 4.5) * gain
    return y * _env(n, 0.003, 0.05, sr)


def pad(freq: float, dur: float, sr: int = FPS_AUDIO,
        gain: float = 0.12) -> np.ndarray:
    """暖垫音：锯齿经低通近似（用正弦叠加代替）。"""
    n = int(dur * sr)
    t = np.arange(n) / sr
    y = np.zeros(n, np.float32)
    for k, amp in [(1, 1.0), (2, 0.5), (3, 0.25), (5, 0.1)]:
        y += amp * np.sin(2 * np.pi * freq * k * t + 0.3 * k)
    y *= gain
    return y * _env(n, 0.4, 0.8, sr)


def note_freq(midi: int) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def make_music(duration: float, bpm: float = 76.0,
               chords=([60, 64, 67], [53, 57, 60], [53, 57, 60], [55, 59, 62]),
               style: str = "pluck", sr: int = FPS_AUDIO) -> np.ndarray:
    """生成循环和弦配乐。

    style: "pluck"=拨弦+木鱼；"piano"=电钢琴琶音+低音垫；"marimba"=马林巴+暖垫。
    和弦默认 C–F–F–G（与第 6–13 版一致）。
    """
    n = int(duration * sr)
    out = np.zeros(n, np.float32)
    beat = 60.0 / bpm
    bar = beat * 4
    n_bars = int(np.ceil(duration / bar)) + 1
    for b in range(n_bars):
        ch = chords[b % len(chords)]
        t0 = b * bar
        if style in ("pluck", "piano"):
            # 琶音：每拍 4 个音
            for i in range(16):
                f = note_freq(ch[i % len(ch)] + 12)
                s = int((t0 + i * beat / 4) * sr)
                L = int(0.22 * sr)
                if s + L > n:
                    break
                tone = pluck(f, 0.22, sr, gain=0.18 if style == "pluck" else 0.14)
                out[s:s + L] += tone[:L]
            # 低音垫
            s = int(t0 * sr)
            L = int(bar * sr)
            if s < n:
                seg = pad(note_freq(ch[0] - 24), min(bar, max(0, (n - s) / sr)), sr)
                out[s:s + len(seg)] += seg[:n - s] * 0.6
        elif style == "marimba":
            for i, m in enumerate(ch):
                s = int((t0 + i * beat) * sr)
                L = int(0.18 * sr)
                if s + L < n:
                    out[s:s + L] += pluck(note_freq(m), 0.18, sr, gain=0.16)[:L]
            s = int(t0 * sr)
            L = int(bar * sr)
            if s < n:
                seg = pad(note_freq(ch[0] - 12), min(bar, max(0, (n - s) / sr)), sr)
                out[s:s + len(seg)] += seg[:n - s]
    # 轻限幅
    peak = np.abs(out).max() + 1e-9
    out = out / peak * 0.85
    return out.astype(np.float32)


def sfx_pop(dur: float = 0.12, sr: int = FPS_AUDIO, f0: float = 660) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n) / sr
    y = np.sin(2 * np.pi * (f0 + 900 * np.exp(-t * 30)) * t) * np.exp(-t * 22)
    return (y * 0.5).astype(np.float32)


def sfx_whoosh(dur: float = 0.35, sr: int = FPS_AUDIO) -> np.ndarray:
    n = int(dur * sr)
    rng = np.random.default_rng(3)
    y = rng.normal(0, 1, n).astype(np.float32)
    # 简单带通：差分
    y = np.diff(y, prepend=0)
    y *= _env(n, 0.05, 0.15, sr)
    return y / (np.abs(y).max() + 1e-9) * 0.35


def chord_ending(dur: float = 1.4, sr: int = FPS_AUDIO,
                 notes=(60, 64, 67, 72)) -> np.ndarray:
    """四音和弦收尾。"""
    n = int(dur * sr)
    out = np.zeros(n, np.float32)
    for m in notes:
        out += pad(note_freq(m), dur, sr, gain=0.16)
    return out / (np.abs(out).max() + 1e-9) * 0.6


def place(track: np.ndarray, clip: np.ndarray, t: float,
          sr: int = FPS_AUDIO, gain: float = 1.0) -> None:
    s = int(t * sr)
    e = min(len(track), s + len(clip))
    if s < e:
        track[s:e] += clip[:e - s] * gain


# ---------------------------------------------------------------- 处理

def change_speed_preserve_pitch(src: str, dst: str, tempo: float) -> None:
    """用 rubberband 保调变速（1.5 = 加快到 1.5 倍）。"""
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
           "-i", src, "-af", f"rubberband=tempo={tempo}", "-ar", "48000", dst]
    subprocess.run(cmd, check=True)


def normalize_loudness(src: str, dst: str, target: float = -16.0) -> None:
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
           "-i", src, "-af", f"loudnorm=I={target}:TP=-1.5:LRA=11",
           "-ar", "48000", dst]
    subprocess.run(cmd, check=True)


def clean_speech(src: str, dst: str) -> None:
    """高通 + 轻降噪 + 归一（保留现场感）。"""
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
           "-i", src,
           "-af", "highpass=f=90,afftdn=nf=-28,loudnorm=I=-16:TP=-1.5:LRA=11",
           "-ar", "48000", dst]
    subprocess.run(cmd, check=True)


def mix(tracks: list[np.ndarray], sr: int = FPS_AUDIO) -> np.ndarray:
    n = max(len(t) for t in tracks)
    out = np.zeros(n, np.float32)
    for t in tracks:
        out[:len(t)] += t
    peak = np.abs(out).max() + 1e-9
    return out / peak * 0.92


def duck(music: np.ndarray, speech_mask: np.ndarray, threshold: float = -38.0,
         amount: float = 0.32, sr: int = FPS_AUDIO) -> np.ndarray:
    """说话时把配乐下压到 amount。speech_mask 为 dB 能量包络。"""
    hop = 256
    g = np.ones(len(speech_mask), np.float32)
    g[speech_mask > threshold] = amount
    # 平滑增益
    k = int(0.08 * sr / hop)
    g = np.convolve(g, np.ones(k) / k, mode="same")
    gs = np.repeat(g, hop)[:len(music)]
    return music * gs


def write_wav(y: np.ndarray, path: str, sr: int = FPS_AUDIO) -> None:
    """把 float 音轨写成 wav。"""
    y = np.clip(y, -1, 1)
    pcm = (y * 32767).astype(np.int16)
    if pcm.ndim == 1:
        pcm = np.stack([pcm, pcm], axis=1)
    import soundfile as sf
    sf.write(path, pcm, sr, subtype="PCM_16")
