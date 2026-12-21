# -*- coding: utf-8 -*-
"""
make_v16.py —— 第 16 版：更顺的画面切换 + 补齐中断的配乐

    基于第 15 版（成片/15_八个人八种想象_校徽落版_1080p.mp4），只做两件事：

    1. **画面切换**：第 15 版在 0–47s 是「白卡（画作/名字）↔ 采访实拍」交替的
       硬切，切点全图跳变 27–134/255，观感突兀。这一版在每个硬切点做
       **交叉溶解（cross-dissolve）**：涉卡的切点 0.50s，纯采访切点 0.30s。
       只混合已有帧，不改变总时长，因此画面/声音/字幕仍然对得上。

    2. **配乐中断**：第 15 版（沿用第 12 版音轨）有两处音乐几乎消失的地方
       —— 12.0–13.4s 和 78.4–79.4s，最低到 −45 dBFS（正常约 −17 dBFS）。
       这两处并非空白，而是**乐音被压到极低**，所以做法是把这两处的电平
       平滑地抬回前后水平（只抬不削，最多 +25 dB，两端 0.2s 渐隐），
       让配乐连续不断。

    其余一律不动：素材、文案、字幕、片尾落版、总时长（2:11.32）全部沿用第 15 版。

用法：
    python3 make_v16.py --repo /path/to/News-Interview-202612 \
                        --src  成片/15_八个人八种想象_校徽落版_1080p.mp4 \
                        --out  成片/16_八个人八种想象_校徽落版_1080p.mp4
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
from engine import FPS, encode_frames

# ---------------------------------------------------------------- 切点
# (成片时间, 类型)  类型 "card" = 涉及白卡，"video" = 采访/空镜之间
# 时间来自对第 15 版逐帧差分（阈值 mean+2σ）测得，误差 < 1 帧。
CUTS = [
    (4.70,  "video"),
    (13.00, "card"),
    (17.60, "card"),
    (19.60, "card"),
    (28.80, "card"),
    (31.03, "card"),
    (37.30, "card"),
    (38.40, "card"),
    (47.00, "card"),
    (53.70, "video"),
    (54.40, "video"),
    (56.70, "video"),
    (60.03, "video"),
    (65.10, "video"),
    (67.53, "video"),
    (72.70, "video"),
    (78.40, "video"),
    (82.10, "video"),
    (86.33, "video"),
    (87.00, "video"),
    (92.40, "video"),
    (94.40, "video"),
    (109.70, "video"),
    (114.53, "video"),
    (125.20, "card"),
]

FADE_CARD = 0.50   # 秒
FADE_VIDEO = 0.30  # 秒

# ---------------------------------------------------------------- 配乐中断
# (起始, 结束) —— 两处音乐跌到近静音的区间（80–800Hz 频段实测）
MUSIC_HOLES = [(11.4, 13.8), (78.0, 79.8)]
MAX_GAIN_DB = 25.0
HOLE_TAPER = 0.20   # 秒，增益在洞口两端渐隐


def _ff() -> str:
    return ffmpeg_exe()


# ================================================================ 画面
def _interp(win: list, r: float) -> np.ndarray:
    """按相对下标 r（可为小数）从窗口取帧，线性插值。win[k] = f[j+k]。"""
    i0 = int(np.floor(r))
    frac = r - i0
    if i0 < 0:
        i0, frac = 0, 0.0
    if i0 >= len(win) - 1:
        return win[-1]
    if frac <= 0.0:
        return win[i0]
    return cv2.addWeighted(win[i0], 1.0 - frac, win[i0 + 1], frac, 0.0)


def blend_video(src: str, dst: str, cuts, fade_card: float, fade_video: float,
                crf: int = 20):
    """逐帧读取 src，在 cuts 处做交叉溶解后编码。

    输出第 j 帧 = (1-w)·f[j] + w·f[j+L]，其中 L 为该切点的半段帧数。
    因为需要未来的 L 帧，内部维护一个长度为 maxL+1 的滑动窗口。
    """
    # 半段帧数（向下取整，至少 1 帧）
    halves = []
    for t, kind in cuts:
        L = max(1, int(round((fade_card if kind == "card" else fade_video)
                             * FPS / 2)))
        halves.append((int(round(t * FPS)), L))
    maxL = max(L for _, L in halves)

    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    if abs(fps - FPS) > 0.01:
        cap.release()
        raise SystemExit(f"源帧率 {fps} 不是 {FPS}")

    def gen():
        # win[0] = f[base]，窗口覆盖 f[j-maxL .. j+maxL]
        win: list = []
        base = 0
        eof = False
        j = 0
        while True:
            hi = j + maxL
            while base + len(win) - 1 < hi and not eof:
                ok, fr = cap.read()
                if not ok:
                    eof = True
                    break
                win.append(fr)
            if base + len(win) - 1 < hi:
                break
            lo = max(0, j - maxL)
            while base < lo:
                win.pop(0)
                base += 1

            def F(rel):
                """取 f[j+rel]（rel 可为小数），线性插值。"""
                return _interp(win, rel + (j - base))

            out = F(0)                       # 无切换时原样输出 f[j]
            for c, half in halves:
                if c - half <= j < c + half:
                    # 重叠渐变：A 取 c-half..c，B 取 c..c+half，
                    # 两边在 2*half 帧内各走一半，线性插值保证连续
                    s = (j - (c - half)) / (2.0 * half)
                    w = 0.5 - 0.5 * np.cos(np.pi * s)
                    a = F((c - half - j) + s * half)
                    b = F((c - j) + s * half)
                    out = cv2.addWeighted(a, 1.0 - w, b, w, 0.0)
                    break
            yield out
            j += 1
        # 结尾不足一个窗口的剩余帧原样输出
        k = j - base
        while k < len(win):
            yield win[k]
            k += 1
        cap.release()

    encode_frames(gen(), dst, fps=FPS, crf=crf)
    return dst


# ================================================================ 声音
def _music_env(y16: np.ndarray) -> np.ndarray:
    """80–800Hz 频段能量包络（dB，10ms 分辨率），0.3s 平滑。"""
    import librosa
    S = np.abs(librosa.stft(y16, n_fft=2048, hop_length=160))
    f = librosa.fft_frequencies(sr=16000, n_fft=2048)
    m = (f >= 80) & (f < 800)
    e = 20 * np.log10(np.sqrt((S[m] ** 2).sum(axis=0)) + 1e-9)
    k = 30
    return np.convolve(e, np.ones(k) / k, mode="same")


def repair_audio(src: str, dst: str, holes, max_gain_db=MAX_GAIN_DB):
    """把 holes 区间里过低的配乐抬回前后水平；只抬不削。"""
    import librosa

    tmp = tempfile.mkdtemp(prefix="a16_")
    try:
        full = os.path.join(tmp, "full.wav")
        subprocess.run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
                        "-i", src, "-vn", "-ar", "48000", "-ac", "2", full],
                       check=True)
        y, sr = sf.read(full, dtype="float32")
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)

        y16 = librosa.resample(y.mean(axis=1), orig_sr=sr, target_sr=16000)
        env = _music_env(y16)                    # 10ms 分辨率
        n = len(env)
        g = np.zeros(n, np.float64)

        for a, b in holes:
            i0, i1 = int(a * 100), int(b * 100)
            i0 = max(0, min(n - 1, i0))
            i1 = max(i0 + 1, min(n, i1))
            pre = float(np.median(env[max(0, i0 - 60):max(1, i0 - 10)]))
            post = float(np.median(env[min(n, i1 + 10):min(n, i1 + 60)]))
            idx = np.arange(i0, i1)
            u = (idx - i0) / float(i1 - i0)
            target = pre + (post - pre) * 0.5 * (1 - np.cos(np.pi * u))
            gg = np.clip(target - env[i0:i1], 0.0, max_gain_db)
            # 两端 0.2s 渐隐，避免洞口出现台阶
            tap = int(HOLE_TAPER * 100)
            if tap > 0 and len(gg) > 2 * tap:
                ramp = np.ones(len(gg))
                r = 0.5 - 0.5 * np.cos(np.pi * np.arange(tap) / tap)
                ramp[:tap] = r
                ramp[-tap:] = r[::-1]
                gg = gg * ramp
            g[i0:i1] = np.maximum(g[i0:i1], gg)

        # 增益整体再平滑一次（0.15s），杜绝咔哒声
        k = 15
        g = np.convolve(g, np.ones(k) / k, mode="same")

        # 线性增益重采样到 48kHz
        t_env = np.arange(n) / 100.0
        t_samp = np.arange(len(y)) / float(sr)
        g_samp = np.interp(t_samp, t_env, g)
        y2 = y * (10.0 ** (g_samp / 20.0))[:, None]
        peak = float(np.abs(y2).max())
        if peak > 0.999:
            y2 *= 0.999 / peak
        sf.write(dst, y2, sr, subtype="PCM_16")
        return dst, float(g.max())
    finally:
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)


# ================================================================ 主流程
def build(src, out, fade_card=FADE_CARD, fade_video=FADE_VIDEO, crf=20):
    tmp = tempfile.mkdtemp(prefix="v16_")
    try:
        # 1) 画面：交叉溶解
        body = os.path.join(tmp, "body.mp4")
        blend_video(src, body, CUTS, fade_card, fade_video, crf=crf)

        # 2) 声音：补齐配乐中断
        wav = os.path.join(tmp, "audio.wav")
        _, gmax = repair_audio(src, wav, MUSIC_HOLES)
        print(f"配乐抬升最大增益 {gmax:.1f} dB")
        aac = os.path.join(tmp, "audio.m4a")
        subprocess.run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
                        "-i", wav, "-c:a", "aac", "-b:a", "192k",
                        "-ar", "48000", "-ac", "2", aac], check=True)

        # 3) 合成
        subprocess.run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
                        "-i", body, "-i", aac,
                        "-c:v", "copy", "-c:a", "copy",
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
    ap.add_argument("--fade-card", type=float, default=FADE_CARD)
    ap.add_argument("--fade-video", type=float, default=FADE_VIDEO)
    ap.add_argument("--crf", type=int, default=20)
    a = ap.parse_args()
    build(a.src, a.out, a.fade_card, a.fade_video, a.crf)


if __name__ == "__main__":
    main()
