# -*- coding: utf-8 -*-
"""
make_v21.py —— 第 21 版：音频驱动的精确字幕版（中规中矩风格，<60 秒）

    解决第 18 版的核心问题：18 版直接沿用 v16 画面里的「烧录旧字幕」，
    而那些旧字幕是在多次变速 / 重剪里留下的，和本版实际播放的音频对不上
    （音频里压根没这句话，或只说了半句）。

    方法（音频驱动 + ASR 校正 + 覆盖重烧，三层架构）：
      1. 用 faster-whisper(small, CTranslate2) 对 v16 全片真实音频批量转写，
         得到每一句话的精确时间戳（见 asr_v16.json / 本文件 SCRIPT 的来源）。
      2. SCRIPT 是「(v16_t0, v16_t1, 简体字幕)」表：时间严格取自 ASR 真实
         语音边界，字幕按 ASR 结果 + 剪辑说明逐句台词基准人工校正（修错字、
         繁转简、补全被 vad 截断的语义），绝不含音频里没有的话。
      3. 每段画面取 v16 同一时段，用黑色圆角条覆盖旧烧录字幕条
         (y≈955–1065)，再按 SCRIPT 烧上该段真实对应的简体字幕；
         音频取 v16 同一时段，段间交叉淡化。片尾取 18 版的校徽 + 三行分工。

    约束（用户要求）：
      * 中规中矩风格 = 18 版（明亮、原镜头、原声、简体字幕、片尾校徽+分工），
        不要 19 版的圣诞 BGM / 暗化遮罩 / 嫌疑人编号 / 首页「寻找李一杰」/
        Merry Christmas / 抓小三送祝福 / 原来这就是李一杰。
      * 时长 < 60 秒；受访女生（白毛衣长发，v16 46.68–56.06s）不上镜。
      * 字幕全简体、逐句与音频严格对应。

    原有文件一律不动：01–20 版成片、原始素材、参考资料全部保留。

用法：
    python3 make_v21.py --repo /path/to/News-Interview-202612 \\
        --src 成片/新闻采访-第五组2.mp4 \\
        --tail 成片/18_八个人八种想象_精华版_1080p.mp4 \\
        --out 成片/21_八个人八种想象_精准字幕版_1080p.mp4
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from audio_tool import ffmpeg_exe

# ---------------------------------------------------------------- 剧本
# (v16 起点, v16 终点, 校正后简体字幕)
# 时间来自 faster-whisper small 对 v16 真实音频的转写；字幕按台词基准校正。
# 已避开白毛衣长发女生段 (46.68–56.06s)。
SCRIPT = [
    (0.27,   4.27,  "我们找了八个人，请他们画一个从没见过的人。"),
    (4.27,  11.27,  "能告诉他们的只有三件事：李一杰、大学老师、学美术的。"),
    (18.28, 23.28,  "因为我觉得他是个画家，肯定要经常面对这个画纸，所以应该戴个眼镜。"),
    (24.28, 29.28,  "那为什么是五点呢？我本来想说五点二十。"),
    (29.28, 36.68,  "他应该是一个年轻有为的艺术家，应该长得比较年轻、比较清秀。"),
    (37.68, 40.28,  "这就是刻板印象的画法。"),
    (64.86, 68.86,  "没事，就是凭空想象，也画不来呀。"),
    (69.46, 75.68,  "现在，我们把画拿给他本人看看。"),
    (75.68, 81.62,  "都画得太年轻了，也不知道什么年纪。"),
    (110.46, 113.86, "就是画呢，多久都能画，画一分钟也行。"),
    (119.46, 123.46, "你画的时候在想什么呀？我没想什么。——你不知道自画像吗？"),
]

FADE = 0.25            # 段间交叉溶解 / 音频交叉淡化（秒）
CARD_FROM = 47.0       # 片尾落版取自 18 版的起点（校徽 + 三行分工）
CARD_DUR = 6.5         # 片尾落版时长

W, H, FPS, SR = 1920, 1080, 30, 48000

# 字幕条：覆盖旧字幕的黑底圆角矩形范围（含边距确保完全盖住旧条）
BAR = (180, 950, 1740, 1068)   # x0,y0,x1,y1
BAR_RADIUS = 20
SUB_SIZE = 46
SUB_COLOR = (255, 255, 255)    # RGB 白字

# Windows 中文字体优先，退化到 Linux noto
_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def _font(size: int):
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    raise SystemExit("找不到中文字体（微软雅黑 / Noto CJK）")


def _ffmpeg() -> str:
    """优先系统 ffmpeg（imageio 自带 7.1 在 xfade 上会报错）。"""
    return shutil.which("ffmpeg") or ffmpeg_exe()


def _run(cmd):
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------- 字幕覆盖 + 重烧
def _subtitle_bar(img_bgr: np.ndarray, text: str, font) -> np.ndarray:
    """覆盖旧字幕条并绘制新简体字幕，返回 BGR 图。"""
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    dr = ImageDraw.Draw(pil, "RGBA")
    x0, y0, x1, y1 = BAR
    dr.rounded_rectangle([x0, y0, x1, y1], radius=BAR_RADIUS,
                         fill=(18, 18, 18, 245))
    # 自动缩字号以适配条宽（留 60px 左右内边距）
    size = SUB_SIZE
    while size > 24:
        f = font(size) if callable(font) else font
        box = dr.textbbox((0, 0), text, font=f)
        if box[2] - box[0] <= (x1 - x0) - 120:
            break
        size -= 2
    f = font(size) if callable(font) else font
    box = dr.textbbox((0, 0), text, font=f)
    tw, th = box[2] - box[0], box[3] - box[1]
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    tx = int(cx - tw / 2 - box[0])
    ty = int(cy - th / 2 - box[1])
    dr.text((tx, ty), text, font=f, fill=SUB_COLOR + (255,))
    return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- 分段抽取
def extract_segments(src: str, tmp: str) -> tuple[list[str], list[str]]:
    """把 SCRIPT 每段的视频(-an)与音频(-vn)抽成独立小文件。"""
    vpaths, apaths = [], []
    ff = _ffmpeg()
    for i, (t0, t1, _) in enumerate(SCRIPT):
        vp = os.path.join(tmp, f"v{i:02d}.mp4")
        ap = os.path.join(tmp, f"a{i:02d}.wav")
        if not (os.path.exists(vp) and os.path.getsize(vp) > 0):
            _run([ff, "-hide_banner", "-loglevel", "error", "-y",
                  "-ss", f"{t0:.3f}", "-i", src, "-t", f"{t1 - t0:.3f}",
                  "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                  "-pix_fmt", "yuv420p", "-an", vp])
        if not (os.path.exists(ap) and os.path.getsize(ap) > 0):
            _run([ff, "-hide_banner", "-loglevel", "error", "-y",
                  "-ss", f"{t0:.3f}", "-i", src, "-t", f"{t1 - t0:.3f}",
                  "-vn", "-ar", str(SR), "-ac", "2", ap])
        vpaths.append(vp)
        apaths.append(ap)
    return vpaths, apaths


def extract_tail(tail_src: str, tmp: str) -> str:
    """从 18 版取片尾校徽 + 分工落版。"""
    p = os.path.join(tmp, "card.mp4")
    if not (os.path.exists(p) and os.path.getsize(p) > 0):
        _run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
              "-ss", f"{CARD_FROM:.3f}", "-i", tail_src, "-t", f"{CARD_DUR:.3f}",
              "-c:v", "libx264", "-preset", "medium", "-crf", "16",
              "-pix_fmt", "yuv420p", "-an", p])
    return p


# ---------------------------------------------------------------- 画面合成（流式）
def blend_video(vpaths: list[str], card_path: str, dst: str, crf=16):
    """逐段流式读帧、覆盖重烧字幕、段间交叉溶解，末尾接片尾落版。"""
    L = int(round(FADE * FPS))
    font = _font(SUB_SIZE)

    class Src:
        def __init__(self, path):
            self.cap = cv2.VideoCapture(path)
            self.j = -1
            self.buf = None

        def at(self, j):
            if j == self.j:
                return self.buf
            if j < self.j:
                raise RuntimeError("Src 只能顺序读取")
            while self.j < j:
                ok, fr = self.cap.read()
                if not ok:
                    self.buf = None
                    self.j = j
                    return None
                self.buf = fr
                self.j += 1
            return self.buf

        def close(self):
            self.cap.release()

    # 预计算每段帧数（从文件读，准确）
    nf = []
    for p in vpaths:
        cap = cv2.VideoCapture(p)
        nf.append(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()
    cap = cv2.VideoCapture(card_path)
    n_card = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    srcs = {}

    def get(i):
        if i not in srcs:
            srcs[i] = Src(vpaths[i])
        return srcs[i]

    def gen():
        # 正文各段
        for i in range(len(vpaths)):
            n_i = nf[i]
            is_last = (i == len(vpaths) - 1)
            nxt = get(i + 1) if not is_last else None
            start = 0 if i == 0 else L
            text = SCRIPT[i][2]
            for j in range(start, n_i):
                diss = (not is_last) and j >= n_i - L
                if not diss:
                    fr = get(i).at(j)
                else:
                    jj = j - (n_i - L)
                    fa = get(i).at(j)
                    fb = nxt.at(jj) if nxt is not None else None
                    if fa is None:
                        fr = fb
                    elif fb is None:
                        fr = fa
                    else:
                        w = 0.5 - 0.5 * np.cos(np.pi * jj / L)
                        fr = cv2.addWeighted(fa, 1.0 - w, fb, w, 0.0)
                if fr is None:
                    fr = np.zeros((H, W, 3), np.uint8)
                # 溶解区在两段字幕之间淡出字幕条，避免叠字
                if diss:
                    w = 0.5 - 0.5 * np.cos(np.pi * (j - (n_i - L)) / L)
                    if w < 0.5:
                        fr = _subtitle_bar(fr, text, font)
                    else:
                        fr = _subtitle_bar(fr, SCRIPT[i + 1][2], font)
                else:
                    fr = _subtitle_bar(fr, text, font)
                yield fr
            get(i).close()
            srcs.pop(i, None)

        # 片尾落版（无字幕条，18 版自身带淡入；音频端已做交叉淡化）
        card = Src(card_path)
        for j in range(n_card):
            fr = card.at(j)
            if fr is None:
                fr = np.zeros((H, W, 3), np.uint8)
            yield fr
        card.close()
        import gc
        gc.collect()

    encode_frames_stream(gen(), dst, fps=FPS, crf=crf)
    return dst


def encode_frames_stream(frames, out_path, fps=FPS, crf=16, threads=2):
    ff = _ffmpeg()
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-threads", str(threads), out_path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fr in frames:
            p.stdin.write(fr.tobytes())
    finally:
        p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("视频编码失败")


# ---------------------------------------------------------------- 音频合成
def build_audio(apaths: list[str], tail_src: str, dst: str):
    ff = _ffmpeg()
    segs = []
    for p in apaths:
        y, s = sf.read(p, dtype="float32")
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)
        segs.append(y)
    # 片尾音频取自 18 版 aac
    wav = os.path.join(os.path.dirname(dst), "_tail.wav")
    _run([ff, "-hide_banner", "-loglevel", "error", "-y",
          "-ss", f"{CARD_FROM:.3f}", "-i", tail_src, "-t", f"{CARD_DUR:.3f}",
          "-vn", "-ar", str(SR), "-ac", "2", wav])
    cy, s = sf.read(wav, dtype="float32")
    if cy.ndim == 1:
        cy = np.stack([cy, cy], axis=1)
    os.remove(wav)
    segs.append(cy)

    h = int(round(FADE * SR))
    out = segs[0].copy()
    for seg in segs[1:]:
        m = min(h, len(out), len(seg))
        r = (0.5 - 0.5 * np.cos(np.pi * np.arange(m) / m))[:, None]
        out[-m:] = out[-m:] * (1 - r) + seg[:m] * r
        out = np.vstack([out, seg[m:]])
    # 末尾淡出
    fo = min(int(0.8 * SR), len(out))
    out[-fo:] *= np.linspace(1, 0, fo)[:, None]
    sf.write(dst, out, SR, subtype="PCM_16")
    return dst


# ---------------------------------------------------------------- 主流程
def build(src, tail_src, out, repo, workdir=None, crf=16):
    tmp = workdir or tempfile.mkdtemp(prefix="v21_")
    try:
        vpaths, apaths = extract_segments(src, tmp)
        card = extract_tail(tail_src, tmp)
        body = os.path.join(tmp, "body.mp4")
        blend_video(vpaths, card, body, crf=crf)

        wav = os.path.join(tmp, "audio.wav")
        build_audio(apaths, tail_src, wav)

        aac = os.path.join(tmp, "audio.m4a")
        dur = sf.info(wav).frames / sf.info(wav).samplerate
        _run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
              "-i", wav, "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
              "-ac", "2", "-af", f"apad=whole_dur={dur}", "-t", f"{dur}", aac])

        cap = cv2.VideoCapture(body)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        dur_v = n / FPS
        _run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
              "-i", body, "-i", aac, "-c:v", "copy", "-c:a", "copy",
              "-t", f"{dur_v}", "-movflags", "+faststart", out])
    finally:
        if workdir is None:
            shutil.rmtree(tmp, ignore_errors=True)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--tail", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--crf", type=int, default=16)
    a = ap.parse_args()
    build(a.src, a.tail, a.out, a.repo, a.workdir, a.crf)


if __name__ == "__main__":
    main()
