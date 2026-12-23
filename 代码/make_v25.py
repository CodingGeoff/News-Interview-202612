# -*- coding: utf-8 -*-
"""
make_v25.py —— 第 25 版：悬念 + 快速旁白引导（中规中矩风格，满 1 分钟，音频驱动精确字幕）

    在 v24 基础上，按用户意见改两处：

      1. 旁白台词再改：由「八个人画了八个他，现在看本人怎么画。」改为
         「现在，看看李一杰老师本人是怎么画自己的。」（点明李一杰老师本人
         画自己，edge-tts zh-CN-YunjianNeural +18%，3.984s）。
         旁白素材 代码/assets/narr_v25.wav 仍把 v16 自身连续背景音乐铺在 TTS
         之下，说话时 BGM 不断、与前后连贯。

      2. 全片所有字幕（含片尾分工）统一为简体中文宋体：
           · 正片字幕条 / 角标：默认字体改为宋体 simsun.ttc（_FONT_CANDIDATES 置顶）。
           · 片尾落版：改用 代码/assets/tail_songti.png（校徽原样保留，标题
             「新闻采访 · 第五组」与三行分工全部用宋体重绘，简体中文），
             取代 18 版黑体分工；音频仍取 18 版片尾（连贯 BGM 淡出）。

      3. 其余全部沿用 v24：老师本人出镜拉长到约 54s（无「这就是本尊」横带、无
         突然闪现）、成品自画像充分停留、单次干净「刻板印象的画法」、「（我接触的
         学艺术老师）大多养些狗啊猫的」补主语、删中年女性强迫感段落。全片约 60s。

    约束：中规中矩 = 18 版明亮风格；不含 19 版被否元素；白毛衣长发女生不上镜；
          原有文件一律不动。

用法：
    python3 make_v25.py --repo /path/to/News-Interview-202612 \\
        --src 成片/新闻采访-第五组2.mp4 \\
        --tail 成片/18_八个人八种想象_精华版_1080p.mp4 \\
        --out 成片/25_八个人八种想象_悬念版_1080p.mp4
    （旁白默认取 代码/assets/narr_v25.wav，片尾宋体卡默认取 代码/assets/tail_songti.png）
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

FADE = 0.25            # 段间交叉溶解 / 音频交叉淡化（秒）
CARD_FROM = 47.0       # 片尾落版取自 18 版起点（校徽 + 三行分工）
CARD_DUR = 6.0
W, H, FPS, SR = 1920, 1080, 30, 48000

MID = "采访路人（中学生画李一杰简笔画）"
TEACHER_RAW = "采访老师视频（和AI逐字稿对应）.mp4"

# 每一拍：
#   vfile / vt0 / vt1  视频来源（默认 --src）
#   afile / at0 / at1  音频来源（默认与视频相同；旁白为独立 TTS 文件）
#   sub                简体字幕（与音频严格对应）
#   tag                可选角标
#   reveal             可选揭露横带
BEATS = [
    # —— 设局 ——
    dict(vt0=0.27,  vt1=4.27,  sub="我们找了八个人，请他们画一个从没见过的人。"),
    dict(vt0=4.27,  vt1=11.27, sub="能告诉他们的只有三件事：李一杰、大学老师、学美术的。"),
    # —— 八种想象：全部取自深入 ASR 后「主语完整、句子干净」的原始切片 ——
    dict(vfile=MID + "创作理由简要描述3.mp4", vt0=4.27, vt1=9.27,
         sub="因为我觉得他是个画家，肯定要经常面对这个画纸，所以应该戴个眼镜。"),
    dict(vt0=24.44, vt1=28.40, sub="那为什么是五点呢？我本来想说五点二十。"),
    # 年轻有为 / 清秀（原始完整句，主语清楚）
    dict(vfile=MID + "心路历程或创作理由简要描述4.mp4", vt0=6.93, vt1=10.93,
         sub="所以他应该长得比较年轻、比较清秀。"),
    # 刻板印象的画法：单次干净发音，修掉 v16 连读两遍的「重音」
    dict(vfile=MID + "画画过程3 刻板印象画法.mp4", vt0=5.90, vt1=8.60,
         sub="刻板印象的画法。"),
    dict(vt0=40.20, vt1=46.40, sub="这就是那种很可爱、很会开玩笑的那种教授。"),
    # 补主语括号（青年女生原始完整原声的主语是「我接触的学艺术老师」）
    dict(vt0=62.40, vt1=65.40, sub="（我接触的学艺术老师）大多养些狗啊猫的。"),
    # —— 快速旁白引导：旁白（含连贯 BGM）说话时直接播老师画画的手部特写 ——
    dict(vfile=TEACHER_RAW, vt0=324.00, vt1=327.984,
         afile="NARR", at0=0.0, at1=3.984,
         sub="现在，看看李一杰老师本人是怎么画自己的。"),
    # —— 老师本人画画（自然过渡，不露脸、不点名）——
    dict(vt0=110.46, vt1=114.50, sub="就是画呢，多久都能画，画一分钟也行。",
         tag="1 分钟 · 自画像"),
    # —— 成品自画像充分停留（v16 同一段连续镜头，逐句对应原声字幕）——
    dict(vt0=115.00, vt1=117.90, sub="有时间我画十分钟，画一小时又不一样。"),
    dict(vt0=117.90, vt1=120.34, sub="一分钟就是这样了。"),
    dict(vt0=120.34, vt1=124.60, sub="你画的时候在想什么呀？我没想什么。你不知道自画像吗？"),
    dict(vt0=124.60, vt1=125.10),  # 无字幕静留：成品画本身多喘一口气
    # —— 老师本人出镜拉长（无「这就是本尊」横带、无突然闪现，平铺延续到约 54s）——
    dict(vt0=79.00, vt1=82.00, sub="都画得太年轻了，也不知道什么年纪。"),
    dict(vt0=83.00, vt1=86.00, sub="画一个人肯定不准确，你要给很多信息才行。"),
    # —— 片尾落版：校徽 + 三行分工，约 6 秒 ——
    dict(kind="tail"),
]

# 字幕条：覆盖旧烧录字幕条（含边距，确保完全盖住）
BAR = (180, 950, 1740, 1068)
BAR_RADIUS = 20
SUB_SIZE = 46
SUB_COLOR = (255, 255, 255)
PAPER = (243, 244, 234)
INK = (48, 46, 40)

# v25：全片所有字幕统一简体中文宋体（simsun.ttc 置顶）
_FONT_CANDIDATES = [
    "C:/Windows/Fonts/simsun.ttc",
    "C:/Windows/Fonts/STSONG.TTF",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
]
_SERIF_CANDIDATES = [
    "C:/Windows/Fonts/simsun.ttc",
    "C:/Windows/Fonts/STSONG.TTF",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
]


def _font(size: int, serif: bool = False):
    for p in (_SERIF_CANDIDATES if serif else _FONT_CANDIDATES):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    raise SystemExit("找不到中文字体（微软雅黑 / 宋体 / Noto CJK）")


def _ffmpeg() -> str:
    """优先系统 ffmpeg（imageio 自带 7.1 在 xfade 上会报错）。"""
    return shutil.which("ffmpeg") or ffmpeg_exe()


def _run(cmd):
    subprocess.run(cmd, check=True)


def _pil(img_bgr: np.ndarray):
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")


def _bgr(pil_img) -> np.ndarray:
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- 画面叠加
def _subtitle_bar(img_bgr: np.ndarray, text: str) -> np.ndarray:
    """覆盖旧字幕条并绘制新简体字幕，返回 BGR 图。"""
    pil = _pil(img_bgr)
    dr = ImageDraw.Draw(pil, "RGBA")
    x0, y0, x1, y1 = BAR
    dr.rounded_rectangle([x0, y0, x1, y1], radius=BAR_RADIUS,
                         fill=(18, 18, 18, 245))
    size = SUB_SIZE
    while size > 24:
        f = _font(size)
        box = dr.textbbox((0, 0), text, font=f)
        if box[2] - box[0] <= (x1 - x0) - 120:
            break
        size -= 2
    f = _font(size)
    box = dr.textbbox((0, 0), text, font=f)
    tw, th = box[2] - box[0], box[3] - box[1]
    tx = int((x0 + x1) / 2 - tw / 2 - box[0])
    ty = int((y0 + y1) / 2 - th / 2 - box[1])
    dr.text((tx, ty), text, font=f, fill=SUB_COLOR + (255,))
    return _bgr(pil)


def _corner_tag(img_bgr: np.ndarray, text: str) -> np.ndarray:
    """右上角小角标（如「1 分钟 · 自画像」），不遮身份。"""
    pil = _pil(img_bgr)
    dr = ImageDraw.Draw(pil, "RGBA")
    f = _font(30)
    box = dr.textbbox((0, 0), text, font=f)
    tw, th = box[2] - box[0], box[3] - box[1]
    x1, y0 = W - 70, 62
    x0, y1 = x1 - tw - 44, y0 + th + 28
    dr.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(243, 244, 234, 215))
    dr.text((x0 + 22 - box[0], y0 + 14 - box[1]), text, font=f, fill=INK + (255,))
    return _bgr(pil)


def _reveal_band(img_bgr: np.ndarray, text: str, al: float) -> np.ndarray:
    """揭露本尊的米白横带 + 深色衬线大字（v18 标题风格，非圣诞红章）。"""
    pil = _pil(img_bgr)
    dr = ImageDraw.Draw(pil, "RGBA")
    y0, y1 = 120, 280
    dr.rectangle([0, y0, W, y1], fill=PAPER + (int(210 * al),))
    f = _font(88, serif=True)
    box = dr.textbbox((0, 0), text, font=f)
    tw, th = box[2] - box[0], box[3] - box[1]
    tx = int(W / 2 - tw / 2 - box[0])
    ty = int((y0 + y1) / 2 - th / 2 - box[1])
    dr.text((tx, ty), text, font=f, fill=INK + (int(255 * al),))
    return _bgr(pil)


def _beat_overlays(fr: np.ndarray, beat: dict, local_j: int, beat_len: int) -> np.ndarray:
    """对某一拍的帧施加字幕条 / 角标 / 揭露横带。"""
    if "sub" in beat:
        fr = _subtitle_bar(fr, beat["sub"])
    if beat.get("tag"):
        fr = _corner_tag(fr, beat["tag"])
    if beat.get("reveal"):
        t = local_j / FPS
        fin = min(1.0, t / 0.4)
        fout = min(1.0, max(0.0, (beat_len / FPS - 0.5 - t) / 0.4))
        al = min(fin, fout)
        if al > 0:
            fr = _reveal_band(fr, beat["reveal"], al)
    return fr


# ---------------------------------------------------------------- 分段抽取
def extract_beats(src: str, tail_src: str, narr: str, tail_card: str, root: str, tmp: str) -> tuple[list[str], list[str]]:
    """把每一拍抽成独立视频小文件(-an)与音频小文件(-vn)。"""
    vpaths, apaths = [], []
    ff = _ffmpeg()
    for i, b in enumerate(BEATS):
        vp = os.path.join(tmp, f"v{i:02d}.mp4")
        ap = os.path.join(tmp, f"a{i:02d}.wav")
        if b.get("kind") == "tail":
            # 画面用简体中文宋体落版卡（校徽原样保留），音频仍取 18 版片尾连贯 BGM
            if not (os.path.exists(vp) and os.path.getsize(vp) > 0):
                _run([ff, "-hide_banner", "-loglevel", "error", "-y",
                      "-loop", "1", "-i", tail_card, "-t", f"{CARD_DUR:.3f}",
                      "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                      "-pix_fmt", "yuv420p", "-an", vp])
            if not (os.path.exists(ap) and os.path.getsize(ap) > 0):
                _run([ff, "-hide_banner", "-loglevel", "error", "-y",
                      "-ss", f"{CARD_FROM:.3f}", "-i", tail_src, "-t", f"{CARD_DUR:.3f}",
                      "-vn", "-ar", str(SR), "-ac", "2", ap])
        else:
            vfile = os.path.join(root, b.get("vfile", src))
            vt0, vt1 = b["vt0"], b["vt1"]
            if not (os.path.exists(vp) and os.path.getsize(vp) > 0):
                _run([ff, "-hide_banner", "-loglevel", "error", "-y",
                      "-ss", f"{vt0:.3f}", "-i", vfile, "-t", f"{vt1 - vt0:.3f}",
                      "-vf", "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080",
                      "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                      "-pix_fmt", "yuv420p", "-an", vp])
            if b.get("afile") == "NARR":
                if not (os.path.exists(ap) and os.path.getsize(ap) > 0):
                    _run([ff, "-hide_banner", "-loglevel", "error", "-y",
                          "-ss", f"{b['at0']:.3f}", "-i", narr, "-t", f"{b['at1'] - b['at0']:.3f}",
                          "-vn", "-ar", str(SR), "-ac", "2", ap])
            else:
                afile = os.path.join(root, b.get("afile", b.get("vfile", src)))
                at0 = b.get("at0", vt0)
                at1 = b.get("at1", vt1)
                if not (os.path.exists(ap) and os.path.getsize(ap) > 0):
                    _run([ff, "-hide_banner", "-loglevel", "error", "-y",
                          "-ss", f"{at0:.3f}", "-i", afile, "-t", f"{at1 - at0:.3f}",
                          "-vn", "-ar", str(SR), "-ac", "2", ap])
        vpaths.append(vp)
        apaths.append(ap)
    return vpaths, apaths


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


# ---------------------------------------------------------------- 画面合成（流式）
def blend_video(vpaths: list[str], dst: str, crf=16):
    L = int(round(FADE * FPS))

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

    nf = []
    for p in vpaths:
        cap = cv2.VideoCapture(p)
        nf.append(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()

    srcs = {}

    def get(i):
        if i not in srcs:
            srcs[i] = Src(vpaths[i])
        return srcs[i]

    def gen():
        for i in range(len(vpaths)):
            n_i = nf[i]
            is_last = (i == len(vpaths) - 1)
            nxt = get(i + 1) if not is_last else None
            start = 0 if i == 0 else L
            beat = BEATS[i]
            for j in range(start, n_i):
                diss = (not is_last) and j >= n_i - L
                if not diss:
                    fr = get(i).at(j)
                    fr = _beat_overlays(fr, beat, j, n_i) if fr is not None else fr
                else:
                    jj = j - (n_i - L)
                    fa = get(i).at(j)
                    fb = nxt.at(jj) if nxt is not None else None
                    w = 0.5 - 0.5 * np.cos(np.pi * jj / L)
                    if fa is None:
                        fr = fb
                    elif fb is None:
                        fr = fa
                    else:
                        fr = cv2.addWeighted(fa, 1.0 - w, fb, w, 0.0)
                    if fr is not None:
                        if w < 0.5:
                            fr = _beat_overlays(fr, beat, j, n_i)
                        else:
                            fr = _beat_overlays(fr, BEATS[i + 1], jj, nf[i + 1])
                if fr is None:
                    fr = np.zeros((H, W, 3), np.uint8)
                yield fr
            get(i).close()
            srcs.pop(i, None)
        import gc
        gc.collect()

    encode_frames_stream(gen(), dst, fps=FPS, crf=crf)
    return dst


# ---------------------------------------------------------------- 音频合成
def build_audio(apaths: list[str], dst: str):
    segs = []
    for p in apaths:
        y, s = sf.read(p, dtype="float32")
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)
        segs.append(y)
    h = int(round(FADE * SR))
    out = segs[0].copy()
    for seg in segs[1:]:
        m = min(h, len(out), len(seg))
        r = (0.5 - 0.5 * np.cos(np.pi * np.arange(m) / m))[:, None]
        out[-m:] = out[-m:] * (1 - r) + seg[:m] * r
        out = np.vstack([out, seg[m:]])
    fo = min(int(0.8 * SR), len(out))
    out[-fo:] *= np.linspace(1, 0, fo)[:, None]
    sf.write(dst, out, SR, subtype="PCM_16")
    return dst


# ---------------------------------------------------------------- 主流程
def build(src, tail_src, narr, tail_card, out, repo, workdir=None, crf=16):
    tmp = workdir or tempfile.mkdtemp(prefix="v25_")
    os.makedirs(tmp, exist_ok=True)
    try:
        vpaths, apaths = extract_beats(src, tail_src, narr, tail_card, repo, tmp)
        body = os.path.join(tmp, "body.mp4")
        blend_video(vpaths, body, crf=crf)

        wav = os.path.join(tmp, "audio.wav")
        build_audio(apaths, wav)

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
    ap.add_argument("--narr", default=None)
    ap.add_argument("--tail-card", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--crf", type=int, default=16)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    narr = a.narr or os.path.join(here, "assets", "narr_v25.wav")
    tail_card = a.tail_card or os.path.join(here, "assets", "tail_songti.png")
    build(a.src, a.tail, narr, tail_card, a.out, a.repo, a.workdir, a.crf)


if __name__ == "__main__":
    main()
