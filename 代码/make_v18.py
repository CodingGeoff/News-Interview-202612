# -*- coding: utf-8 -*-
"""
make_v18.py —— 第 18 版：一分钟以内的精华版（片尾写清分工）

    基于仓库里最新的成片（`成片/新闻采访-第五组2.mp4`，即第 16 版），
    重新剪一版 **≤ 60 秒**的精华版：

      开场（校园空镜 + 旁白一）→ 三条线索（旁白二）→ 画作 / 采访蒙太奇
      → 老师反应 → 落版 + 三行分工字幕

    画面沿用原片镜头与素材（一帧不改），只在 12 个衔接处加 **0.35s 交叉溶解**，
    片头叠一行标题；音频沿用原片音轨逐段剪接、衔接处 0.25s 交叉淡化，
    片尾用原片落版音乐。输出 1920×1080 / 30fps / CRF 16，**总时长 58.5 秒**。

    原有文件一律不动：01–17 版成片、原始素材、参考资料全部保留。

用法：
    python3 make_v18.py --repo /path/to/News-Interview-202612 \
                        --src  成片/新闻采访-第五组2.mp4 \
                        --out  成片/18_八个人八种想象_精华版_1080p.mp4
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

from audio_tool import ffmpeg_exe
from engine import FPS, W, H, encode_frames, draw_text

# ---------------------------------------------------------------- 结构
# (源 t0, 源 t1, 输出 t0, 输出 t1, 类型)
# 源 = 仓库里最新成片（第 16 版）。每段出入时长一致 → 保持原速，口型对得上。
SEGMENTS = [
    (0.0,    5.0,   0.0,   5.0,  "video"),   # 校园空镜 · 旁白一
    (5.0,   12.5,   5.0,  12.5,  "video"),   # 铅笔在纸上走 · 旁白二（三条线索）
    (13.0,  16.5,  12.5,  16.0,  "card"),    # 白卡「李一杰」· 温文儒雅
    (19.6,  23.1,  16.0,  19.5,  "card"),    # 画作 · 画家 / 眼镜 / 画纸
    (23.6,  27.1,  19.5,  23.0,  "card"),    # 那为什么是五点呢
    (28.8,  32.3,  23.0,  26.5,  "card"),    # 年轻有为的艺术家
    (36.8,  40.3,  26.5,  30.0,  "card"),    # 刻板印象的画法
    (47.0,  50.5,  30.0,  33.5,  "video"),   # 女大学生 · 豆豆眼睛
    (56.5,  60.0,  33.5,  37.0,  "video"),   # 青年女生 · 宠物
    (65.1,  68.1,  37.0,  40.0,  "video"),   # 中年女性 · 凭空想象 / 画不来
    (72.2,  75.2,  40.0,  43.0,  "video"),   # 校园空镜 · 旁白三
    (78.4,  81.4,  43.0,  46.0,  "video"),   # 老师 · 都画得太年轻了
    (120.0, 125.0,  46.0,  51.0,  "video"),   # 老师 · 你不知道自画像吗
]

FADE = 0.35                 # 画面衔接处交叉溶解（秒）
AUDIO_XFADE = 0.25          # 音频衔接处交叉淡化（秒）
CARD_DUR = 7.5              # 片尾落版时长（秒）
CARD_AUDIO_FROM = 125.2     # 片尾音乐取自原片落版起点

TITLE = "八个人，八种想象"
TITLE_IN, TITLE_OUT = 0.5, 4.9      # 旁白一 + 三条线索 期间显示

# 分工字幕（与「新闻采访-第五组.mp4」17 版一致）
GROUP_LINE = "新闻采访 · 第五组"
CREDITS = [
    "采访路人：谷紫贝、陈颖琳、史翔伊",
    "采访老师：翟绮琦、叶秋仪",
    "后期剪辑：陈冠臻",
]

CARD_COLOR = (243, 244, 234)   # 米白 RGB
CARD_LOGO_SIZE = 380


def _ff() -> str:
    return ffmpeg_exe()


def _run(cmd):
    subprocess.run(cmd, check=True)


# ================================================================ 画面
def extract_segments(src: str, tmp: str) -> list:
    """把每一段抽成独立小文件（源片里不相邻的段落在溶解时需要同时取帧）。"""
    paths = []
    for i, (s0, s1, _, _, _) in enumerate(SEGMENTS):
        out = os.path.join(tmp, f"seg{i:02d}.mp4")
        if os.path.exists(out) and os.path.getsize(out) > 0:
            paths.append(out)               # 复用已抽好的段
            continue
        _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
              "-ss", f"{s0:.3f}", "-i", src, "-t", f"{s1 - s0:.3f}",
              "-c:v", "libx264", "-preset", "medium", "-crf", "16",
              "-pix_fmt", "yuv420p", "-an", out])
        paths.append(out)
    return paths


def title_overlay(img, al):
    """标题带：y430–570 的米白半透明横带 + 深色衬线标题字。"""
    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    dr = ImageDraw.Draw(pil, "RGBA")
    band = (243, 244, 234, int(150 * al))
    dr.rectangle([0, 430, W, 570], fill=band)
    img = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    return draw_text(img, TITLE, (W / 2, 502), size=112,
                     color=(48, 46, 40), serif=True, bold=True,
                     outline=(243, 244, 234), outline_width=2, alpha=al)


def blend_video(seg_paths, dst, crf=16, tail_from=None, tail_len=0.0, tail_fade=0.0):
    """把各段按 SEGMENTS 合成；段间 0.35s 交叉溶解。

    **单帧流式**合成：每段只开一个 VideoCapture 顺序读，内存里最多
    同时存在当前段尾帧与下一段首帧（约 5 MB）。绝不缓存整段，
    否则 1080p 帧序列会把 2 GB 的沙箱撑爆（OOM）。
    """
    bounds = [SEGMENTS[i][3] for i in range(len(SEGMENTS) - 1)]
    total = SEGMENTS[-1][3]
    n = int(round(total * FPS))
    L = int(round(FADE * FPS))          # 每个溶解区半宽（帧）

    class Src:
        """一个顺序解码器：只允许向后读，越界返回 None。"""

        def __init__(self, i):
            self.i = i
            self.cap = cv2.VideoCapture(seg_paths[i])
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

    srcs: dict = {}
    prev_tail = None        # (j, frame) 上一段溶解区起点的帧

    def get(i):
        if i not in srcs:
            srcs[i] = Src(i)
        return srcs[i]

    def gen():
        nonlocal prev_tail
        for i in range(len(SEGMENTS)):
            o0, o1 = SEGMENTS[i][2], SEGMENTS[i][3]
            n_i = int(round((o1 - o0) * FPS))
            is_last = (i == len(SEGMENTS) - 1)
            nxt = get(i + 1) if not is_last else None
            start = 0 if i == 0 else L      # 段 i+1 的首 L 帧已在前一溶解里读过
            for j in range(start, n_i):
                t = o0 + j / FPS
                diss = (not is_last) and j >= n_i - L     # 段尾 L 帧参与溶解
                if not diss:
                    fr = get(i).at(j)
                else:
                    # 本段倒数第 L..1 帧 ↔ 下一段第 0..L-1 帧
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
                if TITLE_IN <= t < TITLE_OUT and i == 0:
                    al = float(np.clip(min((t - TITLE_IN) / 0.5,
                                           (TITLE_OUT - t) / 0.5), 0, 1))
                    fr = title_overlay(fr, al)
                yield fr
            get(i).close()
            srcs.pop(i, None)
        for s in srcs.values():
            s.close()
        srcs.clear()
        import gc
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    encode_frames(gen(), dst, fps=FPS, crf=crf, threads=1)
    return dst


# ================================================================ 片尾
def make_card(repo: str, dst: str, dur: float, crf=16, tail_frame=None):
    logo = cv2.imread(os.path.join(repo, "参考资料/标识/广外校徽.png"),
                      cv2.IMREAD_UNCHANGED)
    if logo is None:
        raise SystemExit("找不到 参考资料/标识/广外校徽.png")
    logo = cv2.resize(logo, (CARD_LOGO_SIZE, CARD_LOGO_SIZE),
                      interpolation=cv2.INTER_AREA)
    la = logo[:, :, 3:4].astype(np.float32) / 255.0
    lb = logo[:, :, :3].astype(np.float32)
    base = np.zeros((H, W, 3), np.float32)
    base[:] = np.array(CARD_COLOR, np.float32)[::-1]
    n = int(round(dur * FPS))
    fade_in, fade_out = 0.6, 0.8
    # 版式对齐「新闻采访-第五组.mp4」17 版：校徽中心 y≈540，字幕 822/900/979
    y0, x0 = 540 - CARD_LOGO_SIZE // 2, W // 2 - CARD_LOGO_SIZE // 2

    bg = (np.array(tail_frame, np.float32) if tail_frame is not None
          else base.copy())

    def gen():
        for k in range(n):
            t = k / FPS
            al = float(np.clip(min(t / fade_in, (dur - t) / fade_out), 0, 1))
            fr = base.copy() * al + bg * (1 - al)
            a = al * al
            roi = fr[y0:y0 + CARD_LOGO_SIZE, x0:x0 + CARD_LOGO_SIZE]
            fr[y0:y0 + CARD_LOGO_SIZE, x0:x0 + CARD_LOGO_SIZE] = (
                lb * la * a + roi * (1 - la * a))
            fr = np.clip(fr, 0, 255).astype(np.uint8)
            fr = draw_text(fr, GROUP_LINE, (W / 2, 205), size=42,
                           color=(90, 88, 80), serif=True, alpha=al)
            for j, line in enumerate(CREDITS):
                fr = draw_text(fr, line, (W / 2, 822 + 78 * j), size=48,
                               color=(60, 58, 52), alpha=al)
            yield fr

    encode_frames(gen(), dst, fps=FPS, crf=crf, threads=1)
    return dst


# ================================================================ 音频
def build_audio(src: str, dst: str):
    tmp = tempfile.mkdtemp(prefix="a18_")
    try:
        wav = os.path.join(tmp, "src.wav")
        _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
              "-i", src, "-vn", "-ar", "48000", "-ac", "2", wav])
        y, sr = sf.read(wav, dtype="float32")
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)

        # 视频每处溶解少 L 帧，音频同样每处少 L 帧，保证音画同长
        L = int(FPS * FADE + 0.5)
        h = int(round(L * sr / FPS))          # 交叉淡化 = 视频溶解时长
        segs = []
        for (s0, s1, _, _, _) in SEGMENTS:
            n_i = int(round((s1 - s0) * sr))
            segs.append(y[int(s0 * sr):int(s0 * sr) + n_i])
        n_card = int(round(CARD_DUR * sr))
        body_len = sum(len(s) for s in segs) - (len(segs) - 1) * h
        out = np.zeros((body_len + n_card, 2), np.float32)
        pos = 0
        for i, seg in enumerate(segs):
            if i == 0:
                out[pos:pos + len(seg)] = seg
                pos += len(seg)
            else:
                m = min(h, len(seg))
                r = (0.5 - 0.5 * np.cos(np.pi * np.arange(m) / m))[:, None]
                out[pos:pos + m] = out[pos:pos + m] * (1 - r) + seg[:m] * r
                out[pos + m:pos + len(seg)] = seg[m:]
                pos += len(seg) - m           # 重叠 h 帧，总长短 h

        # 片尾音乐：原片落版音乐，末尾 1.2s 余弦淡出到静音
        need = out.shape[0] - pos
        card = np.zeros((need, 2), np.float32)
        s = y[int(CARD_AUDIO_FROM * sr):]
        m = min(need, len(s))
        card[:m] = s[:m]
        fo = min(int(1.2 * sr), need)
        card[-fo:] *= (0.5 + 0.5 * np.cos(np.pi * np.arange(fo) / fo))[:, None]
        hh = min(h, need)
        r = np.ones((need, 1), np.float32)
        r[:hh] = (0.5 - 0.5 * np.cos(np.pi * np.arange(hh) / hh))[:, None]
        out[pos:] = out[pos:] * (1 - r) + card * r

        # 补齐到视频帧数（ffmpeg 编码后视频流可能多出几帧）
        bp = os.path.join(os.path.dirname(dst), "body.mp4")
        n_vid = SEGMENTS[-1][3] * FPS
        if os.path.exists(bp):
            cap = cv2.VideoCapture(bp)
            n_vid = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
        n_target = int(round((n_vid / FPS + CARD_DUR) * sr))
        if len(out) < n_target:
            out = np.vstack([out, np.zeros((n_target - len(out), 2), np.float32)])
        elif len(out) > n_target:
            out = out[:n_target]
        sf.write(dst, out, sr, subtype="PCM_16")
        return dst
    finally:
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)


# ================================================================ 主流程
def build(src, out, repo, workdir=None, crf=16):
    tmp = workdir or tempfile.mkdtemp(prefix="v18_")
    try:
        seg_paths = extract_segments(src, tmp)
        body = os.path.join(tmp, "body.mp4")
        if not (os.path.exists(body) and os.path.getsize(body) > 0):
            blend_video(seg_paths, body, crf=crf)
        # 片尾前一段的末帧：让落版从这里淡入，避免 51.0s 处的硬切
        cap = cv2.VideoCapture(seg_paths[-1])
        cap.set(cv2.CAP_PROP_POS_FRAMES,
                int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)
        ok, tail = cap.read()
        cap.release()
        card = os.path.join(tmp, "card.mp4")
        if not (os.path.exists(card) and os.path.getsize(card) > 0):
            make_card(repo, card, CARD_DUR, crf=crf,
                      tail_frame=tail if ok else None)
        wav = os.path.join(tmp, "audio.wav")
        if not (os.path.exists(wav) and os.path.getsize(wav) > 0):
            build_audio(src, wav)
        aac = os.path.join(tmp, "audio.m4a")
        # 音轨时长强制对齐视频（AAC 会裁掉尾部静音，用 whole_dur 补足）
        import soundfile as _sf
        _info = _sf.info(wav)
        dur = _info.frames / _info.samplerate
        _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
              "-i", wav, "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
              "-ac", "2", "-af", f"apad=whole_dur={dur}", "-t", f"{dur}",
              aac])

        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w") as f:
            f.write(f"file '{body}'\nfile '{card}'\n")
        vfinal = os.path.join(tmp, "video.mp4")
        _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
              "-f", "concat", "-safe", "0", "-i", lst,
              "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
              "-pix_fmt", "yuv420p", "-an", vfinal])
        _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
              "-i", vfinal, "-i", aac, "-c:v", "copy", "-c:a", "copy",
              "-movflags", "+faststart", out])
    finally:
        if workdir is None:
            shutil.rmtree(tmp, ignore_errors=True)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--crf", type=int, default=16)
    a = ap.parse_args()
    build(a.src, a.out, a.repo, a.workdir, a.crf)


if __name__ == "__main__":
    main()
