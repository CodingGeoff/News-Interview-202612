# -*- coding: utf-8 -*-
"""
make_v20.py —— 第 20 版：18 版精华（中规中矩风格）的精简版

    用户反馈：
      * 只认可 18 版的中规中矩风格（明亮、原声、简体烧录字幕、片尾校徽+分工）；
        19 版的圣诞 BGM、暗化遮罩、「嫌疑人①②③④⑤⑥78」、首页「寻找李一杰 /
        八个人八张画」、Merry Christmas / 抓小三送祝福 / 原来这就是李一杰 全部不要。
      * 18 版偏长，20 版控制在 1 分钟内、更紧凑。
      * 一位受访女生（白色毛衣长发，18 版 28.0–35.2s 的桌前双人 / 长椅双人镜头）
        曾表示不想露脸 → 尽量不上镜：直接删掉含她的整段采访，不用遮挡特效。

    做法：以 18 版成片为源，删掉 27.5–35.5s（含该女生的全部双人镜头），
    前后两段用 0.35s 交叉溶解 + 音频交叉淡化无缝拼接。其余画面、烧录字幕、音轨、
    片尾校徽+三行分工全部原样保留（一帧不改），输出 1920×1080 / 30fps，
    总时长约 46 秒（< 60 秒）。

    原有文件一律不动：01–19 版成片、原始素材、参考资料全部保留。

用法：
    python3 make_v20.py --repo /path/to/News-Interview-202612 \
        --src 成片/18_八个人八种想象_精华版_1080p.mp4 \
        --out 成片/20_八个人八种想象_精华精简版_1080p.mp4
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess

from audio_tool import ffmpeg_exe


def _ffmpeg():
    """优先用系统 ffmpeg（imageio 自带的 7.1 在 xfade 上会报错）。"""
    sys_ff = shutil.which("ffmpeg")
    return sys_ff or ffmpeg_exe()

# 删掉 27.5–35.5s：含「白毛衣长发女生」的桌前双人（目标图）与长椅双人镜头
CUT_START = 27.5
CUT_END = 35.5
XFADE = 0.35           # 衔接处交叉溶解 / 音频交叉淡化（秒）


def _run(cmd):
    subprocess.run(cmd, check=True)


def build(src: str, out: str, cut_start=CUT_START, cut_end=CUT_END, xfade=XFADE):
    ff = _ffmpeg()
    # 段 A = [0, cut_start)，段 B = [cut_end, EOF)
    # xfade 的 offset = 段 A 时长 - xfade 时长
    fc = (
        f"[0:v]trim=start=0:end={cut_start:.3f},setpts=PTS-STARTPTS[v0];"
        f"[0:a]atrim=start=0:end={cut_start:.3f},asetpts=PTS-STARTPTS[a0];"
        f"[0:v]trim=start={cut_end:.3f},setpts=PTS-STARTPTS[v1];"
        f"[0:a]atrim=start={cut_end:.3f},asetpts=PTS-STARTPTS[a1];"
        f"[v0][v1]xfade=transition=fade:duration={xfade:.3f}:"
        f"offset={cut_start - xfade:.3f}[v];"
        f"[a0][a1]acrossfade=d={xfade:.3f}:c1=tri:c2=tri[a]"
    )
    _run([ff, "-hide_banner", "-loglevel", "error", "-y",
          "-i", src, "-filter_complex", fc,
          "-map", "[v]", "-map", "[a]",
          "-c:v", "libx264", "-preset", "medium", "-crf", "16",
          "-pix_fmt", "yuv420p", "-r", "30",
          "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
          "-movflags", "+faststart", out])
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cut-start", type=float, default=CUT_START)
    ap.add_argument("--cut-end", type=float, default=CUT_END)
    ap.add_argument("--xfade", type=float, default=XFADE)
    a = ap.parse_args()
    build(a.src, a.out, a.cut_start, a.cut_end, a.xfade)


if __name__ == "__main__":
    main()
