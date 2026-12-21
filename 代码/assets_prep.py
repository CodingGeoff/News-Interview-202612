# -*- coding: utf-8 -*-
"""
assets_prep.py —— 素材预处理（重建版）

把仓库里的原始素材处理成渲染引擎可直接使用的素材：
  * 画作去底／裁切，输出统一的白纸卡片；
  * 校园空镜（1 秒）做运动插帧 + 慢放 + 正反拼接，得到约 7.4 秒循环；
  * 4K 竖屏「绘画视角」HDR → SDR 代理；
  * 采访片段裁剪 + 降噪 + 响一化，输出语音片段。

用法：
    python3 assets_prep.py --repo /path/to/News-Interview-202612 --out work/assets
"""

from __future__ import annotations

import argparse
import os
import subprocess

import cv2
import numpy as np

from audio_tool import ffmpeg_exe, clean_speech, normalize_loudness


def _ff() -> str:
    return ffmpeg_exe()


def _run(cmd):
    subprocess.run(cmd, check=True)


def _has_filter(name: str) -> bool:
    r = subprocess.run([_ff(), "-hide_banner", "-filters"],
                       capture_output=True, text=True)
    return name in r.stdout


def _ink_bbox(img: np.ndarray, thresh: int = 245) -> tuple:
    """按墨迹自动裁切（去掉桌面/边框）。"""
    if img.shape[2] == 4:
        alpha = img[:, :, 3]
        ys, xs = np.where(alpha > 16)
        if len(ys) > 10:
            return xs.min(), ys.min(), xs.max(), ys.max()
    g = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(g < thresh)
    if len(ys) < 10:
        return 0, 0, img.shape[1] - 1, img.shape[0] - 1
    return xs.min(), ys.min(), xs.max(), ys.max()


def prepare_artwork(src: str, dst: str, out_long: int = 1600) -> None:
    """读取 HEIC/JPG/PNG，去底色、按墨迹裁切，输出白纸+黑笔的干净图。"""
    if src.lower().endswith(".heic"):
        # 用 ffmpeg 转 png
        tmp = dst + ".tmp.png"
        _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
              "-i", src, "-update", "1", "-frames:v", "1", tmp])
        img = cv2.imread(tmp, cv2.IMREAD_UNCHANGED)
        os.remove(tmp)
    else:
        img = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"read failed: {src}")
    # 统一成 BGR
    if img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255
        img = (img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    # 轻度去底色：把接近白的像素推到纯白
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = np.clip((g - 180) * (255.0 / 60.0), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = _ink_bbox(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    pad = int(0.04 * max(x1 - x0, y1 - y0))
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(bgr.shape[1] - 1, x1 + pad), min(bgr.shape[0] - 1, y1 + pad)
    crop = bgr[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    scale = out_long / max(h, w)
    crop = cv2.resize(crop, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_AREA)
    cv2.imwrite(dst, crop, [cv2.IMWRITE_JPEG_QUALITY, 92])


def prepare_campus(src: str, dst: str, out_dur: float = 7.4,
                   fps: int = 30) -> None:
    """1 秒空镜 → 插帧 120fps → 4 倍慢放 → 正放+倒放拼接。"""
    tmp = dst + ".slow.mp4"
    _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
          "-i", src,
          "-vf", "minterpolate='mi_mode=mci:fps=120:mc_mode=aobmc:vsbmc=1',"
                 "setpts=4*PTS",
          "-an", "-r", "30", "-c:v", "libx264", "-crf", "18",
          "-pix_fmt", "yuv420p", tmp])
    _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
          "-i", tmp, "-vf", f"trim=0:{out_dur/2},setpts=PTS-STARTPTS",
          "-an", "-r", "30", "-c:v", "libx264", "-crf", "18",
          "-pix_fmt", "yuv420p", dst + ".fwd.mp4"])
    _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
          "-i", tmp, "-vf", f"trim=0:{out_dur/2},setpts=PTS-STARTPTS,reverse",
          "-an", "-r", "30", "-c:v", "libx264", "-crf", "18",
          "-pix_fmt", "yuv420p", dst + ".rev.mp4"])
    with open(dst + ".list.txt", "w") as f:
        f.write(f"file '{dst}.fwd.mp4'\nfile '{dst}.rev.mp4'\n")
    _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
          "-f", "concat", "-safe", "0", "-i", dst + ".list.txt",
          "-c", "copy", dst])
    for suffix in [".slow.mp4", ".fwd.mp4", ".rev.mp4", ".list.txt"]:
        try:
            os.remove(dst + suffix)
        except OSError:
            pass


def prepare_proxy(src: str, dst: str, ss: float, to: float,
                   width: int = 1280) -> None:
    """从素材里切出 [ss,to] 这段，缩放到 width 宽，作为渲染用代理。

    只切需要的几秒，避免解码整段 4K（省内存、省时间）。源是 SDR bt709，
    直接缩放即可；渲染引擎只要画面，所以去掉音轨。
    """
    _run([_ff(), "-hide_banner", "-loglevel", "error", "-y",
          "-ss", f"{ss:.3f}", "-to", f"{to:.3f}", "-i", src,
          "-vf", f"scale={width}:-2", "-an",
          "-c:v", "libx264", "-crf", "23", "-preset", "fast",
          "-pix_fmt", "yuv420p", dst])


def prepare_speech(src: str, dst: str) -> None:
    clean_speech(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default="work/assets")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    repo = args.repo

    arts = {
        "art1": "1女大学生，画作.HEIC",
        "art2": "2青年女生，画作.HEIC",
        "art3": "3中年女性，画作.HEIC",
        "art4": "4男大学生，画作.HEIC",
        # 四位中学生的画（第 6–12 版里反复出现的「画」）
        "art_mid1": "李一杰简笔画1.jpg",
        "art_mid2": "李一杰简笔画2.jpg",
        "art_mid3": "李一杰简笔画3.jpg",
        "art_mid4": "李一杰简笔画4.jpg",
    }
    for k, v in arts.items():
        p = os.path.join(repo, v)
        if os.path.exists(p):
            prepare_artwork(p, os.path.join(args.out, k + ".jpg"))
            print("art:", k)

    camp = os.path.join(repo, "校园背景.mp4")
    if os.path.exists(camp):
        prepare_campus(camp, os.path.join(args.out, "cam8.mp4"))
        print("campus:", "cam8.mp4")

    # 只切第 12 版实际用到的那几段（4K 源整段解码太吃内存）
    # (输出名, 源文件, 源内起点, 源内终点)
    proxies = [
        ("px_girl",    "1女大学生，采访视角.mp4", 159.0, 167.0),
        ("px_man",     "4男大学生，采访视角.mp4", 117.0, 121.0),
        ("px_pet",     "2（2）青年女生，绘画视角.mp4", 0.0, 8.5),
        ("px_aunt1",   "3中年女性，采访视角.mp4", 1.5, 9.0),
        ("px_aunt2",   "3中年女性，采访视角.mp4", 97.0, 100.0),
        # 老师那段是拼剪，逐段切（每段前面多留 0.5 秒）
        ("px_t1", "采访老师视频（和AI逐字稿对应）.mp4", 139.6, 148.6),
        ("px_t2", "采访老师视频（和AI逐字稿对应）.mp4", 249.0, 256.5),
        ("px_t3", "采访老师视频（和AI逐字稿对应）.mp4", 259.7, 270.7),
        ("px_t4", "采访老师视频（和AI逐字稿对应）.mp4", 277.4, 285.4),
        ("px_t5", "采访老师视频（和AI逐字稿对应）.mp4", 379.1, 390.1),
        ("px_t6", "采访老师视频（和AI逐字稿对应）.mp4", 390.6, 397.6),
    ]
    for k, v, ss, to in proxies:
        p = os.path.join(repo, v)
        if os.path.exists(p):
            prepare_proxy(p, os.path.join(args.out, k + ".mp4"), ss, to)
            print("proxy:", k)


if __name__ == "__main__":
    main()
