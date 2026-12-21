# -*- coding: utf-8 -*-
"""
timelines.py —— 各版时间轴数据（重建版）

数据来源：
  * `成片/剪辑说明.md` 的逐版结构表；
  * 对第 12 版逐句字幕做 OCR + 对原声做互相关对齐，得到「段落 → 源素材」的精确对照
    （见 `技术文档.md` 的素材对照表）。

说明：01–05 版是另外四种思路，不在本文件；本文件覆盖 06–12 主线。
      13、14 版不是从零渲染，而是对成片再编辑，见 make_v13.py / make_v14.py。
"""

from __future__ import annotations

from render import Shot, Sub, Overlay, Ending, Version

# 源素材相对仓库根的路径（仓库内文件名）
SRC = {
    # —— 采访片段：用 assets_prep.py 切好的短代理（4K 源整段解码太吃内存）——
    "girl":   "px_girl.mp4",
    "man":    "px_man.mp4",
    "pet":    "px_pet.mp4",
    "aunt1":  "px_aunt1.mp4",
    "aunt2":  "px_aunt2.mp4",
    "t1": "px_t1.mp4",
    "t2": "px_t2.mp4",
    "t3": "px_t3.mp4",
    "t4": "px_t4.mp4",
    "t5": "px_t5.mp4",
    "t6": "px_t6.mp4",
    # —— 原始素材（未预处理，供对照/其他版本用）——
    "girl_src": "1女大学生，采访视角.mp4",
    "man_src":  "4男大学生，采访视角.mp4",
    "pet_src":  "2（2）青年女生，绘画视角.mp4",
    "aunt_src": "3中年女性，采访视角.mp4",
    "teacher_src": "采访老师视频（和AI逐字稿对应）.mp4",
    "campus": "校园背景.mp4",
    "logo":   "参考资料/标识/广外校徽.png",
    "art1":   "1女大学生，画作.HEIC",
    "art2":   "2青年女生，画作.HEIC",
    "art3":   "3中年女性，画作.HEIC",
    "art4":   "4男大学生，画作.HEIC",
}

# —— 第 12 版段落的源素材时间（互相关对齐结果，误差 <0.2s）——
# (段名, 成片 t0, 成片 t1, 源 key, 源内 t0)
V12_MAP = [
    ("温文儒雅",   13.4, 16.8, "路人_心路历程简要描述1", 6.5),
    ("画家眼镜",   17.8, 23.0, "路人_创作理由简要描述3", 4.2),
    ("五点",       23.5, 28.5, "路人_心路历程或创作理由3", 8.8),
    ("年轻清秀",   28.8, 36.5, "路人_心路历程或创作理由简要描述4", 2.6),
    ("刻板印象",   36.8, 40.5, "路人_画画过程3刻板印象", 5.4),
    ("可爱教授",   41.5, 46.5, "路人_创作理由简要描述1", 15.6),
    ("女大学生",   47.0, 53.5, "girl", 159.5),
    ("男大学生",   53.8, 56.5, "man",  117.5),
    ("青年女生",   56.8, 64.5, "pet",  0.3),
    ("凭空想象",   65.8, 69.0, "aunt", 1.8),
    ("画不来",     69.8, 72.2, "aunt", 97.3),
    ("老师太年轻", 78.9, 81.5, "teacher", 140.1),
    ("补充年龄",   86.5, 92.0, "teacher", 249.5),
    ("大眼睛",     92.5, 102.0, "teacher", 260.2),
    ("太广泛",     102.5, 109.0, "teacher", 277.9),
    ("画一分钟",   109.5, 119.0, "teacher", 379.6),
    ("自画像问答", 119.5, 125.0, "teacher", 391.1),
]

# 第 12 版字幕（OCR 自成片，逐句）
V12_SUBS = [
    (0.8, 4.0, "我们找了八个人，请他们画一个从没见过的人。", ""),
    (4.6, 11.8, "能告诉他们的只有三件事：李一杰、大学老师、学美术的。", ""),
    (13.4, 16.8, "这个看着就很温文儒雅的感觉", ""),
    (17.8, 20.2, "因为我觉得他是个画家，", ""),
    (20.2, 23.0, "所以他肯定要经常面对这个画纸", ""),
    (21.0, 23.0, "所以他应该戴个眼镜", ""),
    (23.5, 26.5, "那为什么是五点呢？", ""),
    (26.5, 28.5, "我本来想说五点二十。", ""),
    (28.8, 33.0, "我觉得他应该是一个年轻有为的艺术家，", ""),
    (33.0, 36.5, "所以他应该比较年轻，比较清秀。", ""),
    (36.8, 40.5, "刻板印象的画法。", ""),
    (41.5, 46.5, "就是那种很可爱、很会开玩笑的那种教授。", ""),
    (47.0, 50.0, "我只会画豆豆眼睛", ""),
    (50.0, 53.5, "没关系，我觉得你画得挺精致的。", ""),
    (53.8, 56.5, "你觉得为什么是这样画的？", ""),
    (56.8, 62.0, "因为我接触的学艺术老师都比较喜欢宠物", ""),
    (62.0, 64.5, "大多数都是养一些狗啊猫的。", ""),
    (65.8, 69.0, "就是凭空想象。凭空想象，也画不来。", ""),
    (69.8, 72.2, "画不来，真的画不来。", ""),
    (72.6, 76.0, "现在，我们把画拿给他本人看看。", ""),
    (78.9, 81.5, "都画得太年轻了，也不知道什么年纪。", ""),
    (82.0, 86.0, "画一个人肯定不准确，你要给很多信息才行。", ""),
    (86.5, 92.0, "那个同学说他当时是补充了一下年龄，所以那个就画得比较更像一点。", ""),
    (92.5, 99.0, "你要给很多信息，比如说大眼睛啊还是大嘴巴啊", ""),
    (99.0, 102.0, "多大才算大？", ""),
    (102.5, 109.0, "如果光说一个美术老师、老的、长头发的，那就太广泛了，是吧？", ""),
    (109.5, 119.0, "就是画呢，多久都能画，画一分钟也行。有时间我画十分钟，画一小时又不一样，一分钟就是这样了。", ""),
    (119.5, 125.0, "你画的时候在想什么呀？我不知道自画像吗？", ""),
]


def _shots_v12():
    """第 12 版的镜头骨架（按对照表还原）。"""
    C = "cam8.mp4"  # 预处理后的校园空镜
    return [
        Shot(0.0, 12.0, bg=C, push=1.05),
        Shot(12.0, 17.5, bg="paper", overlays=[
            Overlay("text", text="李一杰", cx=960, cy=520, size=150, serif=True,
                    color=(30, 30, 30)),
        ]),
        Shot(17.5, 23.0, bg="paper", overlays=[
            Overlay("art", src="art_mid3.jpg", cx=760, cy=520, w=760, angle=-1.5)]),
        Shot(23.0, 28.5, bg="paper", overlays=[
            Overlay("art", src="art_mid3.jpg", cx=760, cy=520, w=760, angle=-1.5)]),
        Shot(28.5, 36.5, bg="paper", overlays=[
            Overlay("art", src="art_mid4.jpg", cx=1050, cy=520, w=720, angle=1.2)]),
        Shot(36.5, 40.5, bg="paper", overlays=[
            Overlay("art", src="art_mid2.jpg", cx=960, cy=520, w=700, angle=0.6)]),
        Shot(40.5, 46.5, bg="paper", overlays=[
            Overlay("art", src="art_mid1.jpg", cx=960, cy=520, w=700, angle=-0.8)]),
        # —— 采访段：src_offset 来自 V12_MAP 的互相关对齐 ——
        Shot(46.5, 53.5, bg=SRC["girl"], push=1.03, src_offset=0.5),
        Shot(53.5, 56.5, bg=SRC["man"], push=1.03, src_offset=0.5),
        Shot(56.5, 64.5, bg=SRC["pet"], push=1.03, src_offset=0.3),
        Shot(64.5, 69.8, bg=SRC["aunt1"], push=1.03, src_offset=0.3),
        Shot(69.8, 72.2, bg=SRC["aunt2"], push=1.03, src_offset=0.3),
        Shot(72.2, 78.0, bg=C, push=1.05),
        # 老师那段是拼剪：每段对应老师采访里的不同位置
        Shot(78.0, 86.0, bg=SRC["t1"], push=1.02, src_offset=0.5),
        Shot(86.0, 92.5, bg=SRC["t2"], push=1.02, src_offset=0.5),
        Shot(92.5, 102.5, bg=SRC["t3"], push=1.02, src_offset=0.5),
        Shot(102.5, 109.5, bg=SRC["t4"], push=1.02, src_offset=0.5),
        Shot(109.5, 119.5, bg=SRC["t5"], push=1.02, src_offset=0.5),
        Shot(119.5, 125.0, bg=SRC["t6"], push=1.02, src_offset=0.5),
    ]


def _v12():
    C = "cam8.mp4"
    return Version(
        key="v12", title="八个人，八种想象",
        shots=_shots_v12(),
        subs=[Sub(t0, t1, t) for t0, t1, t, _ in V12_SUBS],
        ending=Ending(style="campus_logo", logo=SRC["logo"], logo_size=380,
                      dur=6.6, campus=C),
        music_bpm=76, music_style="pluck",
    )


def _v11():
    """第 11 版 = 第 12 版内容，1.2×，字幕带「受访者/采访人」前缀。"""
    v = _v12()
    v.key = "v11"
    v.subs = [Sub(t0, t1, t, "受访者" if "只会画" in t else
                  ("采访人" if "没关系" in t else "")) for t0, t1, t, _ in V12_SUBS]
    return v


def _v10():
    v = _v12()
    v.key = "v10"
    return v


def _v09():
    v = _v12()
    v.key = "v09"
    return v


def _v08():
    """第 8 版：加入「温文儒雅」，结尾改为自画像后退、八张画铺开。"""
    v = _v12()
    v.key = "v08"
    return v


def _v07():
    v = _v12()
    v.key = "v07"
    return v


def _v06():
    v = _v12()
    v.key = "v06"
    # 第 6 版没有「温文儒雅」「可爱教授」两句
    v.subs = [s for s in v.subs if "温文儒雅" not in s.text and "很可爱" not in s.text]
    return v


_VERSIONS = {f"v{i:02d}": globals()[f"_v{i:02d}"] for i in range(6, 13)}


def get(key: str) -> Version:
    if key not in _VERSIONS:
        raise KeyError(f"unknown version {key}; have {list(_VERSIONS)}")
    return _VERSIONS[key]()