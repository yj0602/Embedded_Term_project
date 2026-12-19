"""Two static report figures (PNG, light surface) from the recorded deterministic evaluations."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for name in ("Malgun Gothic", "NanumGothic", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# Figure 1: stage reach on development 30 (reward comparison, same initial policy and budget)
stages = ["정렬", "안정 파지", "리프트", "운반", "안착", "해제", "전체 성공"]
series = [
    ("BC 4,000 (시작점)", "#9c9c9c", [24, 14, 7, 3, 2, 2, 2]),
    ("단계별 보상 22항", "#257de0", [23, 13, 5, 3, 1, 1, 0]),
    ("기본 보상 7항", "#f47230", [23, 17, 6, 4, 3, 3, 2]),
    ("기본 + 리프트 (최종)", "#00b894", [24, 17, 6, 5, 3, 3, 3]),
]
fig, ax = plt.subplots(figsize=(8.2, 3.9), dpi=200)
width, gap = 0.19, 0.012
for i, (label, color, values) in enumerate(series):
    xs = [s + (i - 1.5) * (width + gap) for s in range(len(stages))]
    ax.bar(xs, values, width=width, color=color, label=label, edgecolor="white", linewidth=0.8)
for s, value in enumerate(series[-1][2]):  # selective labels: final candidate only
    ax.text(s + 1.5 * (width + gap), value + 0.4, str(value), ha="center", va="bottom", fontsize=8, color=TEXT)
ax.set_xticks(range(len(stages)), stages)
ax.set_ylim(0, 30)
ax.set_ylabel("도달 회차 (개발 30회)", color=MUTED, fontsize=9)
ax.set_title("보상 설계별 단계 도달 (BC 정규화 SAC 10,000전이, 같은 Seed)", loc="left", fontsize=11, color=TEXT)
style(ax)
ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), labelcolor=TEXT)
fig.tight_layout()
fig.savefig(out / "fig_reward_comparison.png", facecolor="white")
plt.close(fig)

# Figure 2: steady grasps on development 12 during SAC (same BC start)
steps = [0, 5000, 10000, 15000, 20000]
lines = [
    ("표준 SAC (A)", "#6a4ce2", [6, 0, 0, 1, 0]),
    ("+ 작은 탐색·Critic 선행 (B)", "#f2a600", [6, 6, 0, 0, 0]),
    ("+ BC 정규화 항 (C)", "#257de0", [6, 6, 6, 5, 3]),
]
fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=200)
for label, color, values in lines:
    ax.plot(steps, values, color=color, linewidth=2, marker="o", markersize=5,
            markeredgecolor="white", markeredgewidth=1.5, label=label)
short = {"표준 SAC (A)": ("A", -9), "+ 작은 탐색·Critic 선행 (B)": ("B", 9),
         "+ BC 정규화 항 (C)": ("C", 0)}
for label, color, values in lines:
    text, dy = short[label]
    ax.annotate(text, (steps[-1], values[-1]), xytext=(9, dy), textcoords="offset points",
                va="center", fontsize=9, color=TEXT)
ax.set_xticks(steps, ["0\n(BC)", "5,000", "10,000", "15,000", "20,000"])
ax.set_xlim(-500, 22500)
ax.set_ylim(-0.5, 12)
ax.set_ylabel("안정 파지 회차 (개발 12회)", color=MUTED, fontsize=9)
ax.set_xlabel("SAC 온라인 전이", color=MUTED, fontsize=9)
ax.set_title("SAC 학습 중 행동 유지 (같은 BC 시작 정책, 단계별 보상)", loc="left", fontsize=11, color=TEXT)
style(ax)
ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=TEXT)
fig.tight_layout()
fig.savefig(out / "fig_sac_stability.png", facecolor="white")
plt.close(fig)
print("saved", sorted(p.name for p in out.glob("*.png")))
