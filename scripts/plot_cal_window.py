"""Diagram of the ordered future-calendar features (--cal-window 3 --cal-path) for one row.

Example: origin T = 2025-09-26, horizon h = 10, target T+h = 2025-10-06 (inside the Mainland
National Day block). Run from the repository root:  python -m scripts.plot_cal_window
Writes reports/figures/cal_window_features.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import pandas as pd

from tfc.calendar import build_calendar
from tfc.features import build_panel
from tfc.data import load_wide

plt.rcParams["font.family"] = "WenQuanYi Zen Hei"
ORIGIN, H, K, MAXH, NLAG = pd.Timestamp("2025-09-26"), 10, 3, 15, 6
INK, MUTED, GRID = "#1f2933", "#6b7280", "#d1d5db"
C_PAST, C_BTW, C_WIN, C_TGT, C_AFT = "#9ca3af", "#2a78c8", "#e8833a", "#c4342d", "#4a9e6b"


def main():
    days = pd.date_range(ORIGIN - pd.Timedelta(days=NLAG - 1), ORIGIN + pd.Timedelta(days=MAXH), freq="D")
    cal = build_calendar(days[0], days[-1]).loc[days]
    rows = [("cn_off", "본토 휴무일"), ("cn_long_block", "본토 3일+ 연휴"), ("hk_holiday", "홍콩 공휴일")]
    target = ORIGIN + pd.Timedelta(days=H)
    x = {d: i for i, d in enumerate(days)}

    fig, ax = plt.subplots(figsize=(15, 7.6))
    ax.set_xlim(-3.2, len(days) + 0.2); ax.set_ylim(-6.6, 4.4); ax.axis("off")

    # Day grid with the three calendar variables.
    for r, (col, label) in enumerate(rows):
        y = 2 - r
        ax.text(-0.2, y + 0.4, f"{label}\n({col})", ha="right", va="center", fontsize=8.5, color=INK)
        for d in days:
            on = cal.at[d, col] == 1
            past = d <= ORIGIN
            face = (C_PAST if past else INK) if on else "white"
            ax.add_patch(Rectangle((x[d] + 0.05, y + 0.05), 0.9, 0.7, facecolor=face, edgecolor=GRID, lw=0.8,
                                   alpha=0.55 if (on and past) else 1))
    for d in days:
        rel = (d - ORIGIN).days
        lab = "T" if rel == 0 else f"T{rel:+d}"
        ax.text(x[d] + 0.5, 3.62, lab, ha="center", fontsize=7.5, color=C_TGT if d == target else INK,
                fontweight="bold" if d in (ORIGIN, target) else None)
        ax.text(x[d] + 0.5, 3.12, f"{d.month}/{d.day} {'월화수목금토일'[d.weekday()]}", ha="center", va="center",
                fontsize=6.5, color=MUTED)
    ax.plot([x[ORIGIN] + 1] * 2, [-1.75, 4.0], color=INK, lw=1.4, ls="--")
    ax.text(x[ORIGIN] + 1.05, 4.0, "기준일 T (여기까지 관측)", fontsize=8.5, color=INK, va="bottom")
    ax.add_patch(Rectangle((x[target] + 0.02, -0.02), 0.96, 3.0, fill=False, edgecolor=C_TGT, lw=2.2))

    def bracket(a, b, y, color, text, sub):
        ax.add_patch(FancyBboxPatch((x[a] + 0.05, y), x[b] - x[a] + 0.9, 0.42, boxstyle="round,pad=0.02",
                                    facecolor=color, alpha=0.18, edgecolor=color, lw=1.2))
        ax.text((x[a] + x[b] + 1) / 2, y + 0.21, text, ha="center", va="center", fontsize=8.5, color=color,
                fontweight="bold")
        ax.text((x[a] + x[b] + 1) / 2, y - 0.12, sub, ha="center", va="top", fontsize=7.3, color=INK)

    td = lambda k: target + pd.Timedelta(days=k)
    od = lambda k: ORIGIN + pd.Timedelta(days=k)
    bracket(days[0], ORIGIN, -0.75, C_PAST, "과거 관측값 (기존 피처)",
            "시차 lag0~13, 28일 수준·변동성,\n같은 요일 4주 중앙값(기준선)")
    bracket(od(1), td(-1), -0.75, C_BTW, "3번: 기준일~대상일 사이 (btw_*)",
            "T+1 … T+h-1 구간의 본토 휴무일 수, 연휴일 수, 홍콩 공휴일 수,\n마지막 연휴일이 대상일 며칠 전인지(btw_last_long)")
    bracket(td(1), od(MAXH), -0.75, C_AFT, "3번: 대상일 이후 (aft_*)", "T+h+1 … T+15\n연휴일 수, 홍콩 공휴일 수")
    bracket(td(-K), td(K), -2.35, C_WIN, "2번: 대상일 중심 ±3일 창 (_m1~m3, _p1~p3)",
            "변수 3개 × 6자리 = 18열. 위치가 열로 고정되어 순서가 유지됨\n(대상일 기준 정렬 → h가 달라도 같은 패턴은 같은 열)")
    ax.text(x[target] + 0.5, -3.3, "빨간 칸 = 대상일 T+h (기존 피처: 이날의 달력)", ha="center", va="top", fontsize=8,
            color=C_TGT, fontweight="bold")

    # The resulting row (values from the real panel).
    p = build_panel(load_wide(), cal_window=K, cal_path=True)
    r = p[(p["origin"] == ORIGIN) & (p["h"] == H)].iloc[0]
    parts = [("h", r.h)] + [(f"cn_long_block_{s}{j}", r[f"cn_long_block_{s}{j}"]) for s in ("m",) for j in (3, 2, 1)] \
        + [("cn_long_block", r.cn_long_block)] + [(f"cn_long_block_p{j}", r[f"cn_long_block_p{j}"]) for j in (1, 2, 3)] \
        + [(c, r[c]) for c in ["btw_cn_off", "btw_cn_long", "btw_hk_hol", "btw_last_long", "aft_cn_long", "aft_hk_hol"]]
    fmt = lambda ps: "   ".join(f"{k}={int(v)}" for k, v in ps)
    txt = fmt(parts[:8]) + "\n" + fmt(parts[8:])
    ax.text(-3.1, -4.55, "이 행(시계열마다 1행)의 새 입력 예시 — 본토 연휴 변수만 표시, cn_off·hk_holiday도 같은 방식:",
            fontsize=8.5, color=INK, fontweight="bold")
    ax.text(-3.1, -5.0, txt, va="top", fontsize=7.6, color=INK, family="monospace")
    ax.text(-3.1, -6.3, "모델은 (기준일, 시계열, h) 한 행에서 대상일 하루를 예측합니다. h=1~15마다 행이 따로 있고, "
            "창·구간 피처는 그 행의 대상일과 h에 맞춰 다시 계산됩니다.", fontsize=7.8, color=MUTED)
    fig.suptitle(f"순서를 고려한 미래 달력 입력: 기준일 {ORIGIN.date()}, h = {H}, 대상일 {target.date()} (국경절 연휴)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    out = "reports/figures/cal_window_features.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
