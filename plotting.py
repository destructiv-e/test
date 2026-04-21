"""Построение иллюстраций для презентации.

Все подписи на русском. Шрифт matplotlib по умолчанию (DejaVu Sans)
поддерживает кириллицу.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from models import Params, sigma1, sigma2
from naive_solver import NaiveResult
from pk_solver import PKResult, REGION_S1, REGION_S2, REGION_SLIDE
from regularized_solver import RegularizedResult
# Настройки оформления -- Beamer-совместимый размер, dpi 220.
# savefig.dpi важен для растровых .png, но основной формат -- PDF (вектор).
mpl.rcParams.update(
    {
        "figure.dpi": 110,
        "lines.linewidth": 1.2,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "pdf.fonttype": 42,   # TrueType в PDF, чтобы текст был редактируемым
        "ps.fonttype": 42,
    }
)


# ---------------------------------------------------------------------------
# Вспомогательная функция: разбить траекторию PK на непрерывные сегменты
# по типу области, чтобы рисовать разными цветами / толщинами.
# ---------------------------------------------------------------------------
def _segments_by_region(
        t: np.ndarray, x: np.ndarray, regions: np.ndarray
) -> Iterable[tuple[str, np.ndarray, np.ndarray]]:
    """Итерировать по максимальным непрерывным участкам с одной областью."""
    if t.size == 0:
        return
    i0 = 0
    for i in range(1, t.size):
        if regions[i] != regions[i0]:
            yield regions[i0], t[i0: i + 1], x[:, i0: i + 1]
            i0 = i
    yield regions[i0], t[i0:], x[:, i0:]


# ---------------------------------------------------------------------------
# График 1: три фазовых портрета в ряд
# ---------------------------------------------------------------------------
def plot_phase_portraits(
        naive: NaiveResult,
        regular: RegularizedResult,
        pk: PKResult,
        out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))

    def _common(ax, title):
        ax.axhline(0.0, color="k", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.set_xlabel(r"$x_1$ (положение $y$)")
        ax.set_ylabel(r"$x_2$ (скорость $\dot y$)")
        ax.set_title(title)

    # Наивный
    axes[0].plot(naive.x[0], naive.x[1], color="#1f77b4", linewidth=0.9)
    _common(axes[0], "Наивный метод с sgn")

    # Регуляризация
    axes[1].plot(regular.x[0], regular.x[1], color="#1f77b4", linewidth=0.9)
    _common(axes[1], f"Регуляризация tanh, ε={regular.eps}")

    # PK: тонкая синяя для S1/S2, толстая красная для скольжения.
    # Во время стик-фазы dx1/dt = x2 = 0, поэтому сегмент скольжения
    # вырождается в точку в проекции (x1, x2). Рисуем её крупным маркером.
    for reg, t_seg, x_seg in _segments_by_region(pk.t, pk.x, pk.regions):
        if reg == REGION_SLIDE:
            axes[2].plot(x_seg[0], x_seg[1], color="#d62728", linewidth=3.0,
                         marker="o", markersize=6, markerfacecolor="#d62728",
                         markeredgecolor="white", markeredgewidth=0.5,
                         solid_capstyle="round")
        else:
            axes[2].plot(x_seg[0], x_seg[1], color="#1f77b4", linewidth=0.9)
    _common(axes[2], "PK-метод (event-driven)")

    # Подпись легенды для правого подграфика
    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D([0], [0], color="#1f77b4", linewidth=1.4, label="гладкие дуги"),
        Line2D([0], [0], color="#d62728", linewidth=2.6, label="скольжение"),
        Line2D([0], [0], color="k", linestyle=":", linewidth=0.8,
               label=r"$\Sigma = \{x_2 = 0\}$"),
    ]
    axes[2].legend(handles=legend_handles, loc="upper right")

    # Синхронизируем пределы для честного сравнения
    xlim = (
        min(a.get_xlim()[0] for a in axes),
        max(a.get_xlim()[1] for a in axes),
    )
    ylim = (
        min(a.get_ylim()[0] for a in axes),
        max(a.get_ylim()[1] for a in axes),
    )
    for a in axes:
        a.set_xlim(xlim)
        a.set_ylim(ylim)

    fig.suptitle("Фазовые портреты осциллятора с сухим трением: "
                 "сравнение трёх методов", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# График 2: временные ряды x2(t) (3x1)
# ---------------------------------------------------------------------------
def plot_time_series(
        naive: NaiveResult,
        regular: RegularizedResult,
        pk: PKResult,
        out_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.5), sharex=True)

    axes[0].plot(naive.t, naive.x[1], color="#1f77b4", linewidth=0.8)
    axes[0].set_ylabel(r"$x_2(t)$")
    axes[0].set_title("Наивный метод: виден дребезг переключений вблизи Σ")
    axes[0].axhline(0.0, color="k", linestyle=":", linewidth=0.7, alpha=0.6)

    axes[1].plot(regular.t, regular.x[1], color="#2ca02c", linewidth=0.9)
    axes[1].set_ylabel(r"$x_2(t)$")
    axes[1].set_title(f"Регуляризация Филиппова (tanh, ε={regular.eps}): "
                      "гладкая траектория")
    axes[1].axhline(0.0, color="k", linestyle=":", linewidth=0.7, alpha=0.6)

    # PK с цветными сегментами
    color_map = {
        REGION_S1: "#1f77b4",
        REGION_S2: "#ff7f0e",
        REGION_SLIDE: "#d62728",
    }
    for reg, t_seg, x_seg in _segments_by_region(pk.t, pk.x, pk.regions):
        lw = 2.2 if reg == REGION_SLIDE else 0.9
        axes[2].plot(t_seg, x_seg[1], color=color_map[reg], linewidth=lw)
    axes[2].set_ylabel(r"$x_2(t)$")
    axes[2].set_xlabel(r"время $t$")
    axes[2].set_title("PK-метод: плато на $x_2=0$ соответствует скользящему "
                      "режиму")
    axes[2].axhline(0.0, color="k", linestyle=":", linewidth=0.7, alpha=0.6)

    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D([0], [0], color=color_map[REGION_S1], lw=1.4,
               label=r"поле $F_1$ ($x_2>0$)"),
        Line2D([0], [0], color=color_map[REGION_S2], lw=1.4,
               label=r"поле $F_2$ ($x_2<0$)"),
        Line2D([0], [0], color=color_map[REGION_SLIDE], lw=2.2,
               label=r"поле $\hat F_{12}$ (скольжение)"),
    ]
    axes[2].legend(handles=legend_handles, loc="upper right", ncol=3)

    fig.suptitle("Скорость $x_2(t)$: сравнение трёх методов", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# График 3: zoom на дребезг наивного метода
# ---------------------------------------------------------------------------
def plot_chattering_zoom(
        naive: NaiveResult,
        pk: PKResult,
        out_path: Path,
) -> None:
    """Показать крупно фрагмент x2(t) наивного метода у первого скольжения.

    Две панели: слева обзорное окно +/- 1.5 с вокруг входа в скольжение;
    справа плотный zoom в сам stick-интервал, где на микро-масштабе видна
    осцилляция с амплитудой порядка шага RK45 -- это и есть дребезг.
    """
    t_enter = None
    t_exit = None
    for t_ev, kind in pk.events:
        if kind == "enter_slide" and t_enter is None:
            t_enter = t_ev
        elif t_enter is not None and kind in ("exit_to_S1", "exit_to_S2"):
            t_exit = t_ev
            break
    if t_enter is None:
        t_enter = naive.t[-1] / 3.0
    if t_exit is None:
        t_exit = t_enter + 1.0

    # Обзорное окно
    t0 = max(0.0, t_enter - 1.5)
    t1 = min(naive.t[-1], t_exit + 1.5)
    mask_wide = (naive.t >= t0) & (naive.t <= t1)

    # Плотный zoom на стик-интервал: маленький запас по t, y
    dt_pad = 0.05 * (t_exit - t_enter)
    t0_z = t_enter + dt_pad
    t1_z = t_exit - dt_pad
    mask_zoom = (naive.t >= t0_z) & (naive.t <= t1_z)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    ax = axes[0]
    ax.plot(naive.t[mask_wide], naive.x[1, mask_wide], color="#1f77b4",
            linewidth=0.9, label="наивный RK45 + sgn")
    ax.axhline(0.0, color="k", linestyle=":", linewidth=0.8, alpha=0.7,
               label=r"$\Sigma = \{x_2=0\}$")
    ax.axvline(t_enter, color="#d62728", linestyle="--", linewidth=1.0,
               label="вход в скольжение (PK)")
    ax.axvline(t_exit, color="#2ca02c", linestyle="--", linewidth=1.0,
               label="выход из скольжения (PK)")
    ax.set_xlabel(r"время $t$")
    ax.set_ylabel(r"$x_2(t)$")
    ax.set_title("Обзор: stick-интервал целиком")
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    ax.plot(naive.t[mask_zoom], naive.x[1, mask_zoom], color="#1f77b4",
            linewidth=0.7, marker=".", markersize=3.0,
            label="шаги RK45")
    ax.axhline(0.0, color="k", linestyle=":", linewidth=0.8, alpha=0.7)
    # Тонкий y-диапазон, чтобы было видно микро-осцилляцию
    if mask_zoom.any():
        amp = max(1e-4, float(np.max(np.abs(naive.x[1, mask_zoom]))))
        ax.set_ylim(-1.2 * amp, 1.2 * amp)
    ax.set_xlabel(r"время $t$")
    ax.set_ylabel(r"$x_2(t)$ (тонкий масштаб)")
    ax.set_title("Zoom: микро-осцилляция ~ шаг интегратора")
    ax.legend(loc="best", fontsize=8)

    fig.suptitle("Дребезг переключений при наивном интегрировании", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# График 4: скользящая область на Sigma в плоскости (x1, x3)
# ---------------------------------------------------------------------------
def plot_sliding_field(p: Params, out_path: Path) -> None:
    # Сетка по x3 in [0, 2 pi], x1 in окрестности [-2, 2]
    x3 = np.linspace(0.0, 2 * np.pi, 400)
    x1 = np.linspace(-2.0, 2.0, 400)
    X3, X1 = np.meshgrid(x3, x1)

    # Условие скольжения: |sin(x3) - x1| < F
    inside = np.abs(np.sin(X3) - X1) < p.F

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    # Закрашенная область скольжения
    ax.contourf(X3, X1, inside.astype(float), levels=[0.5, 1.5],
                colors=["#ffd27f"], alpha=0.65)

    # Границы Sigma_hat_minus (sin(x3) - x1 = +F) и Sigma_hat_plus (... = -F)
    ax.plot(x3, np.sin(x3) - p.F, color="#d62728", linewidth=2.2,
            label=r"$\hat\Sigma^-:\ \sin(x_3)-x_1=+F$")
    ax.plot(x3, np.sin(x3) + p.F, color="#2ca02c", linewidth=2.2,
            label=r"$\hat\Sigma^+:\ \sin(x_3)-x_1=-F$")

    # Поле F12 = (0, 0, omega) лежит вдоль оси x3 -> стрелки вправо
    arrow_x3 = np.linspace(0.3, 2 * np.pi - 0.3, 11)
    arrow_x1 = np.linspace(-1.7, 1.7, 7)
    for a3 in arrow_x3:
        for a1 in arrow_x1:
            if abs(np.sin(a3) - a1) < p.F:
                ax.annotate(
                    "",
                    xy=(a3 + 0.35, a1),
                    xytext=(a3, a1),
                    arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
                )

    ax.set_xlabel(r"$x_3 = \omega t \,\mathrm{mod}\, 2\pi$")
    ax.set_ylabel(r"$x_1 = y$")
    ax.set_title(r"Скользящая область $\hat\Sigma$ на $\Sigma$ "
                 r"(поле $F_{12}=(0,0,\omega)^T$)")
    ax.set_xlim(0, 2 * np.pi)
    ax.set_ylim(-2, 2)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# График 5: трассировка PK во времени с отметками событий
# ---------------------------------------------------------------------------
def plot_pk_trace(pk: PKResult, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.2))

    color_map = {
        REGION_S1: "#1f77b4",
        REGION_S2: "#ff7f0e",
        REGION_SLIDE: "#2ca02c",
    }

    for reg, t_seg, x_seg in _segments_by_region(pk.t, pk.x, pk.regions):
        lw = 2.2 if reg == REGION_SLIDE else 1.1
        ax.plot(t_seg, x_seg[1], color=color_map[reg], linewidth=lw)

    # Цвета и стили для разных типов событий
    event_style = {
        "crossing": ("#555555", "-.", "пересечение"),
        "enter_slide": ("#d62728", "--", "вход в скольжение"),
        "exit_to_S1": ("#8a2be2", ":", "выход в $S_1$"),
        "exit_to_S2": ("#006400", ":", "выход в $S_2$"),
    }

    drawn_labels = set()
    for t_ev, kind in pk.events:
        color, ls, label = event_style.get(kind, ("k", "--", kind))
        lab = label if kind not in drawn_labels else None
        drawn_labels.add(kind)
        ax.axvline(t_ev, color=color, linestyle=ls, linewidth=0.8, alpha=0.7,
                   label=lab)

    ax.axhline(0.0, color="k", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.set_xlabel(r"время $t$")
    ax.set_ylabel(r"$x_2(t)$")
    ax.set_title("PK-метод: $x_2(t)$ с отметками событий и текущим полем "
                 "(синий $F_1$, оранжевый $F_2$, зелёный $\\hat F_{12}$)")
    # Легенда вне осей, чтобы не перекрывать данные
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5,
              fontsize=9, frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Бонус: проверка на скользящих сегментах |H(x)| < 1e-6
# ---------------------------------------------------------------------------
def plot_sliding_validation(pk: PKResult, out_path: Path) -> None:
    mask = pk.regions == REGION_SLIDE
    if not np.any(mask):
        return
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.semilogy(pk.t[mask], np.abs(pk.x[1, mask]) + 1e-16,
                linestyle="none", marker=".", markersize=2.0, color="#d62728")
    ax.axhline(1e-6, color="k", linestyle="--", linewidth=0.8,
               label=r"порог $10^{-6}$")
    ax.set_xlabel(r"время $t$")
    ax.set_ylabel(r"$|H(x(t))|$ (лог. шкала)")
    ax.set_title(r"Отклонение от $\Sigma$ на скользящих сегментах "
                 "(эффект стабилизации PK)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)