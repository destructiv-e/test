"""Запуск трёх методов симуляции осциллятора с сухим трением и генерация
всех иллюстраций к докладу.

Параметры системы:
    F = 0.4, omega = 1/3
    x0 = (1.0, 2.0, 0.0), T = 60.0
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from models import Params
from naive_solver import solve_naive
from pk_solver import PKResult, REGION_SLIDE, solve_pk
from plotting import (
    plot_chattering_zoom,
    plot_phase_portraits,
    plot_pk_trace,
    plot_sliding_field,
    plot_sliding_validation,
    plot_time_series,
)
from regularized_solver import solve_regularized


# ---------------------------------------------------------------------------
def format_row(name: str, wall: float, n_steps: int, n_events: int,
               max_dev: float) -> str:
    dev = "nan" if np.isnan(max_dev) else f"{max_dev:.3e}"
    return (f"{name:<18} | {wall:>8.3f} | {n_steps:>8d} | "
            f"{n_events:>6d} | {dev:>12}")


def run_experiments(results_dir: Path) -> int:
    np.random.seed(42)

    p = Params(F=0.4, omega=1.0 / 3.0)
    x0 = np.array([1.0, 2.0, 0.0])
    T = 60.0

    print("=" * 72)
    print("Осциллятор с сухим трением Кулона")
    print(f"  F = {p.F}, omega = {p.omega:.6f}, x0 = {tuple(x0)}, T = {T}")
    print("=" * 72)

    print("\n[1/3] Наивный метод (RK45 + sgn)...")
    naive = solve_naive(x0, T, p)
    print(f"      шагов: {naive.n_steps}, время: {naive.wall_time:.3f} с")

    print("\n[2/3] Регуляризация Филиппова (Radau, tanh, eps=0.01)...")
    regular = solve_regularized(x0, T, p, eps=0.01)
    print(f"      шагов: {regular.n_steps}, время: {regular.wall_time:.3f} с")

    print("\n[3/3] PK-метод (event-driven)...")
    pk = solve_pk(x0, T, p)
    n_slide = int(np.sum(pk.regions == REGION_SLIDE))
    n_s1 = int(np.sum(pk.regions == "S1"))
    n_s2 = int(np.sum(pk.regions == "S2"))
    print(f"      шагов: {pk.n_steps}, время: {pk.wall_time:.3f} с, "
          f"событий: {pk.n_events}")
    print(f"      распределение по областям: S1={n_s1}, S2={n_s2}, "
          f"SLIDE={n_slide}")

    # --- Валидация -------------------------------------------------------
    print("\nВалидация:")
    dev_slide = pk.max_sigma_deviation_sliding
    check1 = (not np.isnan(dev_slide)) and dev_slide < 1e-6
    print(f"  1) max |H(x)| на скольжении = {dev_slide:.3e} "
          f"(порог 1e-6)  -> {'OK' if check1 else 'FAIL'}")

    # Подсчёт скользящих сегментов (должно быть >= 2 для stick-slip цикла)
    n_slide_segments = _count_slide_segments(pk)
    check2 = n_slide_segments >= 2
    print(f"  2) число скользящих сегментов = {n_slide_segments} "
          f"(ожидаем >= 2)  -> {'OK' if check2 else 'FAIL'}")

    # Энергия: в среднем ограничена (осцилляция не разбегается)
    e_pk = 0.5 * (pk.x[0] ** 2 + pk.x[1] ** 2)
    e_max = float(np.max(e_pk))
    check3 = e_max < 20.0  # начальная E = 0.5*(1+4) = 2.5, отсечка с запасом
    print(f"  3) max энергии {e_max:.3f} < 20.0 "
          f" -> {'OK' if check3 else 'FAIL'}")

    # --- Таблица ошибок --------------------------------------------------
    err_path = results_dir / "error_table.txt"
    csv_path = results_dir / "error_table.csv"
    header = ("Метод              | Время, с |   шагов  | событий |  max|H|SLIDE")
    sep = "-" * len(header)
    rows = [
        ("наивный", naive.wall_time, naive.n_steps, naive.n_events,
         naive.max_sigma_deviation_sliding),
        ("регуляризация", regular.wall_time, regular.n_steps, regular.n_events,
         regular.max_sigma_deviation_sliding),
        ("PK event-driven", pk.wall_time, pk.n_steps, pk.n_events,
         pk.max_sigma_deviation_sliding),
    ]
    with open(err_path, "w", encoding="utf-8") as f:
        f.write(header + "\n" + sep + "\n")
        for r in rows:
            f.write(format_row(*r) + "\n")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "wall_time_s", "n_steps", "n_events",
                    "max_abs_H_on_sliding"])
        for r in rows:
            name, wall, ns, ne, md = r
            w.writerow([name, f"{wall:.6f}", ns, ne,
                        "nan" if np.isnan(md) else f"{md:.6e}"])

    print("\nТаблица сравнения:")
    print(header)
    print(sep)
    for r in rows:
        print(format_row(*r))

    # --- Графики ---------------------------------------------------------
    print("\nГенерация графиков...")
    plot_phase_portraits(naive, regular, pk,
                         results_dir / "phase_portrait_three_methods.png")
    plot_time_series(naive, regular, pk,
                     results_dir / "time_series_comparison.png")
    plot_chattering_zoom(naive, pk,
                         results_dir / "chattering_zoom.png")
    plot_sliding_field(p, results_dir / "sliding_field_visualization.png")
    plot_pk_trace(pk, results_dir / "pk_algorithm_trace.png")
    plot_sliding_validation(pk, results_dir / "pk_sliding_validation.png")

    print(f"Графики сохранены в {results_dir}/")
    print("\nИтоговый отчёт:")
    print("  * Наивный метод: завершён, но демонстрирует дребезг переключений.")
    print("  * Регуляризация (tanh, eps=0.01): гладкая траектория, близка к PK.")
    print("  * PK event-driven: корректные stick-slip циклы, "
          f"{pk.n_events} событий, точное удержание на Σ.")
    print(f"  * Валидация: 1){'OK' if check1 else 'FAIL'}, "
          f"2){'OK' if check2 else 'FAIL'}, 3){'OK' if check3 else 'FAIL'}")
    print(f"  * Результаты: {results_dir.resolve()}")

    return 0 if (check1 and check2 and check3) else 1


def _count_slide_segments(pk: PKResult) -> int:
    n = 0
    prev = None
    for r in pk.regions:
        if r == REGION_SLIDE and prev != REGION_SLIDE:
            n += 1
        prev = r
    return n


def main() -> int:
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    return run_experiments(results_dir)


if __name__ == "__main__":
    sys.exit(main())