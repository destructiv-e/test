"""Метод 1: наивное интегрирование с np.sign(x2).

Правая часть подставляется напрямую в solve_ivp с method='RK45',
без обработки событий и без локализации поверхности переключения Sigma.
Ожидаемый эффект -- дребезг переключений (chattering) вблизи Sigma.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from models import Params


@dataclass
class NaiveResult:
    t: np.ndarray
    x: np.ndarray  # форма (3, N)
    wall_time: float
    n_steps: int
    n_events: int = 0

    @property
    def max_sigma_deviation_sliding(self) -> float:
        """Максимальное отклонение |x2| в моменты, когда траектория
        находится в предположительно скользящей фазе (|x1 - sin(x3)| < F).

        Для наивного метода скольжение не выделяется явно, поэтому
        применяем это же условие к точкам решения.
        """
        x1, x2, x3 = self.x
        from models import Params as P  # локальный импорт, F берём из умолчаний

        p = P()
        mask = np.abs(np.sin(x3) - x1) < p.F
        if not np.any(mask):
            return float("nan")
        return float(np.max(np.abs(x2[mask])))


def rhs_naive(t: float, x: np.ndarray, p: Params) -> np.ndarray:
    """Разрывная правая часть: sgn(x2) подставляется напрямую."""
    x1, x2, x3 = x
    return np.array([x2, -x1 + np.sin(x3) - p.F * np.sign(x2), p.omega])


def solve_naive(
        x0: np.ndarray,
        T: float,
        p: Params,
        max_step: float = 0.02,
        rtol: float = 1e-3,
        atol: float = 1e-6,
) -> NaiveResult:
    """Запуск наивного решателя RK45.

    Важно: при sgn(x2) правая часть разрывна, поэтому RK45 с жёсткими
    толерансами будет бесконечно уменьшать шаг около Sigma.  Здесь
    намеренно используются мягкие tol-ы -- иначе интегратор просто
    зависает, а нам нужен наивный прогон, демонстрирующий chattering,
    а не арифметически "правильный" результат.
    """
    t_span = (0.0, T)

    wall_start = time.perf_counter()
    sol = solve_ivp(
        rhs_naive,
        t_span,
        x0,
        args=(p,),
        method="RK45",
        max_step=max_step,
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )
    wall_time = time.perf_counter() - wall_start

    return NaiveResult(
        t=sol.t,
        x=sol.y,
        wall_time=wall_time,
        n_steps=int(sol.t.size),
    )