"""Метод 2: регуляризация Филиппова через сглаживание sgn ~ tanh(x2 / eps).

Исходная разрывная правая часть заменяется на гладкую:

    y'' + y = sin(omega * t) - F * tanh(y' / eps)

При малом eps получаем гладкую правую часть, система становится жёсткой
в окрестности Sigma, поэтому используется неявный метод Radau.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from models import Params


@dataclass
class RegularizedResult:
    t: np.ndarray
    x: np.ndarray
    wall_time: float
    n_steps: int
    eps: float
    n_events: int = 0

    @property
    def max_sigma_deviation_sliding(self) -> float:
        """Максимальное |x2| в точках, где условие скольжения выполнено."""
        x1, x2, x3 = self.x
        from models import Params as P

        p = P()
        mask = np.abs(np.sin(x3) - x1) < p.F
        if not np.any(mask):
            return float("nan")
        return float(np.max(np.abs(x2[mask])))


def rhs_regularized(t: float, x: np.ndarray, p: Params, eps: float) -> np.ndarray:
    """Гладкая правая часть: sgn(x2) заменён на tanh(x2 / eps)."""
    x1, x2, x3 = x
    return np.array([x2, -x1 + np.sin(x3) - p.F * np.tanh(x2 / eps), p.omega])


def solve_regularized(
        x0: np.ndarray,
        T: float,
        p: Params,
        eps: float = 0.01,
        max_step: float = 0.05,
        rtol: float = 1e-7,
        atol: float = 1e-10,
) -> RegularizedResult:
    """Запуск регуляризованного решателя (неявный Radau)."""
    t_span = (0.0, T)
    t_eval = np.linspace(0.0, T, int(T / 0.01) + 1)

    wall_start = time.perf_counter()
    sol = solve_ivp(
        rhs_regularized,
        t_span,
        x0,
        args=(p, eps),
        method="Radau",
        t_eval=t_eval,
        max_step=max_step,
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )
    wall_time = time.perf_counter() - wall_start

    return RegularizedResult(
        t=sol.t,
        x=sol.y,
        wall_time=wall_time,
        n_steps=int(sol.t.size),
        eps=eps,
    )