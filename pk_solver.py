"""Метод 3: событийно-ориентированный алгоритм Пииройнена-Кузнецова (PK).

Алгоритм поддерживает дискретное состояние (region in {S1, S2, SLIDE})
и переключает правую часть при пересечении Sigma или выходе из скольжения.
Локализация нулей функций событий выполняется встроенным механизмом
scipy.integrate.solve_ivp (events=...).

Функции событий:
    e1(x) = H(x)      = x2                          -- пересечение Sigma
    e2(x) = sigma1(x) = -x1 + sin(x3) - F           -- касание (граница
                                                       Sigma_hat_minus)
    e3(x) = sigma2(x) = -x1 + sin(x3) + F           -- касание (граница
                                                       Sigma_hat_plus)

Условия переключения при попадании на Sigma из S_i (e1 = 0):
    mu12 = (x1 - sin(x3)) / F
      |mu12| <  1  =>  вход в скольжение
      |mu12| >= 1  =>  пересечение (crossing) в другую регулярную область

Условия выхода из скольжения:
    sigma1 -> 0   (направление +1)  =>  выход в S1
    sigma2 -> 0   (направление -1)  =>  выход в S2

На скользящей области интегрируется стабилизированное поле
    F_hat_12(x) = F12(x) - C * H(x) * grad H(x).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from models import (
    F1,
    F2,
    F12_stabilized,
    H,
    Params,
    mu12,
    sigma1,
    sigma2,
)

# Константы для дискретного состояния
REGION_S1 = "S1"
REGION_S2 = "S2"
REGION_SLIDE = "SLIDE"

# Типы событий для журнала
EVT_CROSSING = "crossing"
EVT_ENTER_SLIDE = "enter_slide"
EVT_EXIT_TO_S1 = "exit_to_S1"
EVT_EXIT_TO_S2 = "exit_to_S2"


@dataclass
class PKResult:
    t: np.ndarray
    x: np.ndarray  # форма (3, N)
    regions: np.ndarray  # массив строк длины N: какое поле использовалось
    events: List[Tuple[float, str]] = field(default_factory=list)
    wall_time: float = 0.0
    n_steps: int = 0

    @property
    def n_events(self) -> int:
        return len(self.events)

    @property
    def max_sigma_deviation_sliding(self) -> float:
        """Максимальное |H(x)| на сегментах скольжения (валидация стаб-ции)."""
        mask = self.regions == REGION_SLIDE
        if not np.any(mask):
            return float("nan")
        return float(np.max(np.abs(self.x[1, mask])))


# ---------------------------------------------------------------------------
# Функции событий. Каждая принимает (t, x, p) и возвращает скалярную величину,
# ноль которой локализует событие.
# ---------------------------------------------------------------------------
def _make_event(func, direction: int, terminal: bool = True):
    """Обёртка для функций событий scipy: задаёт direction/terminal."""
    func.direction = direction
    func.terminal = terminal
    return func


def _event_cross_sigma_from_S1(t, x, p):  # x2 пересекает 0 сверху вниз
    return x[1]


def _event_cross_sigma_from_S2(t, x, p):  # x2 пересекает 0 снизу вверх
    return x[1]


def _event_exit_to_S1(t, x, p):  # sigma1 = 0, направление +1
    return sigma1(x, p)


def _event_exit_to_S2(t, x, p):  # sigma2 = 0, направление -1
    return sigma2(x, p)


def _determine_initial_region(x0: np.ndarray, p: Params) -> str:
    """Определить начальную дискретную область по x0."""
    if x0[1] > 0:
        return REGION_S1
    if x0[1] < 0:
        return REGION_S2
    # На Sigma: различаем скольжение и пересечение по mu12
    mu = mu12(x0, p)
    if abs(mu) < 1.0:
        return REGION_SLIDE
    return REGION_S1 if mu <= -1.0 else REGION_S2


def solve_pk(
        x0: np.ndarray,
        T: float,
        p: Params,
        max_step: float = 0.01,
        rtol: float = 1e-9,
        atol: float = 1e-12,
        dt_out: float = 0.005,
) -> PKResult:
    """Event-driven симуляция системы Филиппова по схеме Пииройнена-Кузнецова.

    Алгоритм:
      1. Определить текущую область по положению x.
      2. Проинтегрировать соответствующее поле до ближайшего события.
      3. По типу события обновить область и продолжить.
    """
    wall_start = time.perf_counter()

    t_segments: List[np.ndarray] = []
    x_segments: List[np.ndarray] = []
    region_segments: List[np.ndarray] = []
    events_log: List[Tuple[float, str]] = []

    region = _determine_initial_region(x0, p)
    t_cur = 0.0
    x_cur = np.array(x0, dtype=float).copy()

    # Для ограничения числа итераций на случай численных зависаний
    MAX_ITER = 10_000
    safety = 0

    while t_cur < T - 1e-12 and safety < MAX_ITER:
        safety += 1
        t_span = (t_cur, T)
        # dense output для равномерной выборки внутри сегмента
        if region == REGION_S1:
            events = [_make_event(_event_cross_sigma_from_S1, direction=-1)]
            rhs = F1
        elif region == REGION_S2:
            events = [_make_event(_event_cross_sigma_from_S2, direction=+1)]
            rhs = F2
        else:  # SLIDE
            events = [
                _make_event(_event_exit_to_S1, direction=+1),
                _make_event(_event_exit_to_S2, direction=-1),
            ]
            rhs = F12_stabilized

        method = "RK45" if region != REGION_SLIDE else "RK45"
        sol = solve_ivp(
            rhs,
            t_span,
            x_cur,
            args=(p,),
            method=method,
            events=events,
            dense_output=True,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
        )

        # Определяем конец сегмента: либо время события, либо T
        event_time = None
        event_kind = None
        if region == REGION_S1 and sol.t_events[0].size > 0:
            event_time = float(sol.t_events[0][0])
            x_at_event = sol.y_events[0][0]
            mu = mu12(x_at_event, p)
            if abs(mu) < 1.0:
                event_kind = EVT_ENTER_SLIDE
                next_region = REGION_SLIDE
            else:
                event_kind = EVT_CROSSING
                next_region = REGION_S2
        elif region == REGION_S2 and sol.t_events[0].size > 0:
            event_time = float(sol.t_events[0][0])
            x_at_event = sol.y_events[0][0]
            mu = mu12(x_at_event, p)
            if abs(mu) < 1.0:
                event_kind = EVT_ENTER_SLIDE
                next_region = REGION_SLIDE
            else:
                event_kind = EVT_CROSSING
                next_region = REGION_S1
        elif region == REGION_SLIDE:
            # Возможны события sigma1=0 или sigma2=0
            t_ev1 = sol.t_events[0][0] if sol.t_events[0].size > 0 else np.inf
            t_ev2 = sol.t_events[1][0] if sol.t_events[1].size > 0 else np.inf
            if t_ev1 < t_ev2 and np.isfinite(t_ev1):
                event_time = float(t_ev1)
                x_at_event = sol.y_events[0][0]
                event_kind = EVT_EXIT_TO_S1
                next_region = REGION_S1
            elif np.isfinite(t_ev2):
                event_time = float(t_ev2)
                x_at_event = sol.y_events[1][0]
                event_kind = EVT_EXIT_TO_S2
                next_region = REGION_S2
            else:
                event_time = None

        t_end = event_time if event_time is not None else float(sol.t[-1])

        # Равномерная выборка внутри сегмента через dense_output
        if t_end > t_cur + 1e-15:
            n_out = max(2, int(np.ceil((t_end - t_cur) / dt_out)) + 1)
            t_grid = np.linspace(t_cur, t_end, n_out)
            x_grid = sol.sol(t_grid)
        else:
            t_grid = np.array([t_cur])
            x_grid = x_cur.reshape(3, 1)

        t_segments.append(t_grid)
        x_segments.append(x_grid)
        region_segments.append(np.full(t_grid.shape, region))

        if event_kind is not None:
            events_log.append((t_end, event_kind))
            # Для стабильности: при входе в скольжение принудительно обнулим x2
            t_cur = t_end
            x_cur = np.asarray(x_at_event, dtype=float).copy()
            if event_kind == EVT_ENTER_SLIDE:
                x_cur[1] = 0.0
            region = next_region
        else:
            # Событие не произошло -- значит дошли до T
            t_cur = t_end
            x_cur = x_grid[:, -1].copy()
            break

    # Склеиваем сегменты, убирая дубликаты на стыках
    t_all_list = [t_segments[0]]
    x_all_list = [x_segments[0]]
    reg_all_list = [region_segments[0]]
    for i in range(1, len(t_segments)):
        t_seg = t_segments[i]
        x_seg = x_segments[i]
        r_seg = region_segments[i]
        if t_seg.size > 0 and t_seg[0] == t_all_list[-1][-1]:
            t_seg = t_seg[1:]
            x_seg = x_seg[:, 1:]
            r_seg = r_seg[1:]
        t_all_list.append(t_seg)
        x_all_list.append(x_seg)
        reg_all_list.append(r_seg)

    t_all = np.concatenate(t_all_list)
    x_all = np.concatenate(x_all_list, axis=1)
    regions_all = np.concatenate(reg_all_list)

    wall_time = time.perf_counter() - wall_start

    return PKResult(
        t=t_all,
        x=x_all,
        regions=regions_all,
        events=events_log,
        wall_time=wall_time,
        n_steps=int(t_all.size),
    )