"""Model-free classical baseline: amplitude-feedback swing-up + PID balance.

No learned model, no planning, and no physical parameters: the controller uses only the
measured state (x, th, xd, thd) and gains in actuator units, so it has no knowledge the
learned models are not given.

A PID loop alone cannot swing the pole up: from hanging, the angle error is ~pi and a
linear law just saturates and drives the cart into the rail. The standard classical
answer, and the baseline used here, is a two-mode controller:

1. Swing-up: energy pumping in the style of Astrom & Furuta (2000), but with the pole
   energy replaced by a purely kinematic proxy so that no J, m_p l, M_tot or gear is needed.
       phi  = |wrap(th - pi)|                 swing angle from hanging (0) to upright (pi)
       A    = largest phi in the current half-swing (reset at each turning point, thd = 0)
       d    = (1 + cos A) / 2                 "energy deficit": 1 hanging at rest, 0 at upright
       u    = clip(-k_E (d - d_ref) tanh(thd cos(th) / w) - k_cx x - k_cv xd, -1, 1)
   For a frictionless pendulum the energy above hanging is proportional to 1 - cos A, so d is
   the normalised energy deficit, measured from the swing amplitude instead of computed from
   parameters. Pushing against thd cos th adds pole energy (dE/dt = -m_p l cos th thd xdd),
   so the pump runs while d > d_ref and brakes once the amplitude overshoots. With w -> 0
   the tanh is sign(thd cos th), which pumps at the maximum rate even from the nearly-at-rest
   hanging start. k_cx, k_cv keep the cart centred.

2. Balance, once |wrap th| < in_th, |thd| < in_thd and |x| < in_x (hysteresis: back to
   swing-up when |wrap th| > out_th or |thd| > out_thd). The SAME switching box as the
   MPPI controller's LQR hand-over. Two PID loops, summed:
       u = Kp_th th + Ki_th int(th) + Kd_th thd        pole loop
         + Kp_x  x  + Ki_x  int(x)  + Kd_x  xd         cart-centring loop
   All gains are positive. The pole loop pushes the cart under the falling pole. The
   cart loop has the "wrong-looking" positive sign because the cart-pole is non-minimum
   phase in x: to bring the cart back to the centre it must first move away, so that the
   pole leans towards the centre and the pole loop then carries the cart there.
   Derivative terms act on the measured rates (no derivative kick); integrals use
   conditional integration (frozen while the output saturates in the same direction) plus a
   clamp, and are reset each time balance mode is entered (anti-windup).

Gains come from scripts/p5_pid.py (tuned in MuJoCo on seeds disjoint from evaluation).
The only thing taken from the plant is the control period dt (for the integrals).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass


@dataclass
class PIDConfig:
    # balance: pole-angle PID
    kp_th: float = 8.0
    ki_th: float = 0.0
    kd_th: float = 2.0
    # balance: cart-position PID
    kp_x: float = 1.0
    ki_x: float = 0.0
    kd_x: float = 1.3
    i_max: float = 0.5          # clamp on each integral contribution, in u units
    # swing-up: amplitude-feedback energy pumping (all gains in actuator units)
    k_E: float = 3.0
    d_ref: float = 0.0          # stop pumping when the deficit (1 + cos A)/2 falls to this
    k_cx: float = 0.5
    k_cv: float = 0.5
    w_pump: float = 0.1         # tanh width [rad/s] of the pumping switch
    # mode switching (same box as the MPPI -> LQR hand-over)
    in_th: float = 0.3
    in_thd: float = 2.0
    in_x: float = 1.6
    out_th: float = 0.6
    out_thd: float = 4.0

    @classmethod
    def from_dict(cls, d: dict) -> "PIDConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def clip1(u: float) -> float:
    return max(-1.0, min(1.0, u))


class PIDController:
    """Callable u = ctrl(q, qd), one call per 0.01 s control step (same interface as MPPIController)."""

    def __init__(self, p, cfg: PIDConfig, dt: float | None = None):
        self.cfg = cfg
        self.dt = p.dt if dt is None else dt      # the only plant quantity used
        self.reset()

    def reset(self):
        self.balance = False
        self.n_switch = 0
        self.i_th = 0.0          # integral of th  [rad s]
        self.i_x = 0.0           # integral of x   [m s]
        self.amp = None          # swing amplitude A of the current half-swing [rad]
        self.prev_thd = 0.0

    # closedloop.run_controller logs this flag; for the PID it means "balance mode"
    @property
    def lqr_active(self) -> bool:
        return self.balance

    # ---- the two modes -------------------------------------------------------------
    def swingup(self, x, th, xd, thd) -> float:
        c = self.cfg
        phi = abs(wrap(th - math.pi))
        if self.amp is None or thd * self.prev_thd < 0:      # turning point: new half-swing
            self.amp = phi
        else:
            self.amp = max(self.amp, phi)
        self.prev_thd = thd
        d = 0.5 * (1.0 + math.cos(self.amp))
        pump = math.tanh(thd * math.cos(th) / c.w_pump)
        return clip1(-c.k_E * (d - c.d_ref) * pump - c.k_cx * x - c.k_cv * xd)

    def pid(self, x, th, xd, thd) -> float:
        c = self.cfg
        u_p = c.kp_th * th + c.kd_th * thd + c.kp_x * x + c.kd_x * xd
        u_i = c.ki_th * self.i_th + c.ki_x * self.i_x
        u = u_p + u_i
        # conditional integration: integrate unless the output is saturated and the
        # integral would push it further into saturation
        sat = abs(u) >= 1.0
        if not (sat and u * th > 0):
            self.i_th += th * self.dt
        if not (sat and u * x > 0):
            self.i_x += x * self.dt
        if c.ki_th > 0:
            lim = c.i_max / c.ki_th
            self.i_th = max(-lim, min(lim, self.i_th))
        if c.ki_x > 0:
            lim = c.i_max / c.ki_x
            self.i_x = max(-lim, min(lim, self.i_x))
        return clip1(u)

    def __call__(self, q, qd) -> float:
        c = self.cfg
        x, th, xd, thd = float(q[0]), wrap(float(q[1])), float(qd[0]), float(qd[1])
        if self.balance:
            if abs(th) > c.out_th or abs(thd) > c.out_thd:
                self.balance = False
        elif abs(th) < c.in_th and abs(thd) < c.in_thd and abs(x) < c.in_x:
            self.balance = True
            self.n_switch += 1
            self.i_th = self.i_x = 0.0
        if self.balance:
            return self.pid(x, th, xd, thd)
        return self.swingup(x, th, xd, thd)
