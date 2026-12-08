"""Unit checks for the PID baseline (cartpole/pid.py). No simulator needed."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cartpole.pid import PIDConfig, PIDController  # noqa: E402

P = SimpleNamespace(dt=0.01)       # the controller only needs the control period


def test_pid_pushes_cart_under_falling_pole():
    c = PIDController(P, PIDConfig(ki_th=0.0, ki_x=0.0))
    assert c.pid(0.0, 0.1, 0.0, 0.0) > 0       # pole leans +: push cart +
    assert c.pid(0.0, -0.1, 0.0, 0.0) < 0


def test_swingup_pumps_energy_when_low():
    """Below the target amplitude the law must make dE/dt = -m_p l cos(th) thd xdd > 0
    (xdd has the sign of u; no parameters are needed to check the sign)."""
    for th, thd in [(3.0, 1.0), (3.0, -1.0), (2.0, 2.0), (-2.5, -0.5)]:
        c = PIDController(P, PIDConfig(k_cx=0.0, k_cv=0.0))
        u = c.swingup(0.0, th, 0.0, thd)
        assert -math.cos(th) * thd * u > 0


def test_swingup_brakes_after_overshoot():
    """Once the amplitude passes the target (deficit below d_ref) the pump reverses."""
    c = PIDController(P, PIDConfig(k_cx=0.0, k_cv=0.0, d_ref=0.1))
    u = c.swingup(0.0, 0.1, 0.0, 1.0)          # near upright: amplitude ~ pi, deficit ~ 0
    assert -math.cos(0.1) * 1.0 * u < 0


def test_swingup_uses_no_physical_parameters():
    c = PIDController(SimpleNamespace(dt=0.01), PIDConfig())
    c((0.0, 3.0), (0.0, 1.0))


def test_mode_switch_and_integral_reset():
    c = PIDController(P, PIDConfig(ki_th=1.0, ki_x=1.0))
    c((0.0, math.pi), (0.0, 0.0))
    assert not c.balance
    c.i_th = 5.0
    c((0.0, 0.05), (0.0, 0.0))                  # inside the catch box, output not saturated
    assert c.balance and c.n_switch == 1
    assert abs(c.i_th - 0.05 * P.dt) < 1e-12    # reset on entry, then one step integrated
    c((0.0, 0.7), (0.0, 0.0))                   # beyond out_th: back to swing-up
    assert not c.balance


def test_integral_is_clamped():
    cfg = PIDConfig(kp_th=0.0, kd_th=0.0, kp_x=0.0, kd_x=0.0, ki_th=2.0, ki_x=0.0, i_max=0.5)
    c = PIDController(P, cfg)
    for _ in range(10_000):
        c.pid(0.0, 0.3, 0.0, 0.0)
    assert abs(cfg.ki_th * c.i_th) <= 0.5 + 1e-12
