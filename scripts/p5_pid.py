"""Model-free classical baseline for Phase 5: amplitude-feedback swing-up + PID balance
(cartpole/pid.py). It uses no physical parameters and no model, only the measured state.

Tuning happens in MuJoCo only, on starts and seeds disjoint from evaluation (env seeds 0-19):

  balance   Random search (then multiplicative coordinate refinement) over the six PID gains
            (Kp, Ki, Kd for the pole angle and for the cart position). Each candidate is run, in
            balance mode only, for 5 s from N_BAL fixed starts drawn uniformly inside the catch box
            (|th| <= 0.3, |thd| <= 2, |x| <= 1, |xd| <= 1) for 8 s. Half of the starts carry a constant
            actuator bias b ~ U(+-0.1) (u_applied = u + b): a PD loop leaves the cart offset by
            -b / Kp_x there, which only the integral terms remove, so Ki is tuned against a real
            need instead of an idealised plant.
            Rank: (1) starts held (never leaves |th| < 0.6, rail never hit) - more is better;
                  (2) mean cost  int_0^8 (th^2 + 0.1 x^2 + 0.01 u^2) dt + 10 int_5^8 (th^2 + x^2) dt
                      (transient + steady state; the second term is what the integral gains act on).
  swingup   With the balance gains frozen, random search over the swing-up gains
            (k_E, d_ref, k_cx, k_cv, w_pump) on full 10 s episodes, env seeds 100-109
            (the seeds Phase 5 used to tune MPPI). Rank: successes, then rail margin
            (worst max |x| <= 1.4 m), then mean time to balance, then mean max |x|.
  eval      Env seeds 0-19 with the frozen config, scored exactly like the MPPI runs
            (cartpole/closedloop.score). Runs are saved as results/p5_runs/pid_seed<s>.npz, so
            `python scripts/p5_mppi.py --stage report` puts the baseline in the same table/figures.

Usage:   python scripts/p5_pid.py [--stage all|balance|swingup|eval] [--workers 4]
Outputs: results/p5_pid_config.json, results/p5_pid_tuning_balance.csv,
         results/p5_pid_tuning_swingup.csv, results/p5_pid.json, results/p5_runs/pid_seed*.npz
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cartpole.pid import PIDConfig  # noqa: E402
from cartpole.plotting import RES_DIR  # noqa: E402

CFG_PATH = RES_DIR / "p5_pid_config.json"
RUN_DIR = RES_DIR / "p5_runs"
TUNE_SEEDS = list(range(100, 110))
EVAL_SEEDS = list(range(20))

N_BAL, BAL_S, BAL_SEED = 60, 8.0, 2024
SS_S, SS_W = 3.0, 10.0        # steady-state window (last SS_S seconds) and its weight
X_MARGIN = 1.4                # swing-up candidates must keep max |x| <= this (rail at 1.8)
BAL_KEYS = ("kp_th", "ki_th", "kd_th", "kp_x", "ki_x", "kd_x")
# (low, high, P(exactly 0)) - log-uniform between low and high
BAL_SPACE = dict(kp_th=(2.0, 40.0, 0.0), ki_th=(0.05, 20.0, 0.25), kd_th=(0.2, 8.0, 0.0),
                 kp_x=(0.05, 5.0, 0.0), ki_x=(0.01, 3.0, 0.25), kd_x=(0.05, 6.0, 0.0))
SW_KEYS = ("k_E", "d_ref", "k_cx", "k_cv", "w_pump")
SW_SPACE = dict(k_E=(0.3, 30.0, "log"), d_ref=(0.0, 0.15, "lin"), k_cx=(0.02, 3.0, "log"),
                k_cv=(0.02, 3.0, "log"), w_pump=(0.01, 0.5, "log"))


# ---------------------------------------------------------------------------------------
# worker state (one MuJoCo env per process)
_W = {}


def _init_worker():
    from cartpole.loading import get_params
    from cartpole.params import make_env
    _W["p"] = get_params()
    _W["physics"] = make_env(0).physics


def balance_starts():
    rng = np.random.default_rng(BAL_SEED)
    s = np.column_stack([rng.uniform(-1, 1, N_BAL), rng.uniform(-0.3, 0.3, N_BAL),
                         rng.uniform(-1, 1, N_BAL), rng.uniform(-2, 2, N_BAL)])
    bias = np.where(np.arange(N_BAL) % 2 == 1, rng.uniform(-0.1, 0.1, N_BAL), 0.0)
    return s, bias


def balance_eval(gains: dict) -> dict:
    """Balance-only episodes from the fixed catch-box starts. Returns held count and mean cost."""
    from cartpole.pid import PIDController, wrap
    p, physics = _W["p"], _W["physics"]
    cfg = PIDConfig.from_dict({**PIDConfig().to_dict(), **gains})
    starts, bias = balance_starts()
    n = int(round(BAL_S / p.dt))
    n_ss = n - int(round(SS_S / p.dt))
    held, costs, settled = 0, [], 0
    for s0, b in zip(starts, bias):
        ctrl = PIDController(p, cfg)
        ctrl.balance = True
        with physics.reset_context():
            physics.data.qpos[:] = s0[:2]
            physics.data.qvel[:] = s0[2:]
        ok, J = True, 0.0
        for k in range(n):
            x, th = float(physics.data.qpos[0]), wrap(float(physics.data.qpos[1]))
            xd, thd = float(physics.data.qvel[0]), float(physics.data.qvel[1])
            if abs(th) > cfg.out_th:
                ok = False
                break
            u = ctrl.pid(x, th, xd, thd)
            J += (th ** 2 + 0.1 * x ** 2 + 0.01 * u ** 2) * p.dt
            if k >= n_ss:                               # steady state: offsets and slow wobble
                J += SS_W * (th ** 2 + x ** 2) * p.dt
            physics.set_control(np.array([np.clip(u + b, -1.0, 1.0)]))
            physics.step()
            if physics.data.nefc > 0:
                ok = False
                break
        if ok:
            held += 1
            costs.append(J)
            if abs(wrap(float(physics.data.qpos[1]))) < 0.05 and abs(float(physics.data.qpos[0])) < 0.1:
                settled += 1
    return dict(gains=gains, held=held, settled=settled,
                cost=float(np.mean(costs)) if costs else float("inf"))


def swingup_eval(job: dict) -> dict:
    """Full swing-up episodes on the given env seeds with config `cfg`."""
    from cartpole.closedloop import run_controller
    from cartpole.pid import PIDController
    cfg = PIDConfig.from_dict(job["cfg"])
    sc = [run_controller(PIDController(_W["p"], cfg), s)["score"] for s in job["seeds"]]
    ttb = [s["time_to_balance"] for s in sc if s["success"]]
    return dict(params={k: job["cfg"][k] for k in SW_KEYS}, n_success=sum(s["success"] for s in sc),
                mean_ttb=float(np.mean(ttb)) if ttb else float("inf"),
                mean_max_x=float(np.mean([s["max_abs_x"] for s in sc])),
                worst_max_x=float(np.max([s["max_abs_x"] for s in sc])),
                rail_hits=sum(s["limit_hit"] for s in sc))


def bal_rank(r):
    return (-r["held"], r["cost"])


def sw_rank(r):
    return (-r["n_success"], r["worst_max_x"] > X_MARGIN, r["mean_ttb"], r["mean_max_x"])


def sample(space, rng):
    out = {}
    for k, (lo, hi, kind) in space.items():
        if isinstance(kind, float):                   # BAL_SPACE: P(0)
            out[k] = 0.0 if rng.random() < kind else float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        elif kind == "log":
            out[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else:
            out[k] = float(rng.uniform(lo, hi))
    return out


def write_csv(path, rows, keys, extra):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(keys) + list(extra))
        for r in rows:
            src = r.get("gains", r.get("params"))
            w.writerow([f"{src[k]:.6g}" for k in keys] + [r[e] for e in extra])


def load_cfg() -> dict:
    """Saved config on top of the defaults; keys PIDConfig no longer has are dropped."""
    saved = json.loads(CFG_PATH.read_text())["config"] if CFG_PATH.exists() else {}
    return PIDConfig.from_dict({**PIDConfig().to_dict(), **saved}).to_dict()


def save_cfg(cfg: dict, **meta):
    old = json.loads(CFG_PATH.read_text()) if CFG_PATH.exists() else {}
    old.update(meta)
    old["config"] = cfg
    old["tuning_seeds"] = TUNE_SEEDS
    CFG_PATH.write_text(json.dumps(old, indent=2))


# ---------------------------------------------------------------------------------------
def stage_balance(pool, args):
    rng = np.random.default_rng(1)
    t0 = time.time()
    cands = [sample(BAL_SPACE, rng) for _ in range(args.n_random)]
    rows = list(pool.imap_unordered(balance_eval, cands, chunksize=4))
    best = min(rows, key=bal_rank)
    print(f"random search: {len(rows)} candidates, best held {best['held']}/{N_BAL} cost {best['cost']:.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    # multiplicative coordinate refinement around the best candidate
    for it in range(args.refine):
        improved = False
        for k in BAL_KEYS:
            g0 = best["gains"][k]
            vals = [g0 * f for f in (0.5, 0.7, 0.85, 1.15, 1.4, 2.0)] if g0 > 0 else []
            if k.startswith("ki"):                   # also try switching the integral off / on
                vals += [0.0] if g0 > 0 else [BAL_SPACE[k][0] * f for f in (1, 3, 10, 30)]
            trial = list(pool.imap_unordered(balance_eval, [{**best["gains"], k: v} for v in vals]))
            rows += trial
            cand = min(trial, key=bal_rank)
            if bal_rank(cand) < bal_rank(best):
                best, improved = cand, True
        print(f"refine pass {it + 1}: held {best['held']}/{N_BAL} cost {best['cost']:.4f} "
              + " ".join(f"{k}={best['gains'][k]:.3g}" for k in BAL_KEYS), flush=True)
        if not improved:
            break
    # integral-gain sensitivity at the optimum (for the report)
    sens = {}
    for k in ("ki_th", "ki_x"):
        g0 = best["gains"][k]
        vals = sorted({0.0, g0 * 0.25, g0 * 0.5, g0, g0 * 2, g0 * 4} if g0 > 0 else
                      {0.0, *(BAL_SPACE[k][0] * f for f in (1, 10, 100))})
        sens[k] = [dict(value=v, **{m: r[m] for m in ("held", "settled", "cost")})
                   for v, r in zip(vals, pool.map(balance_eval, [{**best["gains"], k: v} for v in vals]))]
    write_csv(RES_DIR / "p5_pid_tuning_balance.csv", sorted(rows, key=bal_rank), BAL_KEYS,
              ("held", "settled", "cost"))
    cfg = {**load_cfg(), **best["gains"]}
    save_cfg(cfg, balance=dict(n_starts=N_BAL, seconds=BAL_S, steady_window_s=SS_S, steady_weight=SS_W,
                               held=best["held"], settled=best["settled"],
                               cost=best["cost"], n_candidates=len(rows), ki_sensitivity=sens))
    print("balance gains:", json.dumps(best["gains"]), flush=True)


def stage_swingup(pool, args):
    base = load_cfg()
    rng = np.random.default_rng(2)
    cands = [sample(SW_SPACE, rng) for _ in range(args.n_swingup)]
    cands.append({k: base[k] for k in SW_KEYS})       # the current setting
    jobs = [dict(cfg={**base, **c}, seeds=TUNE_SEEDS) for c in cands]
    t0 = time.time()
    rows = list(pool.imap_unordered(swingup_eval, jobs, chunksize=2))
    rows.sort(key=sw_rank)
    best = rows[0]
    print(f"swing-up search: {len(rows)} candidates ({time.time() - t0:.0f}s); best "
          f"{best['n_success']}/{len(TUNE_SEEDS)} ttb {best['mean_ttb']:.2f}s max|x| {best['mean_max_x']:.2f} "
          + json.dumps(best["params"]), flush=True)
    write_csv(RES_DIR / "p5_pid_tuning_swingup.csv", rows, SW_KEYS,
              ("n_success", "mean_ttb", "mean_max_x", "worst_max_x", "rail_hits"))
    save_cfg({**base, **best["params"]}, swingup=dict(
        n_candidates=len(rows), n_success_on_tuning_seeds=best["n_success"], x_margin=X_MARGIN,
        worst_max_x_tuning=best["worst_max_x"],
        mean_ttb_tuning=best["mean_ttb"]))


def eval_job(seed: int) -> dict:
    from cartpole.closedloop import run_controller
    from cartpole.pid import PIDController
    res = run_controller(PIDController(_W["p"], PIDConfig.from_dict(load_cfg())), seed)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUN_DIR / f"pid_seed{seed}.npz", t=res["t"], q=res["q"], qd=res["qd"], u=res["u"],
                        limit=res["limit"], lqr=res["lqr"], reward=res["reward"],
                        score=json.dumps(res["score"]))
    return dict(seed=seed, **res["score"])


def stage_eval(pool, args):
    from cartpole.closedloop import wilson
    rows = sorted(pool.map(eval_job, EVAL_SEEDS), key=lambda r: r["seed"])
    for r in rows:
        print(f"seed {r['seed']:>2}: success {r['success']!s:<5} ttb {r['time_to_balance']} "
              f"max|x| {r['max_abs_x']:.2f} rail {r['limit_hit']} switches {r['lqr_switches']}")
    k, n = sum(r["success"] for r in rows), len(rows)
    ttb = [r["time_to_balance"] for r in rows if r["success"]]
    lo, hi = wilson(k, n)
    summ = dict(n_runs=n, n_success=k, success_rate=k / n, wilson95=[lo, hi],
                mean_ttb_s=float(np.mean(ttb)) if ttb else None,
                median_ttb_s=float(np.median(ttb)) if ttb else None,
                rail_hits=int(sum(r["limit_hit"] for r in rows)),
                mean_max_abs_x=float(np.mean([r["max_abs_x"] for r in rows])),
                mean_ms_per_step=float(np.mean([r["ms_per_step"] for r in rows])),
                mean_switches=float(np.mean([r["lqr_switches"] for r in rows])))
    out = dict(config=json.loads(CFG_PATH.read_text()) if CFG_PATH.exists() else "defaults",
               summary=summ, runs={str(r["seed"]): r for r in rows})
    (RES_DIR / "p5_pid.json").write_text(json.dumps(out, indent=2))
    print(f"PID baseline: {k}/{n} success, Wilson [{lo:.2f}, {hi:.2f}], median ttb {summ['median_ttb_s']}, "
          f"rail hits {summ['rail_hits']}; wrote results/p5_pid.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "balance", "swingup", "eval"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-random", type=int, default=1500, help="balance random-search candidates")
    ap.add_argument("--refine", type=int, default=4, help="max coordinate-refinement passes")
    ap.add_argument("--n-swingup", type=int, default=600, help="swing-up random-search candidates")
    args = ap.parse_args()
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker) as pool:
        if args.stage in ("all", "balance"):
            stage_balance(pool, args)
        if args.stage in ("all", "swingup"):
            stage_swingup(pool, args)
        if args.stage in ("all", "eval"):
            stage_eval(pool, args)


if __name__ == "__main__":
    main()
