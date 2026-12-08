"""Phase 6: a changed cart-pole. Frozen PID gains vs. a model re-learned from a little data.

Question: the PID baseline (cartpole/pid.py, gains frozen from results/p5_pid_config.json) was
tuned on the standard cart-pole. If the cart-pole changes, do the same Kp, Ki, Kd still work, and
does re-learning the model (M(th), V(th), D) from a few episodes of data restore control?

Plants (cartpole.params.modify_plant): "long2", "long3" = pole COM distance x2 / x3 and pole
inertia about its COM x4 / x9 (a uniformly longer rod); mass, cart and motor unchanged.

Controllers, every one evaluated in MuJoCo on the changed plant, env seeds 0-19:
    pid     PID baseline, gains frozen (tuned on the standard plant)
    stale   MPPI + exact equations of the STANDARD plant (the model-based analogue of frozen gains)
    true    MPPI + exact equations of the CHANGED plant (what perfect identification would give)
    delan   MPPI + DeLaN trained on the changed plant's data
    mlp     MPPI + MLP trained on the same data
    delan_table  the same trained DeLaN, planned through PR #2's ThetaTable
            (cartpole/mppi_np.py, a lookup table of the network's own M, dM, dV in theta;
            ~1e-7 relative error, ~70x faster); LQR gain still from the network. This is what the
            report shows for DeLaN; `delan` (full network in the planner) is the slow reference,
            and the report checks the two agree seed by seed wherever both were run
The MPPI configuration is frozen too (results/p5_mppi_config.json); only the model changes.
Its LQR hand-over gain comes from each model's own linearisation, so a re-learned model also
gives re-computed feedback gains.

Data: regime A only (N = 20 random-forcing episodes + 5 for validation), collected on the
changed plant. Random pushing needs no controller, so the learned models get no knowledge of
the new plant beyond the data. Training: the Phase 3 recipe (30 000 Adam steps, DeLaN with
lam_inv = 1), seeds 0-2, best seed by VALIDATION loss.

Stages (all resumable):
    check     pid, stale, true on --seeds (feasibility: `true` must succeed, or the plant is
              too hard for the frozen MPPI and the comparison means nothing)
    collect   data/p6_<plant>/R_train.npz, R_val.npz
    train     weights/p6_<plant>/*.pt, results/p6_training.json
    eval      results/p6_runs/<plant>/<controller>_seed<s>.npz
    report    results/p6_adapt.json, figures/p6_adapt.*
Usage: python scripts/p6_adapt.py --stage check|collect|train|eval|report [--plants long2,long3]
       [--models pid,stale,true,delan,mlp] [--seeds 0-19] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cartpole.plotting import DATA_DIR, RES_DIR, WEIGHT_DIR  # noqa: E402

PLANTS = {"long2": dict(pole_l=2.0), "long3": dict(pole_l=3.0)}
SPLITS = {"R_train": range(0, 20), "R_val": range(100, 105)}
TRAIN_SEEDS = (0, 1, 2)
RUN_DIR = RES_DIR / "p6_runs"
TRAIN_JSON = RES_DIR / "p6_training.json"
MODELS = ("pid", "stale", "true", "delan", "mlp", "delan_table")
# what the report shows, in order; DeLaN is reported through its lookup-table runs (complete on every
# seed), and the full-network runs, where present, must match them seed by seed
REPORT_MODELS = ("pid", "stale", "true", "delan_table", "mlp")
SLOW_FIRST = {"delan": 0, "mlp": 1, "true": 2, "delan_table": 3, "stale": 4, "pid": 5}


class TorchView:
    """Lets master's torch MPPI plan with a numpy model from PR #2 (cartpole/mppi_np.py)."""

    def __init__(self, fast):
        self.fast = fast

    def qdd(self, q, qd, tau):
        import torch
        return torch.from_numpy(self.fast.qdd(q.numpy(), qd.numpy(), tau.numpy()))


def parse_seeds(s: str):
    if "-" in s and "," not in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def data_dir(plant):
    return DATA_DIR / f"p6_{plant}"


def weight_dir(plant):
    return WEIGHT_DIR / f"p6_{plant}"


def plant_params(plant):
    from cartpole.params import load_params, make_env
    return load_params(make_env(0, plant=PLANTS[plant]).physics)


# ---------------------------------------------------------------------------------------
# collect
def split_stats_basic(eps):
    from cartpole.data import flatten
    d = flatten(eps)
    phi = np.arctan2(np.sin(d["q"][:, 1] - np.pi), np.cos(d["q"][:, 1] - np.pi))
    return dict(n_episodes=len(eps), n_rows=int(len(phi)), n_rows_limit_free=int((~d["limit_active"]).sum()),
                max_abs_phi_from_hanging=float(np.abs(phi).max()), max_abs_thd=float(np.abs(d["qd"][:, 1]).max()),
                max_cos_theta=float(np.cos(d["q"][:, 1]).max()))


def stage_collect(args):
    from cartpole.data import random_policy, run_episode, save_episodes
    from cartpole.params import make_env
    out = {}
    for plant in args.plants:
        for split, seeds in SPLITS.items():
            path = data_dir(plant) / f"{split}.npz"
            eps = [run_episode(make_env(s, plant=PLANTS[plant]), random_policy(s)) for s in seeds]
            save_episodes(path, eps, dict(pool="random", seeds=list(seeds), plant=json.dumps(PLANTS[plant])))
            out[f"{plant}/{split}"] = st = split_stats_basic(eps)
            print(f"{plant} {split}: {len(eps)} episodes, {st['n_rows_limit_free']} rail-free rows, "
                  f"max |phi| from hanging {st['max_abs_phi_from_hanging']:.2f} rad", flush=True)
    (RES_DIR / "p6_data.json").write_text(json.dumps(out, indent=2))


# ---------------------------------------------------------------------------------------
# train
def train_job(job):
    import torch
    from cartpole.train import train_one
    torch.set_num_threads(1)
    cfg = dict(kind=job["kind"], regime="A", N=20, seed=job["seed"], lam_inv=1.0 if job["kind"] == "delan" else 0.0,
               data_dir=str(data_dir(job["plant"])), threads=1)
    summ_path = weight_dir(job["plant"]) / f"{job['kind']}_s{job['seed']}.json"
    if summ_path.exists():
        return json.loads(summ_path.read_text())
    s = train_one(cfg, out_dir=weight_dir(job["plant"]))
    s = dict(plant=job["plant"], kind=job["kind"], seed=job["seed"], name=s["name"], best_val=s["best_val"],
             best_step=s["best_step"], stopped_step=s["stopped_step"], n_train=s["n_train"], n_val=s["n_val"],
             time_s=s["time_s"], path=str(weight_dir(job["plant"]) / f"{s['name']}.pt"))
    summ_path.write_text(json.dumps(s, indent=2))
    return s


def stage_train(args):
    jobs = [dict(plant=pl, kind=k, seed=s) for k in ("delan", "mlp") for pl in args.plants for s in TRAIN_SEEDS]
    t0 = time.time()
    runs = json.loads(TRAIN_JSON.read_text())["runs"] if TRAIN_JSON.exists() else []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for r in pool.imap_unordered(train_job, jobs):
            print(f"{r['plant']} {r['name']:<22} best val {r['best_val']:.3e} at {r['best_step']} "
                  f"(stopped {r['stopped_step']}, {r['time_s'] / 60:.0f} min)  [{time.time() - t0:.0f}s]", flush=True)
            runs = [x for x in runs if not (x["plant"] == r["plant"] and x["name"] == r["name"])] + [r]
            TRAIN_JSON.write_text(json.dumps(dict(runs=runs), indent=2))


def best_path(plant, kind):
    runs = [r for r in json.loads(TRAIN_JSON.read_text())["runs"] if r["plant"] == plant and r["kind"] == kind]
    return min(runs, key=lambda r: r["best_val"])["path"]


# ---------------------------------------------------------------------------------------
# closed-loop episodes
def episode_job(job):
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    from cartpole.analytical import AnalyticalModel
    from cartpole.closedloop import run_controller
    from cartpole.loading import get_params, load_any
    from cartpole.mppi import MPPIConfig, MPPIController
    from cartpole.pid import PIDConfig, PIDController

    plant, name, seed = job["plant"], job["model"], job["seed"]
    path = RUN_DIR / plant / f"{name}_seed{seed}.npz"
    if path.exists():
        return dict(plant=plant, model=name, seed=seed, **json.loads(str(np.load(path)["score"])))
    p_nom = get_params()
    if name == "pid":
        ctrl = PIDController(p_nom, PIDConfig.from_dict(job["pid_cfg"]))
    else:
        p_ctrl = p_nom
        if name == "stale":
            model = load_any("analytical")
        elif name == "true":
            p_ctrl = plant_params(plant)
            model = AnalyticalModel(p_ctrl)
        else:
            model = load_any(best_path(plant, name.replace("_table", "")))
        ctrl = MPPIController(model, p_ctrl, MPPIConfig.from_dict(job["mppi_cfg"]), seed)
        if name == "delan_table":                     # LQR gain above came from the network itself
            from cartpole import mppi_np, npdyn
            ctrl.model = TorchView(mppi_np.planning_model(npdyn.load_model(best_path(plant, "delan")), np.float64))
        if ctrl.K_lqr is None:
            print(f"  note: {plant}/{name}: model's upright linearisation gave no stabilising LQR gain", flush=True)
    res = run_controller(ctrl, seed, plant=PLANTS[plant])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t=res["t"], q=res["q"], qd=res["qd"], u=res["u"], limit=res["limit"],
                        lqr=res["lqr"], reward=res["reward"], score=json.dumps(res["score"]))
    return dict(plant=plant, model=name, seed=seed, **res["score"])


def stage_episodes(args, models):
    pid_cfg = json.loads((RES_DIR / "p5_pid_config.json").read_text())["config"]
    mppi_cfg = json.loads((RES_DIR / "p5_mppi_config.json").read_text())["config"]
    jobs = [dict(plant=pl, model=m, seed=s, pid_cfg=pid_cfg, mppi_cfg=mppi_cfg)
            for pl in args.plants for m in models for s in args.seeds]
    jobs.sort(key=lambda j: SLOW_FIRST[j["model"]])
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(episode_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r['plant']} {r['model']:<6} seed {r['seed']:>2}: success {r['success']!s:<5} "
                  f"ttb {r['time_to_balance']} rail {r['limit_hit']} max|x| {r['max_abs_x']:.2f} "
                  f"{r['ms_per_step']:.0f} ms/step  ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------------------
# balance-only test of the frozen PID gains (no swing-up): do Kp, Ki, Kd stabilise this plant?
def pid_balance_only(plant, n=60, seconds=8.0):
    from cartpole.params import make_env
    from cartpole.pid import PIDConfig, PIDController, wrap
    cfg = PIDConfig.from_dict(json.loads((RES_DIR / "p5_pid_config.json").read_text())["config"])
    ph = make_env(0, plant=PLANTS.get(plant)).physics
    rng = np.random.default_rng(7)
    held = 0
    for _ in range(n):
        c = PIDController(type("P", (), {"dt": 0.01})(), cfg)
        c.balance = True
        with ph.reset_context():
            ph.data.qpos[:] = [rng.uniform(-0.5, 0.5), rng.uniform(-0.15, 0.15)]
            ph.data.qvel[:] = [rng.uniform(-0.5, 0.5), rng.uniform(-1, 1)]
        ok = True
        for _ in range(int(seconds / 0.01)):
            th = wrap(float(ph.data.qpos[1]))
            if abs(th) > cfg.out_th or ph.data.nefc > 0:
                ok = False
                break
            ph.set_control(np.array([c.pid(float(ph.data.qpos[0]), th, float(ph.data.qvel[0]), float(ph.data.qvel[1]))]))
            ph.step()
        held += ok
    return held, n


# ---------------------------------------------------------------------------------------
def stage_report(args):
    from cartpole.closedloop import wilson
    from cartpole.plotting import MODEL_COLORS, savefig, setup_style
    out = dict(plants={}, summary={})
    for plant in args.plants:
        pp = plant_params(plant)
        held, n = pid_balance_only(plant)
        out["plants"][plant] = dict(change=PLANTS[plant], l=pp.l, J=pp.J, mpl=pp.mpl, M_tot=pp.M_tot,
                                    pid_balance_only_held=[held, n])
        print(f"\n{plant} {PLANTS[plant]}: l = {pp.l:.3f} m, J = {pp.J:.4f} kg m^2; "
              f"frozen PID balance-only held {held}/{n}")
        full, table = {}, {}
        for f in (RUN_DIR / plant).glob("delan_seed*.npz"):
            full[int(f.stem.rsplit("seed", 1)[1])] = json.loads(str(np.load(f)["score"]))
        for f in (RUN_DIR / plant).glob("delan_table_seed*.npz"):
            table[int(f.stem.rsplit("seed", 1)[1])] = json.loads(str(np.load(f)["score"]))
        both = sorted(set(full) & set(table))
        same = [s for s in both if (full[s]["success"], full[s]["time_to_balance"])
                == (table[s]["success"], table[s]["time_to_balance"])]
        out["plants"][plant]["delan_full_vs_table"] = dict(seeds_compared=both, identical=len(same))
        print(f"  DeLaN full network vs lookup table: identical outcome and time to balance on "
              f"{len(same)}/{len(both)} seeds compared")
        for m in REPORT_MODELS:
            files = sorted((RUN_DIR / plant).glob(f"{m}_seed*.npz"))
            if not files:
                continue
            sc = [json.loads(str(np.load(f)["score"])) for f in files]
            k, nr = sum(s["success"] for s in sc), len(sc)
            ttb = [s["time_to_balance"] for s in sc if s["success"]]
            lo, hi = wilson(k, nr)
            out["summary"][f"{plant}/{m}"] = d = dict(
                n_runs=nr, n_success=k, wilson95=[lo, hi], median_ttb_s=float(np.median(ttb)) if ttb else None,
                rail_hits=int(sum(s["limit_hit"] for s in sc)),
                ever_balanced=int(sum(s["time_to_balance"] is not None for s in sc)),
                mean_ms_per_step=float(np.mean([s["ms_per_step"] for s in sc])))
            print(f"  {m:<6} {k:>2}/{nr:<2} success  Wilson [{lo:.2f}, {hi:.2f}]  median ttb {d['median_ttb_s']}  "
                  f"rail hits {d['rail_hits']}")
    if TRAIN_JSON.exists():
        out["training"] = json.loads(TRAIN_JSON.read_text())["runs"]
    (RES_DIR / "p6_adapt.json").write_text(json.dumps(out, indent=2))
    print("wrote results/p6_adapt.json")

    setup_style()
    import matplotlib.pyplot as plt
    colors = dict(pid=MODEL_COLORS["pid"], stale="#999999", true=MODEL_COLORS["analytical"],
                  delan=MODEL_COLORS["delan"], mlp=MODEL_COLORS["mlp"], delan_table=MODEL_COLORS["delan"])
    labels = dict(pid="PID, frozen gains", stale="MPPI + old equations", true="MPPI + exact new equations",
                  delan="MPPI + DeLaN (re-learned)", mlp="MPPI + MLP (re-learned)",
                  delan_table="MPPI + DeLaN (re-learned)")
    fig, axes = plt.subplots(1, len(args.plants), figsize=(5.5 * len(args.plants), 4.6), squeeze=False)
    for ax, plant in zip(axes[0], args.plants):
        ms = [m for m in REPORT_MODELS if f"{plant}/{m}" in out["summary"]]
        for i, m in enumerate(ms):
            d = out["summary"][f"{plant}/{m}"]
            r = d["n_success"] / d["n_runs"]
            ax.bar(i, r, color=colors[m], yerr=[[r - d["wilson95"][0]], [d["wilson95"][1] - r]], capsize=5)
            ax.text(i, min(d["wilson95"][1] + 0.03, 1.04), f"{d['n_success']}/{d['n_runs']}", ha="center")
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([labels[m] for m in ms], rotation=25, ha="right")
        ax.set(ylim=(0, 1.12), title=f"pole length x{PLANTS[plant]['pole_l']:g}",
               ylabel="swing-up success (Wilson 95 %)")
    fig.tight_layout()
    savefig(fig, "p6_adapt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["check", "collect", "train", "eval", "report"])
    ap.add_argument("--plants", default="long2,long3")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.plants = args.plants.split(",")
    args.seeds = parse_seeds(args.seeds)
    if args.stage == "check":
        stage_episodes(args, ["pid", "stale", "true"])
    elif args.stage == "collect":
        stage_collect(args)
    elif args.stage == "train":
        stage_train(args)
    elif args.stage == "eval":
        stage_episodes(args, args.models.split(","))
    else:
        stage_report(args)


if __name__ == "__main__":
    main()
