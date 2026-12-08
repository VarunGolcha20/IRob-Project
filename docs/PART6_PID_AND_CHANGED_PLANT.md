# Part 6 — PID baseline and the changed cart-pole

- **Code:** [cartpole/pid.py](../cartpole/pid.py) (controller), [scripts/p5_pid.py](../scripts/p5_pid.py) (tuning and evaluation), [scripts/p6_adapt.py](../scripts/p6_adapt.py) (changed-plant experiment), `modify_plant` in [cartpole/params.py](../cartpole/params.py).
- **Run:**
  - `python scripts/p5_pid.py` tunes the PID baseline and evaluates it on the standard cart-pole.
  - `python scripts/p6_adapt.py --stage check|collect|train|eval|report` runs the changed-plant experiment.
- **Outputs:** `results/p5_pid*.{json,csv,log}`, `results/p6_*.{json,log}`, `weights/p6_*/`, `data/p6_*/`, `figures/p6_adapt.*`.
- **Tests:** `pytest -q tests/test_pid.py`.
- **Status:** final. Every number below comes from the results files named under each table.
- **Demo:** `python scripts/demo.py --part swingup --plant long3 --model delan --table --seed 0 --video out.mp4` renders the ×3-pole swing-up with the re-learned DeLaN (`figures/p6_long3_delan_seed0.mp4`, identical to the evaluated episode: balanced at 4.48 s, max |x| 1.51 m).

## 1. Summary

| | standard cart-pole | pole ×2 longer | pole ×3 longer |
|---|---|---|---|
| PID, gains frozen | 20/20, 1.56 s | **0/20** | **0/20** |
| MPPI + exact equations of the *standard* plant | 20/20, 1.66 s | **0/20** | **0/20** |
| MPPI + exact equations of the *changed* plant | — | 20/20, 2.40 s | 20/20, 4.35 s |
| MPPI + DeLaN re-learned from 20 random episodes | — | **20/20, 2.32 s** | **20/20, 4.40 s** |
| MPPI + MLP re-learned from the same data | — | 0/20 | 9/20, 6.82 s |

Entries are swing-up successes in MuJoCo (balanced for 2 s within 10 s, rail never hit) and the median time to balance.

- **On the standard cart-pole a tuned PID is as good as any model-based controller.** Swing-up is a solved task for a hand-tuned controller. The point of a learned model is not to beat it there.
- **When the cart-pole changes, the frozen gains fail, and so does a model with the old physics.** A DeLaN re-learned from 200 s of random pushing on the new plant restores control, as well as knowing the new plant's exact equations does.
- **The physics structure is what makes the re-learned model work.** An MLP of the same size, trained on the same data with the same budget, mostly fails: 0/20 and 9/20.
- **The fair way to state it:** the PID could be re-tuned for the new plant too. Tuning it for the standard plant took up to ~237 h of simulated trial and error on the plant itself (§2.3). DeLaN needed 200 s of data that any random input produces.

## 2. The PID baseline

### 2.1 Controller

A PID loop alone cannot swing the pole up: from hanging the angle error is about π, a linear law saturates, and the cart drives into the rail. The baseline is therefore the standard two-mode controller.

1. **Swing-up: energy pumping without any physical parameter.** The energy-pumping law of Åström & Furuta (2000) normally needs J and m_p·l to compute the pole energy. Here the energy is replaced by a kinematic proxy:
   - A = the largest swing angle from hanging in the current half-swing (reset at each turning point).
   - d = (1 + cos A)/2, the normalised energy deficit (1 hanging at rest, 0 upright).
   - u = clip(−k_E (d − d_ref) tanh(θ̇ cos θ / w) − k_cx x − k_cv ẋ, −1, 1).

   Pushing against θ̇ cos θ adds pole energy, so the controller pumps while d > d_ref and brakes after an overshoot.
2. **Balance: two PID loops**, entered in the same catch box as MPPI's LQR hand-over (|θ| < 0.3 rad, |θ̇| < 2 rad/s, |x| < 1.6 m; leaves at |θ| > 0.6 or |θ̇| > 4):

   u = K_p,θ θ + K_i,θ ∫θ + K_d,θ θ̇ + K_p,x x + K_i,x ∫x + K_d,x ẋ

   - All gains are positive. The cart loop has the "wrong-looking" sign because the cart-pole is non-minimum phase in x: to bring the cart back to the centre it first moves away, so that the pole leans towards the centre.
   - Derivative terms act on measured rates (no derivative kick).
   - Integrals use conditional integration plus a clamp, and reset on entering balance mode (anti-windup).

The controller uses **no model and no physical parameter**, only the measured state and the control period. It gets no knowledge the learned models are not given.

### 2.2 Tuning

Everything was tuned in MuJoCo, on starts and seeds disjoint from evaluation (env seeds 0–19).

**Balance gains.** Random search over the six gains (1 500 candidates), then coordinate refinement (1 649 candidates in all).
- Each candidate ran 8 s in balance mode from 60 fixed starts inside the catch box.
- **Half of the starts carry a constant actuator bias** b ∈ [−0.1, 0.1]. A PD loop leaves the cart offset by −b/K_p,x there, and only the integral removes it, so K_i is tuned against a real need.
- Rank: starts held, then the cost ∫₀⁸ (θ² + 0.1 x² + 0.01 u²) dt + 10 ∫₅⁸ (θ² + x²) dt. The second term is the steady state, which is what the integral gains act on.

**Swing-up gains** (k_E, d_ref, k_cx, k_cv, w): random search, 601 candidates, with the balance gains frozen, on full episodes with env seeds 100–109 (the seeds used to tune MPPI). Rank: successes, then rail margin (worst max |x| ≤ 1.4 m), then time to balance.

**Final gains:**

| loop | K_p | K_i | K_d |
|---|---|---|---|
| pole angle θ | 13.34 | 0.172 | 3.15 |
| cart position x | 2.31 | 0.036 | 1.85 |

Swing-up: k_E = 6.93, d_ref = 0.091, k_cx = 0.032, k_cv = 2.14, w = 0.027 rad/s. Held 54/60 starts, all 54 settled.

**Integral gains matter.** Cost at the optimum as each K_i is varied, the other gains fixed (all variants hold 54/60):

| K_i,θ | 0 | 0.043 | 0.086 | **0.172** | 0.343 | 0.686 |
|---|---|---|---|---|---|---|
| cost | 0.0998 | 0.0994 | 0.0991 | **0.0991** | 0.1009 | 0.1120 |

| K_i,x | 0 | 0.009 | 0.018 | **0.036** | 0.073 | 0.145 |
|---|---|---|---|---|---|---|
| cost | 0.1024 | 0.1009 | 0.0999 | **0.0991** | 0.1011 | 0.1135 |

*Source: `results/p5_pid_config.json`, `results/p5_pid_tuning_*.csv`.*

### 2.3 Result on the standard cart-pole

MuJoCo, env seeds 0–19, scored exactly like the MPPI runs.

| controller | success | median time to balance | mean max \|x\| (rail 1.8 m) | compute per step |
|---|---|---|---|---|
| **PID baseline** | 20/20 [0.84, 1.00] | 1.56 s | 1.31 m | 0.001 ms |
| MPPI + exact equations | 20/20 | 1.66 s | 0.74 m | 10 ms |
| MPPI + DeLaN B20 | 20/20 | 1.66 s | 0.74 m | 355 ms |
| MPPI + MLP B20 | 20/20 | 1.66 s | 0.74 m | 167 ms |

- The tuned PID swings up 0.1 s faster than MPPI and costs almost nothing to run, but it uses much more of the track.
- **Plant interaction needed:**
  - PID tuning: up to 1 649 × 60 × 8 s + 601 × 10 × 10 s ≈ 851 600 s ≈ **237 h**. Balance episodes that fall end early, so this is an upper bound.
  - DeLaN: **200–500 s** of logged data.

*Source: `results/p5_pid.json`, `results/p5_closed_loop.json`.*

## 3. The changed cart-pole

### 3.1 Set-up

**Plants.** `modify_plant` scales the hinge-to-pole-COM distance and the pole's inertia about its COM by the length factor squared, i.e. a uniformly longer rod. Mass, cart and motor are unchanged. This changes dynamics only: the drawn pole geom is unchanged, so it cannot touch the floor.

| plant | l [m] | J [kg m²] |
|---|---|---|
| standard | 0.500 | 0.0344 |
| pole ×2 | 1.000 | 0.1377 |
| pole ×3 | 1.500 | 0.3098 |

**Controllers.** All five run on the changed plant with **frozen settings**:
- PID gains from §2;
- the MPPI configuration from Phase 5 (`results/p5_mppi_config.json`).

Only the model inside MPPI differs. MPPI's LQR hand-over gain is computed from each model's own linearisation, so a re-learned model also yields re-computed feedback gains.

**Data.** Regime A only: 20 training and 5 validation episodes of uniform random pushing, recorded on the changed plant.
- Random pushing needs no controller, so the learned models receive no knowledge of the new plant beyond the data.
- Regime B data would need swing-up and balancing collectors built from the new plant's true parameters, which is exactly the knowledge the experiment withholds.
- As intended, the data stays near hanging: the pole never gets more than 1.04 rad (×2) or 1.10 rad (×3) from straight down. So the models must extrapolate to upright.

**Training.** The Phase 3 recipe: 30 000 Adam steps, DeLaN with λ_inv = 1, seeds 0–2. The seed with the lowest **validation** loss is used.

| plant | DeLaN best val. loss (seed) | MLP best val. loss (seed) |
|---|---|---|
| pole ×2 | 3.8×10⁻⁷ (s1) | 1.7×10⁻⁶ (s0) |
| pole ×3 | 1.8×10⁻⁷ (s2) | 2.0×10⁻⁶ (s2) |

*Source: `results/p6_data.json`, `results/p6_training.json`.*

### 3.2 Results

MuJoCo, env seeds 0–19 for every controller. Wilson 95 % intervals in brackets. "Ever balanced" counts episodes that reached the balance criterion (held 2 s) at some point, whether or not the rail was hit.

| controller | pole ×2 | pole ×3 |
|---|---|---|
| PID, frozen gains | 0/20 [0.00, 0.16]; ever balanced 0; rail hit 20/20 | 0/20 [0.00, 0.16]; ever balanced 0; rail hit 20/20 |
| PID balance loop alone (60 near-upright starts, 8 s) | held 30/60 | held **0/60** |
| MPPI + standard-plant equations | 0/20 [0.00, 0.16]; ever balanced 0 | 0/20 [0.00, 0.16]; ever balanced 0 |
| MPPI + exact changed-plant equations | 20/20 [0.84, 1.00], 2.40 s | 20/20 [0.84, 1.00], 4.35 s |
| **MPPI + re-learned DeLaN** | **20/20 [0.84, 1.00], 2.32 s, no rail hit** | **20/20 [0.84, 1.00], 4.40 s, no rail hit** |
| MPPI + re-learned MLP | 0/20 [0.00, 0.16]; ever balanced 8/20; rail hit 20/20 | 9/20 [0.26, 0.66], 6.82 s; ever balanced 17/20; rail hit 11/20 |

Mean max |x| (rail at 1.8 m): DeLaN 1.49 / 1.50 m, exact new equations 1.32 / 1.50 m, MLP 1.84 / 1.74 m (×2 / ×3).

*Source: `results/p6_adapt.json`; episode files in `results/p6_runs/` (not tracked). Figure: `figures/p6_adapt.*`.*

**Reading the table:**
- **The frozen Kp, Ki, Kd no longer stabilise the plant.** With the balance loop alone, started near upright, they hold 30/60 starts on the ×2 pole and none on the ×3 pole. The full controller fails every episode and hits the rail every time.
- **The old physics fails in the same way.** MPPI with the standard plant's exact equations (the model-based analogue of frozen gains) also fails every episode. So the improvement is not "MPPI vs PID": it is the model being re-learned.
- **Re-learned DeLaN matches perfect knowledge.** From 200 s of random pushing that never lifts the pole above horizontal, DeLaN gives 20/20 swing-ups on both plants. Its times to balance are within 0.1 s of the exact new equations.
- **The re-learned MLP mostly fails, and the way it fails is informative.** It often gets the pole up (ever balanced 8/20 and 17/20), but late (6.8 s against 4.4 s for DeLaN on ×3) and with the cart drifting into the rail. That fits what Phase 4 found on the standard plant: the MLP is accurate near its data and degrades away from it, here near upright, which the random-pushing data never reaches. DeLaN's M(θ) and V(θ), fitted near hanging, extend to upright through the Euler–Lagrange structure.
- **The MLP did better on the ×3 pole than on the ×2 pole.** This was not investigated. Each learned row uses one trained model (the best validation seed of three), so seed-to-seed spread of the closed loop is not measured.

### 3.3 DeLaN in the planner: full network vs lookup table

MPPI with the full DeLaN costs about 1 s of compute per planning step on the evaluation machine. DeLaN's networks see only θ, though, so the trained model is 7 scalar functions of θ: M₁₁, M₁₂, M₂₂, their θ-derivatives, and V′.

The DeLaN rows above therefore plan through `ThetaTable`, taken unchanged from PR #2 (`cartpole/mppi_np.py`, with its numpy backend `cartpole/npdyn.py`). It evaluates the **trained** networks once on 8 192 angles and interpolates linearly; the learned damping is used as is, and the LQR gain is still computed from the network itself. Nothing is re-learned and no true parameter is used.

| check | result |
|---|---|
| acceleration error vs. the network, 20 000 random states, both plants | ≤ 4.2×10⁻⁷ of the acceleration's spread |
| planning time per MPPI step | 18 ms (full network ≈ 1 330 ms) |
| closed loop: full network vs table, same seeds | **identical success and time to balance on 28/28 seeds** (all 20 for ×2, 8 for ×3) |

The full-network runs were stopped after those 28 seeds to save time. This speed-up is only possible because of DeLaN's structure; the MLP takes all six inputs and cannot be tabulated. PR #2's `FastMLP` was also tried: it is exact, but slower than torch in float64 (3.1 s vs. ~0.6 s per step), so the MLP plans with its torch model.

## 4. Limits

- **The PID swing-up was tuned for speed, which makes it brittle.** On the standard plant it lands the pole exactly in the catch box. Halving the pole or cart mass already makes the full swing-up miss, while the balance PID still holds 60/60 starts (probe in the session log, not a results file). The changed plants in §3 were therefore chosen where **the balance loop itself** fails, so the conclusion does not rest on the brittle swing-up.
- **Re-tuning the PID** for each new plant would very likely restore it. The comparison is "frozen gains vs. re-learned model", and its cost side is the plant interaction in §2.3.
- **Only one kind of change** (a longer pole) and two sizes were tested, in simulation. Other changes (cart mass, motor strength) were only probed.
- **One trained model per learned row** (the best validation seed of three). The closed-loop spread across training seeds is not measured, which matters most for the MLP (§3.2).
