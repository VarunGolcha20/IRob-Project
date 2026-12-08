# Gold Guide — Deep Lagrangian Networks vs. a Black-Box MLP for Cart-Pole Swing-Up

*A single, math-first reference for the whole project: physics, data, the baselines, DeLaN, every loss and its gradient, training, evaluation, control and results. Written to be read top to bottom, or used to explain any one part to someone else.*

As of 2026-12-08. Sources: every branch of this repository (§1.3), the `docs/PART*.md` notes, the code, and the files in `results/`. Every number in this guide comes from a results file or log, which is named next to it. The gradient formulas in §8 were also checked numerically against finite differences (relative error ≤ 10⁻⁸).

**Figures.** The diagrams in `figures/guide/` are drawn by [scripts/guide_figures.py](scripts/guide_figures.py) (`python3 scripts/guide_figures.py`, standard library only). The physics curves in them are computed from the project's parameters. Result plots are the project's own, from `figures/`.

---

## Contents

0. [The story in one page](#0-the-story-in-one-page)
1. [Project map: phases, files, branches](#1-project-map-phases-files-branches)
2. [Physics: the analytical Euler–Lagrange model](#2-physics-the-analytical-eulerlagrange-model)
3. [Time integration: RK4 and its energy floor](#3-time-integration-rk4-and-its-energy-floor)
4. [Data generation](#4-data-generation)
5. [Baseline 1: the analytical models](#5-baseline-1-the-analytical-models)
6. [Baseline 2: the black-box MLP](#6-baseline-2-the-black-box-mlp)
7. [The structured model: Deep Lagrangian Network (DeLaN)](#7-the-structured-model-deep-lagrangian-network-delan)
8. [Losses and their derivatives, step by step](#8-losses-and-their-derivatives-step-by-step)
9. [Optimisation and the training protocol](#9-optimisation-and-the-training-protocol)
10. [Reading physics out of a trained DeLaN](#10-reading-physics-out-of-a-trained-delan)
11. [Open-loop evaluation: metric definitions and results](#11-open-loop-evaluation-metric-definitions-and-results)
12. [Closed-loop control: MPPI, LQR and the PID baseline](#12-closed-loop-control-mppi-lqr-and-the-pid-baseline) — includes [Baseline 3: the PID controller (§12.10)](#1210-baseline-3-the-model-free-pid-controller)
13. [Phase 6: a changed plant](#13-phase-6-a-changed-plant)
14. [Known issues, in one table](#14-known-issues-in-one-table)
15. [Explaining it to someone: talking points and likely questions](#15-explaining-it-to-someone-talking-points-and-likely-questions)
16. [Appendix: file map and commands](#16-appendix-file-map-and-commands)

---

## 0. The story in one page

**System.** The dm_control `cartpole/swingup` task: a cart on a 1-D rail with a pole on an unactuated hinge. The only input is a horizontal force $10u$ N on the cart, with $u\in[-1,1]$. The pole starts hanging and must be swung up and balanced.

**Question.** If we learn the dynamics $\ddot q = f(q,\dot q,\tau)$ from data, does building **Lagrangian mechanics into the network** (DeLaN) help, compared with a **black-box MLP** of the same size and with the **exact analytical model**?

**The three models.**

| model | what it knows | what it learns |
|---|---|---|
| Analytical (oracle) | everything: $M(\theta)$, $C$, $g$, $D$ derived by hand, parameters read from MuJoCo | nothing |
| MLP (black box) | nothing about physics | $f:(x,\sin\theta,\cos\theta,\dot x,\dot\theta,\tau_x)\mapsto(\ddot x,\ddot\theta)$ |
| DeLaN | the *form* of the Euler–Lagrange equations, $M\succ0$, translation symmetry | two small networks: $M(\theta)$ through a Cholesky factor, and $V(\theta)$; plus a damping vector |

**The baselines.** DeLaN is compared against two kinds of baseline. Model baselines are judged on prediction, and also drive the same MPPI controller. The controller baseline replaces MPPI and its model altogether.

| baseline | kind | compared on | section |
|---|---|---|---|
| Analytical (exact), thin rod, +1 % parameters | model, hand-derived | prediction and closed loop | §5 |
| MLP | model, learned black box | prediction and closed loop | §6 |
| PID (energy-pump swing-up + two PID loops) | **controller**, model-free: no model, no physical parameters | closed loop only (Phases 5 and 6) | §12.10 |

The PID answers a different question from the model baselines. It asks whether a learned model is needed at all, compared with a classical controller tuned on the plant. On the standard plant it isn't: the PID swings up 20/20, as MPPI does. When the plant changes, the frozen PID fails 0/20, while a re-learned DeLaN restores control (§13).

**How they are compared.**
1. One-step acceleration error, per region of state space.
2. Open-loop rollout error at 0.5, 1 and 2 s.
3. Energy drift over 10 s of unforced, undamped motion.
4. Data efficiency with 1, 5 and 20 training episodes.
5. Extrapolation to the upright region, which random data never reaches.
6. Closed loop: the *same* MPPI swing-up controller run with each model as its internal predictor.

**Headline results.**
- DeLaN's validation loss is 16–140× below the MLP's in every configuration (§9.6).
- DeLaN's one-step error is 3–54× lower in every region (§11.6).
- DeLaN's energy drift is 21–2800× lower (§11.6).
- A DeLaN trained only on hanging-pole data recovers $m_c+m_p$, $m_pl$ and $J$ to $10^{-4}$, and two independent estimates of $m_pl$ agree to $10^{-4}$ (§10).
- In closed loop every model swings the pole up 20/20 under the planned criterion (§12.9). Under a stricter "still balanced at the end" criterion, DeLaN-A20 holds 20/20 and MLP-A20 holds 8/20. Both were trained only on random (hanging) data. The Wilson intervals do not overlap.
- On a changed plant, with the pole 2× and 3× longer, frozen PID gains and MPPI with the old equations both fail 0/20. MPPI with a DeLaN re-learned from 200 s of random data succeeds 20/20 on both plants. An MLP re-learned from the same data manages 0/20 and 9/20 (§13).

**Why DeLaN wins.** One identity carries most of the result. For *any* learned $M(q)$ and $V(q)$, the DeLaN form gives $\dot q^\top(\dot M - 2C)\dot q = 0$, hence $\dot H = \dot q^\top(\tau - D\dot q)$. So the structure, not the training, guarantees energy consistency. On top of that, $\ddot q$ is exactly quadratic in $\dot q$ and affine in $\tau$, so the learning problem reduces to a few functions of the single variable $\theta$.

---

## 0.1 Notation

| symbol | meaning | value / unit |
|---|---|---|
| $q=(x,\theta)^\top$ | generalized coordinates: cart position, pole angle | m, rad |
| $\theta=0$ / $\theta=\pi$ | upright / hanging | — |
| $\dot q,\ \ddot q$ | velocities, accelerations | — |
| $s=(x,\theta,\dot x,\dot\theta)$ | state | — |
| $u\in[-1,1]$ | action | — |
| $\tau=(\tau_x,\tau_\theta)=(10u,0)$ | generalized force | N, N m |
| $m_c,\ m_p$ | cart mass, pole mass | 1.0 kg, 0.1 kg |
| $l$ | hinge → pole centre of mass | 0.5 m |
| $I_c$ | pole inertia about its COM (capsule) | 0.0094246 kg m² |
| $J=I_c+m_pl^2$ | pole inertia about the hinge | 0.0344246 kg m² |
| $M_t=m_c+m_p$ | total mass | 1.1 kg |
| $a=m_pl$ | coupling constant | 0.05 kg m |
| $g$ | gravity (scalar) | 9.81 m/s² |
| $\mathbf g(q)=\partial V/\partial q$ | gravity *vector* | — |
| $b_x,\ b_\theta$ | viscous damping | 5×10⁻⁴ N s/m, 2×10⁻⁶ N m s/rad |
| $D=\mathrm{diag}(b_x,b_\theta)$ | damping matrix | — |
| $M(q),\ C(q,\dot q)$ | mass matrix, Coriolis matrix | — |
| $T,\ V,\ \mathcal L=T-V,\ H=T+V$ | kinetic, potential, Lagrangian, total energy | J |
| $h$ | simulator step | 0.01 s (RK4) |
| $L$ (no script) | DeLaN's Cholesky factor, $M=LL^\top+\epsilon I$ | $\epsilon=10^{-3}$ |
| $\sigma(z)=1/(1+e^{-z})$ | logistic sigmoid | — |
| $\mathrm{sp}(z)=\log(1+e^z)$ | softplus; $\mathrm{sp}'=\sigma$, $\sigma'=\sigma(1-\sigma)$ | — |
| $(\cdot)'$ | $d/d\theta$ | — |
| $\mathrm{sg}(\cdot)$ | stop-gradient (`.detach()`) | — |
| $\mathrm{wrap}(\alpha)=\operatorname{atan2}(\sin\alpha,\cos\alpha)$ | angle wrapped to $(-\pi,\pi]$ | — |

The Lagrangian is always written $\mathcal L$; a plain $L$ is the Cholesky factor, and $\ell$ is the capsule length.

---

## 1. Project map: phases, files, branches

### 1.1 Phases

| phase | content | where | status |
|---|---|---|---|
| 0 | environment, repo skeleton, one model interface `model.qdd(q, qd, tau)` | — | done |
| 1 | analytical EL model, checked against MuJoCo to round-off | [docs/PART1_EL.md](docs/PART1_EL.md), [cartpole/analytical.py](cartpole/analytical.py) | done |
| 2 | datasets R/E/S/U, label audit, support definition | [docs/PART2_DATA.md](docs/PART2_DATA.md), [cartpole/data.py](cartpole/data.py) | done |
| 3 | MLP + DeLaN, a 34-run training grid, identification | [docs/PART3_MODELS.md](docs/PART3_MODELS.md), [cartpole/models/](cartpole/models/), [cartpole/train.py](cartpole/train.py) | done (T3 open) |
| 4 | open-loop evaluation | [scripts/p4_eval.py](scripts/p4_eval.py), [results/p4_tables.md](results/p4_tables.md) | done twice, on master and on `pr-2` |
| 5 | MPPI swing-up; PID baseline | [cartpole/mppi.py](cartpole/mppi.py), [cartpole/pid.py](cartpole/pid.py) | done; the PID is on branch `pid-baseline-changed-plant` |
| 6 | changed plant: frozen PID vs. a re-learned model | [scripts/p6_adapt.py](scripts/p6_adapt.py), [docs/PART6_PID_AND_CHANGED_PLANT.md](docs/PART6_PID_AND_CHANGED_PLANT.md) | done (final, `61f428f`) |
| 7 | ablations, report, viva | [PLAN.md](PLAN.md) | planned |

![Figure 1.1 — How the phases feed each other. Every model plugs in through the same qdd interface.](figures/guide/pipeline.svg)

*Figure 1.1 — How the phases feed each other. Every model plugs in through the same qdd interface.*

### 1.2 The single model interface

Every model, whether analytical, MLP or DeLaN, implements

$$\texttt{qdd}(q,\dot q,\tau)\ \mapsto\ \ddot q,$$

batched over any leading shape. The RK4 integrator, the evaluation code and MPPI only ever call this function. That is what makes the comparison fair: **the same integrator and the same controller see only a different `qdd`.**

![Figure 1.2 — The three models are interchangeable behind qdd(q, q̇, τ); every downstream use calls only that.](figures/guide/interface.svg)

*Figure 1.2 — The three models are interchangeable behind qdd(q, q̇, τ); every downstream use calls only that.*

### 1.3 Branches

| branch | tip | relation to master | what it contains |
|---|---|---|---|
| `master` (local + `origin/master`) | `37380d0` | — | Phases 0–3 (`459ad0e`…`ed0afd5`), then **PR #1** merged from `phase3-6-code`. PR #1 adds the torch Phase 4 evaluation, torch MPPI with an LQR hand-over run in MuJoCo, `demo.py` and PART3. |
| `pid-baseline-changed-plant` (local + remote; currently checked out) | `61f428f` | branched from `37380d0`; pushed, **not merged** | `5e1c973`: the PID baseline (`pid.py`, `p5_pid.py`, `test_pid.py`, results), Phase 6 (`p6_adapt.py`, `params.modify_plant`, the PART6 note, data, weights), and pr-2's `npdyn.py` and `mppi_np.py` copied in unchanged. `61f428f`: final Phase 6 results (MLP rows, every controller on 20 seeds), `demo.py --plant`, and the ×3-pole DeLaN video. |
| `origin/phase3-6-code` | `97be3d9` | merged as PR #1 | Same as above. |
| `origin/pr-2` = `claude-phase3-5-eval` (local + remote) | `302e08c` | **not merged**; branched from `ed0afd5` | An independent Phase 3 wrap-up and Phases 4–5. It adds a torch-free numpy backend (`cartpole/npdyn.py`) and a numpy MPPI that tabulates DeLaN in θ, and plans without the LQR. It also adds the `docs/PART4_EVAL.md` and `docs/PART5_MPPI.md` notes (read them with `git show origin/pr-2:docs/PART4_EVAL.md`), new issues E1–E5, C1, C2, and RESULTS for Phases 3–5. |
| working tree (uncommitted) | — | — | Untracked `results/p5_runs/`; this guide, its figures and `scripts/guide_figures.py`. |

**Phases 4 and 5 were therefore implemented twice, on the same Phase 3 weights.**
- master (PR #1) uses torch, simulates the plant in **MuJoCo**, and hands MPPI over to LQR near upright.
- pr-2 uses numpy, simulates the plant with the float64 analytical model (equal to MuJoCo to 10⁻¹⁴ off the rail), and runs MPPI alone, with no LQR.

The guide gives both sets of results and labels which is which.

![Figure 1.3 — Branch history. pr-2 and phase3-6-code implement Phases 4–5 independently on the same weights; Phase 6 lives on its own branch.](figures/guide/branches.svg)

*Figure 1.3 — Branch history. pr-2 and phase3-6-code implement Phases 4–5 independently on the same weights; Phase 6 lives on its own branch.*

---

## 2. Physics: the analytical Euler–Lagrange model

Code: [cartpole/analytical.py](cartpole/analytical.py), [cartpole/params.py](cartpole/params.py). Full note: [docs/PART1_EL.md](docs/PART1_EL.md).

### 2.1 Geometry

- **Frame.** MuJoCo's world frame has $+x$ along the rail and $+z$ up, with gravity along $-z$.
- **Pole orientation.** The pole is a capsule along its local $+z$. The hinge rotates it about $+y$ by $\theta$:
$$R_y(\theta)\hat z = (\sin\theta,\,0,\,\cos\theta)^\top .$$
  So $\theta=0$ points the pole up and $\theta=\pi$ points it down.
- **Positions.** The cart's COM is at $(x,\ z_c)$ with $z_c=1$ m. The pole's COM is
$$p = \begin{bmatrix}x + l\sin\theta\\ z_c + l\cos\theta\end{bmatrix}.$$
- **Degrees of freedom.** Two planar rigid bodies have 6 DOF. The slider removes 2 and the hinge removes 2, leaving $q=(x,\theta)$.

![Figure 2.1 — The cart-pole to scale (1 m = 140 px), at x = 0.9 m and θ = 35°. Every quantity in the kinetic and potential energy is marked.](figures/guide/geometry.svg)

*Figure 2.1 — The cart-pole to scale (1 m = 140 px), at x = 0.9 m and θ = 35°. Every quantity in the kinetic and potential energy is marked.*

![Figure 2.2 — The angle convention. θ = 0 is upright, θ = π hanging; the coupling a cos θ changes sign between them and vanishes when the pole is horizontal.](figures/guide/angle_convention.svg)

*Figure 2.2 — The angle convention. θ = 0 is upright, θ = π hanging; the coupling a cos θ changes sign between them and vanishes when the pole is horizontal.*

### 2.2 Kinetic energy

Differentiate the pole COM with the chain rule:
$$\dot p = \begin{bmatrix}\dot x + l\cos\theta\,\dot\theta\\ -l\sin\theta\,\dot\theta\end{bmatrix},\qquad
|\dot p|^2 = \dot x^2 + 2l\cos\theta\,\dot x\dot\theta + l^2\dot\theta^2 ,$$
using $\cos^2\theta+\sin^2\theta=1$.

König's theorem says a body's kinetic energy is $\tfrac12 m|v_{com}|^2 + \tfrac12 I_{com}\omega^2$. Applied to both bodies:
$$T = \tfrac12 m_c\dot x^2 + \tfrac12 m_p|\dot p|^2 + \tfrac12 I_c\dot\theta^2
= \tfrac12 M_t\dot x^2 + a\cos\theta\,\dot x\dot\theta + \tfrac12 J\dot\theta^2 .$$

Write $T=\tfrac12\dot q^\top M\dot q$ and match coefficients, or use $M_{ij}=\partial^2T/\partial\dot q_i\partial\dot q_j$:
$$\boxed{M(\theta)=\begin{bmatrix}M_t & a\cos\theta\\ a\cos\theta & J\end{bmatrix}}$$

- **Parallel-axis theorem.** $J=I_c+m_pl^2$.
- **Coupling.** The off-diagonal $a\cos\theta$ is the only path by which the cart force reaches the pole. It vanishes when the pole is horizontal.

![Figure 2.3 — Where the cross term comes from: the COM velocity is the cart's ẋ plus the swing l θ̇, perpendicular to the pole.](figures/guide/velocity.svg)

*Figure 2.3 — Where the cross term comes from: the COM velocity is the cart's ẋ plus the swing l θ̇, perpendicular to the pole.*

### 2.3 Potential energy

$$V = m_cgz_c + m_pg(z_c + l\cos\theta) = \underbrace{ag\cos\theta}_{\text{dynamics}} + \underbrace{M_tgz_c}_{\text{constant}} .$$

The constant only matters when matching MuJoCo's `data.energy`. Its maximum is at $\theta=0$ (upright).

### 2.4 Damping: the Rayleigh dissipation function

$$\mathcal R = \tfrac12\dot q^\top D\dot q,\qquad Q_{damp} = -\frac{\partial\mathcal R}{\partial\dot q} = -D\dot q,\qquad \text{power dissipated} = \dot q^\top D\dot q\ \ge 0 .$$

### 2.5 Euler–Lagrange equations

With $\mathcal L=T-V$ and the non-conservative forces on the right:
$$\frac{d}{dt}\frac{\partial\mathcal L}{\partial\dot q_i} - \frac{\partial\mathcal L}{\partial q_i} = \tau_i - (D\dot q)_i .$$

**$x$ equation.**
1. $\partial\mathcal L/\partial\dot x = M_t\dot x + a\cos\theta\,\dot\theta$.
2. Its time derivative is $M_t\ddot x + a\cos\theta\,\ddot\theta - a\sin\theta\,\dot\theta^2$.
3. $\partial\mathcal L/\partial x = 0$.

$$M_t\ddot x + a\cos\theta\,\ddot\theta - a\sin\theta\,\dot\theta^2 = 10u - b_x\dot x .$$

**$\theta$ equation.**
1. $\partial\mathcal L/\partial\dot\theta = a\cos\theta\,\dot x + J\dot\theta$.
2. Its time derivative is $a\cos\theta\,\ddot x - a\sin\theta\,\dot\theta\dot x + J\ddot\theta$.
3. $\partial\mathcal L/\partial\theta = -a\sin\theta\,\dot x\dot\theta + ag\sin\theta$.

Subtracting (3) from (2), the $\dot x\dot\theta$ terms cancel:
$$a\cos\theta\,\ddot x + J\ddot\theta - ag\sin\theta = -b_\theta\dot\theta .$$

**Matrix form** $M\ddot q + C\dot q + \mathbf g + D\dot q = \tau$:
$$C=\begin{bmatrix}0 & -a\sin\theta\,\dot\theta\\0&0\end{bmatrix},\quad
C\dot q=\begin{bmatrix}-a\sin\theta\,\dot\theta^2\\0\end{bmatrix},\quad
\mathbf g=\begin{bmatrix}0\\-ag\sin\theta\end{bmatrix}.$$

- **Reading $C\dot q$.** The pole COM moves on a circle of radius $l$, so it needs a centripetal force $m_pl\dot\theta^2$. The horizontal part of that force, $a\sin\theta\,\dot\theta^2$, has to come through the cart.

![Figure 2.4 — The Coriolis/centripetal term C q̇ = (−a sin θ θ̇², 0) is the horizontal part of the centripetal force, which only the cart can supply.](figures/guide/centripetal.svg)

*Figure 2.4 — The Coriolis/centripetal term C q̇ = (−a sin θ θ̇², 0) is the horizontal part of the centripetal force, which only the cart can supply.*
- **Why this $C$.** $C$ is built from the Christoffel symbols $c_{ijk}=\tfrac12(\partial_kM_{ij}+\partial_jM_{ik}-\partial_iM_{jk})$, with $C_{ij}=\sum_k c_{ijk}\dot q_k$. Only $c_{122}=-a\sin\theta$ is non-zero. This choice is what makes $\dot M-2C$ skew-symmetric (§2.7).

**Forward and inverse dynamics.**
$$\ddot q = M^{-1}(\tau - C\dot q - \mathbf g - D\dot q),\qquad \hat\tau = M\ddot q + C\dot q + \mathbf g + D\dot q .$$

The forward solve uses the closed-form 2×2 Cramer's rule (`solve2`):
$$\ddot x = \frac{M_{22}b_1 - M_{12}b_2}{\det M},\qquad \ddot\theta = \frac{M_{11}b_2 - M_{12}b_1}{\det M}.$$

### 2.6 Parameters, read from `physics.model`

| quantity | value | source |
|---|---|---|
| $m_c,\ m_p$ | 1.0, 0.1 kg | `body_mass` |
| $l$ | 0.5 m | `body_ipos` − `jnt_pos`, the part ⟂ to the hinge axis |
| $I_c$ | 0.0094246 kg m² | `body_inertia`, rotated by `body_iquat`, projected on the hinge axis: $I_c=n^\top R\,\mathrm{diag}(I_1,I_2,I_3)R^\top n$ |
| $b_x,\ b_\theta$ | 5×10⁻⁴, 2×10⁻⁶ | `dof_damping` |
| gear | 10 | `actuator_gear` |
| $h$ | 0.01 s, RK4 | `opt.timestep`, `opt.integrator` |
| rail | $\lvert x\rvert\le1.8$ m, soft limit (`solref` 0.08 s, ζ = 1) | `jnt_range` |

**Capsule inertia by hand.** The pole is a cylinder ($r=0.045$, $\ell=1$) with two hemispherical caps.
- Split the mass by volume: $m_{cyl}=0.094340$ kg and $m_h=0.0028302$ kg for each cap.
- Cylinder: $I_{cyl}=m_{cyl}(3r^2+\ell^2)/12$.
- Each cap about its own COM: $(\tfrac25-\tfrac9{64})m_hr^2$, since a hemisphere's COM lies $3r/8$ from its flat face.
- Move each cap to the pole centre by the parallel-axis theorem, at a distance $\ell/2+3r/8$.
- Sum: $I_c=9.4246\times10^{-3}$. This equals MuJoCo's value exactly.

**Thin-rod variant.** A textbook pole has $I_c=m_p\ell^2/12$, so $J$ comes out 3.17 % low. This is kept as a baseline with a realistic structural error.

### 2.7 Structural facts everything else relies on (P1–P6)

**P1. $M\succ0$ for every θ.**
$$M_{11}=M_t>0,\qquad \det M = M_tJ - a^2\cos^2\theta \ \ge\ M_tJ-a^2 = m_cI_c + m_cm_pl^2 + m_pI_c > 0 .$$
- The minimum is $\det M = 0.035367$.
- The eigenvalues range over $\mu\in[0.0321,\ 1.102]$, so the condition number is at most 34.4.
- **Consequence for DeLaN.** $\epsilon=10^{-3}$ is 30× below $\mu_{min}$, so $M-\epsilon I$ still has a Cholesky factor. The floor introduces no bias.

**P2. Translational symmetry (Noether).** Neither $T$ nor $V$ contains $x$, so $\partial\mathcal L/\partial x=0$.
- The conjugate momentum $p_x = M_t\dot x + a\cos\theta\,\dot\theta$, the total horizontal momentum, is conserved when $\tau_x=0$ and $b_x=0$.
- **Consequence.** DeLaN's $M$ and $V$ networks take only $(\sin\theta,\cos\theta)$ as input.

**P3. Passivity: the identity DeLaN inherits.**
- $\dot M = M'\dot\theta$.
- With the Christoffel $C$, $\dot M-2C=\begin{bmatrix}0&a\sin\theta\,\dot\theta\\-a\sin\theta\,\dot\theta&0\end{bmatrix}$, which is skew-symmetric.
- Differentiate $H=\tfrac12\dot q^\top M\dot q+V$ and substitute the equation of motion:
$$\dot H = \dot q^\top M\ddot q + \tfrac12\dot q^\top\dot M\dot q + \mathbf g^\top\dot q
= \dot q^\top\tau - \dot q^\top D\dot q + \tfrac12\dot q^\top(\dot M-2C)\dot q
= \dot q^\top\tau - \dot q^\top D\dot q .$$

§7.5 shows that this holds for **any** $M,V$ when $C\dot q$ is defined the DeLaN way.

**P4. Linearisations.** The equilibria are hanging and upright, at any $x$. About hanging ($\theta=\pi+\varphi$), eliminate $\ddot x$ from the two rows:
$$\underbrace{\Big(J-\frac{a^2}{M_t}\Big)}_{J_{eff,0}=0.032152}\ddot\varphi + ag\,\varphi = 0 \Rightarrow \omega^2=\frac{agM_t}{M_tJ-a^2}=15.256\ \text{s}^{-2},$$
so $\omega=3.906$ rad/s and the period is 1.609 s.
- **Upright.** The sign of $\varphi$ flips, giving eigenvalues $\pm3.906$: a saddle.
- **Error growth.** Errors double every $\ln2/3.906=0.177$ s and grow about $e^{2\lambda}\approx2470\times$ in 2 s. This sets what any 2 s rollout near upright can achieve.
- **Free vs. fixed pivot.** A fixed pivot gives $\omega_0=\sqrt{ag/J}=3.775$. The recoiling cart lowers the effective inertia and raises $\omega$ by 3.5 %.

![Figure 2.5 — Near upright, any error grows like e^(3.906 t): ×7 at 0.5 s, ×50 at 1 s, ×2469 at 2 s.](figures/guide/error_growth.svg)

*Figure 2.5 — Near upright, any error grows like e^(3.906 t): ×7 at 0.5 s, ×50 at 1 s, ×2469 at 2 s.*

**P5. Damping is negligible.**
- The time constants are $M_t/b_x=2200$ s and $J/b_\theta=17\,212$ s.
- Over 10 s the cart loses at most 0.9 % of its kinetic energy, and the pole 0.12 %.
- **Consequence.** The learned $D$ is essentially unidentifiable (§10).

**P6. Rail limit.**
- $\lvert x\rvert>1.8$ adds `qfrc_constraint`, up to 178 N in the data, against ±10 N from the motor.
- That force is a legitimate generalized force. But no test ever uses it, so rail rows are dropped from training (ISSUES D2), and MPPI keeps $\lvert x\rvert<1.6$.

### 2.8 Validation against MuJoCo (Phase 1)

| check | compared | max residual |
|---|---|---|
| 1 | $M$ vs `mj_fullM` | 2.8×10⁻¹⁷ |
| 2 | $C\dot q+\mathbf g$ vs `qfrc_bias` | 4.4×10⁻¹⁶ |
| 3 | $-D\dot q$ vs `qfrc_passive` | 0 |
| 4 | $\ddot q$ vs `qacc` (limit-free) | 1.4×10⁻¹⁴ |
| 4b | $\ddot q$ on limit rows (solver tolerance 10⁻⁸ → 10⁻¹⁵) | 2.1×10⁻⁴ → 2.1×10⁻¹⁴ |
| 5 | $\hat\tau$ vs `mj_inverse` | 5.8×10⁻¹⁴ |
| — | $T+V$ vs `data.energy` | 3.6×10⁻¹⁵ |
| 6 | our RK4 rollout vs MuJoCo's, up to 6.2 s | 5.9×10⁻¹⁵ |
| 7 | hand-derived capsule $I_c$ | 0 |

*Source: `results/p1_validation.json`.* Every later error therefore comes from **learning**, not from modelling or integration.

![Figure 2.6 — Phase 1 residuals of the analytical model against MuJoCo (scripts/p1_validate.py).](figures/p1_residuals.png)

*Figure 2.6 — Phase 1 residuals of the analytical model against MuJoCo (scripts/p1_validate.py).*

---

## 3. Time integration: RK4 and its energy floor

Code: [cartpole/integrators.py](cartpole/integrators.py).

### 3.1 RK4 with a zero-order hold

The state is $y=(q,\dot q)$, with $f(y)=(\dot q,\ \texttt{qdd}(q,\dot q,\tau))$. The force $\tau$ is held constant over a step, exactly as MuJoCo holds `ctrl`:
$$k_1=f(y_n),\ k_2=f(y_n+\tfrac h2k_1),\ k_3=f(y_n+\tfrac h2k_2),\ k_4=f(y_n+hk_3),\qquad y_{n+1}=y_n+\tfrac h6(k_1+2k_2+2k_3+k_4).$$

### 3.2 Why RK4's energy error scales as $h^5$

1. **Test problem.** For the linear oscillator $\ddot\varphi=-\omega^2\varphi$, let $z=\omega\varphi+i\dot\varphi$. Then $\dot z=-i\omega z$, and the energy is proportional to $\lvert z\rvert^2$.
2. **One step.** RK4 multiplies $z$ by its stability function $R(w)=1+w+\tfrac{w^2}2+\tfrac{w^3}6+\tfrac{w^4}{24}$, evaluated at $w=-i\omega h$.
3. **Expand.** With $y=\omega h$:
$$|R(iy)|^2 = \Big(1-\tfrac{y^2}2+\tfrac{y^4}{24}\Big)^2 + \Big(y-\tfrac{y^3}6\Big)^2 = 1-\frac{y^6}{72}+\frac{y^8}{576}.$$
   The $y^2$ and $y^4$ terms cancel.
4. **Accumulate.** Each step loses a fraction $(\omega h)^6/72$. Over a fixed time $t$ that is $t/h$ steps, so the total loss is about $t\omega^6h^5/72\propto h^5$.

Halving $h$ should therefore divide the drift by 32. The measured ratios are 27–30.

**Floor.** For the exact model over 10 s, $\max\lvert\Delta H\rvert/(m_pgl)$ is $2.2\times10^{-9}$ to $1.2\times10^{-6}$, depending on the motion. Any learned-model drift above about $10^{-6}$ comes from the model, not the integrator.

![Figure 3.1 — Our RK4 rollout against MuJoCo's own RK4: identical to about 10⁻¹⁵ (scripts/p1_validate.py).](figures/p1_rk4_vs_mujoco.png)

*Figure 3.1 — Our RK4 rollout against MuJoCo's own RK4: identical to about 10⁻¹⁵ (scripts/p1_validate.py).*

---

## 4. Data generation

Code: [cartpole/data.py](cartpole/data.py), [scripts/p2_collect.py](scripts/p2_collect.py). Full note: [docs/PART2_DATA.md](docs/PART2_DATA.md).

### 4.1 One row

Before each step, the code sets `ctrl = u_t`, calls `mj_forward`, and records
$$(x,\theta,\dot x,\dot\theta)_t,\ u_t,\ \tau_{gen}=\texttt{qfrc\_actuator}+\texttt{qfrc\_constraint},\ \ddot q_t=\texttt{qacc},\ M(q_t),\ E_t,\ \text{limit flag}.$$

- **Exact labels.** $\ddot q$ is MuJoCo's continuous-time acceleration, not a finite difference, so the labels carry no differentiation noise.
- **Alignment.** Each state is paired with the action applied *from* it, so $s_{t+1}=\mathrm{RK4}(s_t,u_t)$ exactly.
- **Audit.** Every row satisfies $M\ddot q+C\dot q+\mathbf g+D\dot q=\tau_{gen}$ to $<10^{-10}$.

### 4.2 Pools

Splits are made by episode and seed. Each episode is 10 s, i.e. 1000 rows.

| pool | excitation | train/val/test episodes | role |
|---|---|---|---|
| **R** random | $u_t\sim U[-1,1]$ iid per step | 20/5/10 | regime A; in-range tests |
| **E** energy pumping | Åström–Furuta law + OU noise | 20/5/10 | regime B; OOR tests |
| **S** balance | LQR about upright + OU noise | 10/3/5 | regime B; balance tests |
| **U** unforced, undamped | $u=0$, `dof_damping = 0`, 40 initial states | test only | energy drift |

### 4.3 Why random actions never reach upright: a random walk in energy

This result is why the project needs a second dataset.

**Step 1: linearise with a force.** About hanging ($\theta=\pi+\varphi$, so $\cos\theta\approx-1$), the two rows read
$$M_t\ddot x - a\ddot\varphi = F,\qquad -a\ddot x + J\ddot\varphi + ag\varphi = 0 .$$
Eliminate $\ddot x=(F+a\ddot\varphi)/M_t$:
$$\ddot\varphi + \omega^2\varphi = \beta F,\qquad \beta=\frac{a}{M_tJ_{eff,0}}=1.414\ (\text{kg m}^2)^{-1}.$$

**Step 2: kicks.** The force is iid and held for one step $h$, with $\mathrm{Var}(F)=\sigma_F^2=10^2/3$. Each step adds $\beta Fh$ to $\dot\varphi$. The kick is independent of the state, so the cross term has zero mean and
$$\mathbb E[\Delta\dot\varphi^2]=\beta^2\sigma_F^2h^2\ \text{per step}.$$

**Step 3: energy.** The internal energy above hanging is $\tilde E\approx J_{eff,0}\cdot\tfrac12(\dot\varphi^2+\omega^2\varphi^2)$, with $\omega^2J_{eff,0}=ag$. Averaged over the oscillation:
$$\mathbb E[\tilde E](t) = \tfrac12J_{eff,0}\beta^2\sigma_F^2h\cdot t = 0.0107\ \text{J/s}\times t .$$

**Step 4: time to upright.** Reaching upright needs $\tilde E=2ag=0.981$ J. That takes about $0.981/0.0107\approx92$ s in expectation, against 10 s episodes.

**Measured.**
- Before the first rail contact: 0.01036 J/s, 3 % below theory.
- Over whole episodes: 0.0149 J/s, because rail impacts add energy.
- The pole never rises above horizontal in R ($\max\cos\theta=-0.229$).

So **the upright region has zero support in random data.**

![Figure 4.1 — Reaching upright needs 2 m_p g l = 0.981 J. Random forcing adds about 0.0107 J/s, so it would need about 92 s.](figures/guide/energy_landscape.svg)

*Figure 4.1 — Reaching upright needs 2 m_p g l = 0.981 J. Random forcing adds about 0.0107 J/s, so it would need about 92 s.*

### 4.4 Energy pumping (pool E): a Lyapunov argument

**Pole energy in the cart frame.** $E_p=\tfrac12J\dot\theta^2+ag\cos\theta$. Differentiate and use the θ equation, $J\ddot\theta-ag\sin\theta=-a\cos\theta\,\ddot x$ (damping dropped):
$$\dot E_p = \dot\theta(J\ddot\theta - ag\sin\theta) = -a\cos\theta\,\dot\theta\,\ddot x .$$

**The law.** Command
$$\ddot x_{des} = k_E\frac{E_p-E_{ref}}{ag}\dot\theta\cos\theta - k_xx - k_v\dot x .$$

**Lyapunov check.** Take $W=\tfrac12(E_p-E_{ref})^2$ and drop the centring terms:
$$\dot W = (E_p-E_{ref})\dot E_p = -\frac{k_Ea}{ag}(E_p-E_{ref})^2(\dot\theta\cos\theta)^2\ \le\ 0 .$$
So the energy converges to $E_{ref}$.

**Turning it into an action.** $u=\mathrm{clip}(M_t\ddot x_{des}/10 + n_t)$, where $n_t$ is OU noise.

**Choices.**

| choice | value | reason |
|---|---|---|
| $E_{ref}$ | $\sim U[-0.5,1.5]\,ag$, redrawn every 2.5 s | covers small swings, the separatrix and full rotations in one episode |
| $k_E$ | 6 m/s² | fast pumping; saturates only 7.7 % of the time |
| $k_x=k_v$ | 3 | centring loop $s^2+3s+3$: $\omega_n=1.7$, $\zeta=0.87$ |
| OU noise | $\tau_c=0.2$ s, σ = 0.3 | corner frequency 0.8 Hz, near the 0.62 Hz resonance |

**Result.** 39 % of E_train lies above horizontal. But only 128 rows lie in the balance region, because the law passes through upright at speed. That gap is why pool S exists.

**OU noise, discretised.** With $\alpha=e^{-h/\tau_c}$,
$$n_{t+1}=\alpha n_t + \sigma\sqrt{1-\alpha^2}\,\xi_t,\qquad \xi_t\sim\mathcal N(0,1).$$
The stationary variance $v$ satisfies $v=\alpha^2v+\sigma^2(1-\alpha^2)$, so $v=\sigma^2$.

### 4.5 LQR balance (pool S): linearisation, numbers and the Riccati equation

**Linearise at upright** ($\theta$ small, $\dot q$ small):
$$M_0\ddot q = \begin{bmatrix}10u\\0\end{bmatrix} + \begin{bmatrix}0\\ag\,\theta\end{bmatrix} - D\dot q,\qquad M_0=\begin{bmatrix}M_t&a\\a&J\end{bmatrix},\qquad \Delta = \det M_0 = M_tJ-a^2 = 0.035367 .$$

**Invert.** With $M_0^{-1}=\frac1\Delta\begin{bmatrix}J&-a\\-a&M_t\end{bmatrix}$ and damping neglected:
$$\ddot x = -\frac{a^2g}{\Delta}\theta + \frac{10J}{\Delta}u = -0.693\,\theta + 9.73\,u,\qquad
\ddot\theta = \frac{M_tag}{\Delta}\theta - \frac{10a}{\Delta}u = 15.26\,\theta - 14.14\,u .$$
- $M_tag/\Delta=\omega^2$: the unstable eigenvalue is $\pm3.906$.
- The θ-row gain is negative: pushing the cart right makes the pole fall left.

**LQR.** Choose $Q$ by Bryson's rule, $Q_{ii}=1/s_{i,max}^2$ with $(1\,\text{m},\ 0.3\,\text{rad},\ 2\,\text{m/s},\ 2\,\text{rad/s})$, and $R=1$.

Guess a quadratic value function $V(s)=s^\top Ps$. The Hamilton–Jacobi–Bellman equation is
$$0=\min_u\big[s^\top Qs + u^\top Ru + 2s^\top P(As+Bu)\big].$$
- Set the derivative in $u$ to 0: $u=-R^{-1}B^\top Ps$.
- Substitute back. The equation must hold for every $s$, which gives the **continuous algebraic Riccati equation**
$$A^\top P + PA - PBR^{-1}B^\top P + Q = 0,\qquad K=R^{-1}B^\top P .$$

**Result.** $K=[-1.00,\,-8.60,\,-1.34,\,-2.14]$, so
$$u=-Ks = 1.00x + 8.60\theta + 1.34\dot x + 2.14\dot\theta .$$
The closed-loop eigenvalues are $-7.26\pm1.36i$ and $-1.36\pm0.83i$. Every coefficient is positive; §12.7 explains why the $x$ coefficient has that "wrong-looking" sign.

**Noise.** σ is drawn per episode from $U[0.5,1.5]$, so some episodes lose the pole. S_train has 6 797 balance-region rows.

### 4.6 The U pool and the separatrix

**Routh reduction.** Eliminating the cyclic $x$ splits the energy:
$$H=\frac{p_x^2}{2M_t}+\underbrace{\tfrac12J_{eff}(\theta)\dot\theta^2+ag\cos\theta}_{\text{internal}},\qquad J_{eff}(\theta)=J-\frac{a^2\cos^2\theta}{M_t}.$$

**The separatrix.** At the bottom it needs internal energy $2ag$ above hanging, which means $\lvert\dot\theta\rvert=\sqrt{4ag/J_{eff,0}}=7.81$ rad/s.

**Initial states.** Ten per group, with $\dot x$ chosen so that $p_x=0$; the COM then stays put and the cart never reaches the rail.

| group | initial condition | regime-A support | regime-B support |
|---|---|---|---|
| small | $\lvert\varphi_0\rvert\le0.5$, $\lvert\dot\theta_0\rvert\le1$ | 100 % | 100 % |
| large | released from rest, $\cos\theta_0\in[-0.5,0.95]$ | 15 % | 85 % |
| rotating | $\lvert\dot\theta_0\rvert\in[7.9,8.3]$ | 0 % | 87 % |
| fast_rotating | $\lvert\dot\theta_0\rvert\in[8.5,11]$ | 0 % | 1 % (extrapolation) |

### 4.7 Support and out-of-range (OOR) sets

**Density support.** A state is "supported" if its $(\theta,\dot\theta)$ bin, of size 0.1 rad × 0.25 rad/s, holds at least 5 training rows.
- The plane is $(\theta,\dot\theta)$ because the dynamics do not depend on $x$ (P2).
- Max-based boxes are misleading here, because rail impacts set the extremes (ISSUES D1).

**OOR sets**, taken from E_test:

| set | definition | rows | what it tests |
|---|---|---|---|
| OOR-angle | $\cos\theta>0$ | 3596 | extrapolation in θ: both models' networks must extrapolate |
| OOR-velocity | $\cos\theta<-0.8$ and $\lvert\dot\theta\rvert>5.29$ | 1046 | extrapolation in $\dot\theta$: DeLaN's $\ddot q$ is exactly quadratic in $\dot q$, so its structure should carry it |

![Figure 4.2 — Internal-energy level sets in the (θ, θ̇) plane (computed to scale), with the random-data box, the two OOR test sets and the balance region.](figures/guide/phase_portrait.svg)

*Figure 4.2 — Internal-energy level sets in the (θ, θ̇) plane (computed to scale), with the random-data box, the two OOR test sets and the balance region.*

![Figure 4.3 — Measured coverage of the training pools (scripts/p2_collect.py).](figures/p2_coverage.png)

*Figure 4.3 — Measured coverage of the training pools (scripts/p2_collect.py).*

### 4.8 Training regimes

- **A (random only).** $N\in\{1,5,20\}$ episodes of R_train. Validation on R_val.
- **B (random + pumping + balance).** $N$ R, $N$ E and $\lceil N/2\rceil$ S episodes, for $N\in\{5,20\}$. Validation on R_val + E_val + S_val.
- **Subsets.** The episodes are drawn with `default_rng([seed, N, regime])`, so each seed gets its own subset (ISSUES D6).
- **Rail rows** are always dropped.

![Figure 4.4 — The four pools and how they combine into regimes A and B, the test sets and the energy-drift states.](figures/guide/data_regimes.svg)

*Figure 4.4 — The four pools and how they combine into regimes A and B, the test sets and the energy-drift states.*

---

## 5. Baseline 1: the analytical models

Sections 5 and 6 are the *model* baselines. The *controller* baseline, the PID, is Baseline 3 in §12.10.

Three hand-derived references, all run through the same RK4:

| name | definition | purpose |
|---|---|---|
| `analytical` | §2 with MuJoCo's parameters | the oracle: zero error up to round-off |
| `thin_rod` | $I_c=m_p\ell^2/12$, so $J$ is 3.17 % low | a realistic *structural* modelling error |
| `analytical_p1` / `plus1pct` | every parameter × 1.01 | a reference curve for "1 % parameter error" |

The +1 % model calibrates the learned models' errors. DeLaN-B20 beats it on every rollout pool and horizon (§11.6), so DeLaN-B20 is better than a hand model with 1 % parameter error.

---

## 6. Baseline 2: the black-box MLP

Code: [cartpole/models/mlp.py](cartpole/models/mlp.py), [cartpole/dataset.py](cartpole/dataset.py).

### 6.1 Input features and normalisation

The features are
$$\phi(q,\dot q,\tau) = (x,\ \sin\theta,\ \cos\theta,\ \dot x,\ \dot\theta,\ \tau_x)\in\mathbb R^6 .$$
- $(\sin\theta,\cos\theta)$ makes the input $2\pi$-periodic and continuous.
- $\tau_\theta\equiv0$ is left out, because it would be a constant input.

Standardise with **training-set** statistics, $\mu_\phi$ and $s_\phi$ (per-feature mean and std):
$$z_0=(\phi-\mu_\phi)\oslash s_\phi .$$

### 6.2 Forward pass

Three hidden layers of 128, with softplus activations ($k=1,2,3$):
$$a_k = W_kh_{k-1}+b_k,\qquad h_k=\mathrm{sp}(a_k),\qquad h_0=z_0,$$
$$\hat y = W_4h_3+b_4\in\mathbb R^2,\qquad \hat{\ddot q} = \hat y\odot\sigma_{\ddot q}+\mu_{\ddot q}.$$

$\mu_{\ddot q}$ and $\sigma_{\ddot q}$ are the per-axis mean and std of the training labels. So the network works on $O(1)$ numbers at both ends.

![Figure 6.1 — The baseline MLP: standardise, 3 × 128 softplus, de-standardise.](figures/guide/mlp.svg)

*Figure 6.1 — The baseline MLP: standardise, 3 × 128 softplus, de-standardise.*

### 6.3 Size

$$6\cdot128+128\ \ +\ \ 2(128\cdot128+128)\ \ +\ \ 128\cdot2+2 = 896+16\,512+16\,512+258 = 34\,178 .$$

### 6.4 What it does not know

Nothing forces:
- $\ddot q$ to be affine in $\tau$;
- $\ddot q$ to be quadratic in $\dot q$;
- $\ddot q$ to be independent of $x$;
- energy to be conserved.

Every one of these has to be learned from data, and none is guaranteed outside the data. It uses the same softplus as DeLaN, so smoothness is not a confound.

---

## 7. The structured model: Deep Lagrangian Network (DeLaN)

Code: [cartpole/models/delan.py](cartpole/models/delan.py). Note: [docs/PART3_MODELS.md](docs/PART3_MODELS.md).

### 7.1 Idea

Learn the Lagrangian $\mathcal L=\tfrac12\dot q^\top M_\psi(q)\dot q - V_\psi(q)$ and a damping $D_\psi\succeq0$. Everything else, including Coriolis, gravity, forward and inverse dynamics and energy, then follows **analytically** from the Euler–Lagrange equations.

![Figure 7.1 — The DeLaN forward pass. Only the two purple networks are learned; everything after them is exact algebra.](figures/guide/delan.svg)

*Figure 7.1 — The DeLaN forward pass. Only the two purple networks are learned; everything after them is exact algebra.*

### 7.2 Deriving $C\dot q$ from $M$ alone

Start from $\frac{d}{dt}\partial_{\dot q}\mathcal L - \partial_q\mathcal L = \tau - D\dot q$. With $\partial_{\dot q}\mathcal L=M\dot q$:
$$\frac{d}{dt}(M\dot q)=M\ddot q+\dot M\dot q,\qquad \partial_q\mathcal L = \tfrac12\partial_q(\dot q^\top M\dot q) - \partial_qV .$$

Collect terms:
$$M\ddot q + \underbrace{\dot M\dot q - \tfrac12\partial_q(\dot q^\top M\dot q)}_{C\dot q} + \underbrace{\partial_qV}_{\mathbf g} + D\dot q = \tau .$$

No separate Coriolis network and no Christoffel code are needed. $C\dot q$ is fully determined by $M$.

### 7.3 Specialising to $M(\theta)$, $V(\theta)$

By P2, $M$ and $V$ depend on θ only. Then:
- $\dot M=M'\dot\theta$;
- $\partial_x(\cdot)=0$;
- $\partial_\theta(\dot q^\top M\dot q)=\dot q^\top M'\dot q$;
- $\mathbf g=(0,V')^\top$.

Expand component by component:
$$C\dot q = \dot\theta\,M'\dot q - \tfrac12\begin{bmatrix}0\\\dot q^\top M'\dot q\end{bmatrix}
=\begin{bmatrix}\dot\theta(M'_{11}\dot x+M'_{12}\dot\theta)\\[2pt]
\dot\theta(M'_{12}\dot x+M'_{22}\dot\theta) - \tfrac12(M'_{11}\dot x^2+2M'_{12}\dot x\dot\theta+M'_{22}\dot\theta^2)\end{bmatrix}
=\begin{bmatrix}\dot\theta(M'_{11}\dot x+M'_{12}\dot\theta)\\[2pt] \tfrac12M'_{22}\dot\theta^2-\tfrac12M'_{11}\dot x^2\end{bmatrix}.$$

In the second row the $M'_{12}$ terms cancel.

**Check against the truth.** With $M'_{11}=M'_{22}=0$ and $M'_{12}=-a\sin\theta$, this gives $C\dot q=(-a\sin\theta\,\dot\theta^2,\ 0)$, matching §2.5 (test 3 confirms it to 10⁻¹¹).

**Forward dynamics.**
$$\ddot q = M^{-1}b,\qquad b=\tau-C\dot q-\mathbf g-D\dot q,$$
solved with the closed-form 2×2 `solve2`.

### 7.4 $M\succ0$ by construction: the Cholesky parametrisation

The L-network outputs three numbers $(r_{11},\ l_{21},\ r_{22})$:
$$L=\begin{bmatrix}l_{11}&0\\l_{21}&l_{22}\end{bmatrix},\quad l_{11}=\mathrm{sp}(r_{11}),\ l_{22}=\mathrm{sp}(r_{22}),\qquad M=LL^\top+\epsilon I ,$$
$$M_{11}=l_{11}^2+\epsilon,\qquad M_{12}=l_{11}l_{21},\qquad M_{22}=l_{21}^2+l_{22}^2+\epsilon .$$

**Why each piece.**
- **$\epsilon=10^{-3}$.** $LL^\top\succeq0$ gives $\mu_{min}(M)\ge\epsilon$, so $\lVert M^{-1}\rVert_2\le1/\epsilon=1000$, and $M$ is always invertible. Section 8.3 shows the same bound also caps the *gradient*.
- **Softplus diagonal.** A positive diagonal makes the Cholesky factor unique ($L$ and $-L$ would otherwise give the same $M$) and smooth.
- **No bias.** The true $M$ has $\mu_{min}=0.032>\epsilon$, so $M-\epsilon I$ has a Cholesky factor and the parametrisation can represent it exactly.

**θ-derivatives, by the product rule**, with $l_{ii}'=\sigma(r_{ii})\,r_{ii}'$:
$$M'_{11}=2l_{11}l'_{11},\qquad M'_{12}=l'_{11}l_{21}+l_{11}l'_{21},\qquad M'_{22}=2l_{21}l'_{21}+2l_{22}l'_{22}.$$

### 7.5 The energy identity holds for ANY $M$, $V$

Take the definition $C\dot q=\dot M\dot q-\tfrac12\partial_q(\dot q^\top M\dot q)$.

**Step 1.** Dot the second term with $\dot q$:
$$\dot q^\top\partial_q(\dot q^\top M\dot q)=\sum_k\dot q_k\,\dot q^\top\tfrac{\partial M}{\partial q_k}\dot q=\dot q^\top\Big(\sum_k\tfrac{\partial M}{\partial q_k}\dot q_k\Big)\dot q=\dot q^\top\dot M\dot q .$$

**Step 2.** So $\dot q^\top C\dot q=\dot q^\top\dot M\dot q-\tfrac12\dot q^\top\dot M\dot q=\tfrac12\dot q^\top\dot M\dot q$, i.e.
$$\dot q^\top(\dot M-2C)\dot q=0 .$$

**Step 3.** Then $\dot H$ for $H_\psi=\tfrac12\dot q^\top M\dot q+V$ is, exactly as in P3,
$$\boxed{\dot H_\psi=\dot q^\top(\tau-D\dot q)}$$

Nothing about the specific $M$ or $V$ was used. A DeLaN conserves **its own** energy when $\tau=0$ and $D=0$, even untrained (test 2: $10^{-12}$). Any drift in the **true** energy must therefore come from the mismatch between $H_\psi$ and $H_{true}$ (§11.4).

### 7.6 θ-derivatives by forward-mode propagation (a "dual" MLP)

The networks see $h_0=(\sin\theta,\cos\theta)$. Each layer carries the pair $(h, h')$, where $h'=dh/d\theta$:
$$h_0'=(\cos\theta,\,-\sin\theta),$$
$$z_k=W_kh_{k-1}+b_k,\quad z_k'=W_kh_{k-1}'\quad(\text{the bias has no θ-derivative}),$$
$$h_k=\mathrm{sp}(z_k),\quad h_k'=\sigma(z_k)\odot z_k' ,$$
$$o=W_oh_2+b_o,\quad o'=W_oh_2'.$$

- **L-net.** $o=(r_{11},l_{21},r_{22})$ and $o'=(r_{11}',l_{21}',r_{22}')$.
- **V-net.** $o=V$ and $o'=V'$.
- **Cost.** One extra matrix product per layer, the same as a Jacobian–vector product.
- **Why not `torch.func.jvp`.** This is plain differentiable torch, so it trains normally *and* runs under `torch.no_grad()`, which MPPI needs. Test 6 checks it against autograd to 10⁻¹⁰.

![Figure 7.2 — One dual layer. The forward pass carries the θ-derivative alongside the value; backpropagating through it brings in σ(1 − σ).](figures/guide/dual_layer.svg)

*Figure 7.2 — One dual layer. The forward pass carries the θ-derivative alongside the value; backpropagating through it brings in σ(1 − σ).*

**Why softplus and not ReLU.** The loss depends on $M'$ and $V'$, which contain $\sigma(z)$. Their gradients therefore contain $\sigma'(z)=\sigma(1-\sigma)$, the activation's **second** derivative (§8.4). For ReLU, the second derivative is zero almost everywhere. Gravity and Coriolis would then be piecewise constant in θ, and their gradient paths would carry almost no signal. The network must be at least $C^2$.

### 7.7 Damping

$D=\mathrm{diag}(\mathrm{sp}(d_{raw}))\succeq0$, so passivity is preserved.

The raw parameter starts at $\mathrm{sp}^{-1}(10^{-4})=\log(e^{10^{-4}}-1)=-9.21$ (ISSUES P1). The default $\mathrm{sp}(0)=0.69$ would mean a 1.6 s damping time constant instead of 2200 s. The data barely constrains $D$ (P5), so that error would never be corrected.

`damping_on = False` sets $D=0$ for the undamped drift test.

### 7.8 Inverse dynamics and energy, for free

$$\hat\tau=M\ddot q+C\dot q+\mathbf g+D\dot q,\qquad H_\psi=\tfrac12\dot q^\top M\dot q+V .$$

Test 4: $\hat\tau(q,\dot q,\ddot q(\tau))=\tau$ to $10^{-9}$.

### 7.9 Size and initialisation

| part | layers | parameters |
|---|---|---|
| L-net | 2 → 128 → 128 → 3 | 384 + 16 512 + 387 = 17 283 |
| V-net | 2 → 128 → 128 → 1 | 384 + 16 512 + 129 = 17 025 |
| damping | — | 2 |
| **total** | | **34 310** (MLP: 34 178) |

- Weights use the PyTorch defaults.
- At initialisation the L-diagonal outputs are near 0, so $M\approx\mathrm{sp}(0)^2I+\epsilon I\approx0.48\,I$ before training.
- No true parameter is used anywhere.

### 7.10 Gauge freedoms (what the data can and cannot fix)

- **$V$ is defined only up to a constant.** Only $V'$ enters the dynamics. Consequently the V-net's **output bias never receives a gradient** (§8.4): it stays at its initial value, and nothing depends on it.
- **The overall scale of $\mathcal L$.** Replacing $(M,V,D)$ by $\alpha(M,V,D)$ leaves the EL equations unchanged *if* $\tau$ is also scaled by α. Here $\tau_x=10u$ is known, so the actuated row pins the scale. That is why DeLaN can recover $m_c+m_p$ in kilograms (§10).

---

## 8. Losses and their derivatives, step by step

Code: [cartpole/train.py](cartpole/train.py). Every formula below was checked numerically against central finite differences: worst relative error ≤ 10⁻⁸.

### 8.1 Forward loss (identical for both models)

For a minibatch of $n=512$ rows, with $\Sigma=\mathrm{diag}(\sigma_{\ddot x},\sigma_{\ddot\theta})$ the per-axis std of the **training** labels:
$$\mathcal L_{fwd}=\frac1n\sum_{i=1}^n\big\lVert\Sigma^{-1}(\hat{\ddot q}_i-\ddot q_i)\big\rVert^2=\frac1n\sum_i\Big[\Big(\frac{\hat{\ddot x}_i-\ddot x_i}{\sigma_{\ddot x}}\Big)^2+\Big(\frac{\hat{\ddot\theta}_i-\ddot\theta_i}{\sigma_{\ddot\theta}}\Big)^2\Big].$$

**Why normalise per axis.** $\sigma_{\ddot\theta}$ is 2–3× $\sigma_{\ddot x}$. A raw MSE would therefore mostly fit $\ddot\theta$.

**Reading a value.** A loss of $10^{-6}$ means an RMS error of $10^{-3}$ standard deviations per axis.

**Gradient with respect to the prediction.** For row $i$:
$$e_i\ :=\ \frac{\partial\mathcal L_{fwd}}{\partial\hat{\ddot q}_i}=\frac2n\,\Sigma^{-2}(\hat{\ddot q}_i-\ddot q_i).$$

Everything below is the chain rule from $e_i$ back to the weights. The gradients of all rows are summed.

### 8.2 MLP: backpropagation

**Output de-standardisation.** Since $\hat{\ddot q}=\hat y\odot\sigma_{\ddot q}+\mu_{\ddot q}$ and $\sigma_{\ddot q}$ is the same $\Sigma$ as in the loss:
$$\delta_4=\frac{\partial\mathcal L}{\partial\hat y}=\Sigma\,e=\frac2n(\hat y-\tilde y),\qquad \tilde y=\Sigma^{-1}(\ddot q-\mu_{\ddot q}).$$
So **for the MLP the forward loss is a plain MSE in standardised output space.**

**Layer by layer** (standard backpropagation; $\mathrm{sp}'=\sigma$):
$$\frac{\partial\mathcal L}{\partial W_4}=\sum_i\delta_{4,i}h_{3,i}^\top,\qquad \frac{\partial\mathcal L}{\partial b_4}=\sum_i\delta_{4,i},$$
$$\delta_k=(W_{k+1}^\top\delta_{k+1})\odot\sigma(a_k),\qquad \frac{\partial\mathcal L}{\partial W_k}=\sum_i\delta_{k,i}h_{k-1,i}^\top,\qquad \frac{\partial\mathcal L}{\partial b_k}=\sum_i\delta_{k,i}\quad(k=3,2,1).$$

The MLP only ever needs the first derivative of its activation.

![Figure 8.1 — The DeLaN gradient chain, §8.3–8.6 in one picture. The red stage (the linear solve) is where 1/μ_min(M) can amplify gradients.](figures/guide/backprop.svg)

*Figure 8.1 — The DeLaN gradient chain, §8.3–8.6 in one picture. The red stage (the linear solve) is where 1/μ_min(M) can amplify gradients.*

### 8.3 DeLaN, stage 1: back through the linear solve (the adjoint)

The forward pass solves $M\ddot q=b$. Differentiate both sides:
$$dM\,\ddot q + M\,d\ddot q = db\ \Rightarrow\ d\ddot q = M^{-1}(db - dM\,\ddot q).$$

Hence, for one row,
$$d\mathcal L = e^\top d\ddot q = \underbrace{(M^{-1}e)^\top}_{\lambda^\top}(db - dM\,\ddot q),\qquad \lambda = M^{-1}e\quad(M\text{ symmetric}).$$

So
$$\frac{\partial\mathcal L}{\partial b}=\lambda,\qquad \frac{\partial\mathcal L}{\partial M}=-\lambda\ddot q^\top .$$

$M_{12}$ appears in both off-diagonal slots, so its gradient sums them:
$$\bar M_{11}=-\lambda_1\ddot q_1,\qquad \bar M_{12}=-(\lambda_1\ddot q_2+\lambda_2\ddot q_1),\qquad \bar M_{22}=-\lambda_2\ddot q_2 .$$

(A bar denotes $\partial\mathcal L/\partial(\cdot)$.)

**Conditioning.** $\lVert\lambda\rVert\le\lVert e\rVert/\mu_{min}(M)\le\lVert e\rVert/\epsilon$. When the learned $M$ is nearly singular in some direction, the gradient with respect to $M$ grows like $1/\mu_{min}$. This is the mechanism behind DeLaN's non-monotone training (ISSUES T1), and it is one reason for the $\epsilon$ floor and the gradient clipping.

### 8.4 DeLaN, stage 2: from $b$ to the learned functions

Write out $b=\tau-C\dot q-\mathbf g-D\dot q$ using §7.3:
$$b_1=\tau_x-\dot\theta(M'_{11}\dot x+M'_{12}\dot\theta)-d_x\dot x,\qquad
b_2=0-\big(\tfrac12M'_{22}\dot\theta^2-\tfrac12M'_{11}\dot x^2\big)-V'-d_\theta\dot\theta .$$

Differentiate, with $\bar b=\lambda$:
$$\bar M'_{11}=-\lambda_1\dot\theta\dot x+\tfrac12\lambda_2\dot x^2,\qquad \bar M'_{12}=-\lambda_1\dot\theta^2,\qquad \bar M'_{22}=-\tfrac12\lambda_2\dot\theta^2,$$
$$\bar V'=-\lambda_2,\qquad \bar d_x=-\lambda_1\dot x,\qquad \bar d_\theta=-\lambda_2\dot\theta,\qquad \bar d_{raw,j}=\sigma(d_{raw,j})\,\bar d_j .$$

**$V$ itself gets no gradient.** Only $V'$ does, which is the gauge freedom of §7.10.

### 8.5 DeLaN, stage 3: through the Cholesky map

Apply the chain rule to $M=LL^\top+\epsilon I$ and to its θ-derivative (§7.4):
$$\bar l_{11}=2l_{11}\bar M_{11}+l_{21}\bar M_{12}+2l'_{11}\bar M'_{11}+l'_{21}\bar M'_{12}$$
$$\bar l_{21}=l_{11}\bar M_{12}+2l_{21}\bar M_{22}+l'_{11}\bar M'_{12}+2l'_{21}\bar M'_{22}$$
$$\bar l_{22}=2l_{22}\bar M_{22}+2l'_{22}\bar M'_{22}$$
$$\bar l'_{11}=2l_{11}\bar M'_{11}+l_{21}\bar M'_{12},\qquad \bar l'_{21}=l_{11}\bar M'_{12}+2l_{21}\bar M'_{22},\qquad \bar l'_{22}=2l_{22}\bar M'_{22}.$$

**Softplus heads.** For $l=\mathrm{sp}(r)$ and $l'=\sigma(r)r'$:
$$\bar r=\sigma(r)\,\bar l+\sigma(r)\big(1-\sigma(r)\big)\,r'\,\bar l',\qquad \bar r'=\sigma(r)\,\bar l' .$$

The off-diagonal output passes straight through: $\bar o_2=\bar l_{21}$ and $\bar o'_2=\bar l'_{21}$.

### 8.6 DeLaN, stage 4: backprop through a dual layer (where $\sigma'$ appears)

Each layer computes $(h,h')\mapsto(\mathrm{sp}(z),\ \sigma(z)\odot z')$ with $z=Wh_{prev}+b$ and $z'=Wh'_{prev}$. Given the incoming $\bar h$ and $\bar h'$:
$$\bar z=\sigma(z)\odot\bar h\ +\ \sigma(z)\odot\big(1-\sigma(z)\big)\odot z'\odot\bar h',\qquad \bar z'=\sigma(z)\odot\bar h',$$
$$\frac{\partial\mathcal L}{\partial W}=\bar z\,h_{prev}^\top+\bar z'\,h'^{\top}_{prev},\qquad \frac{\partial\mathcal L}{\partial b}=\bar z,\qquad \bar h_{prev}=W^\top\bar z,\qquad \bar h'_{prev}=W^\top\bar z' .$$

The output layer is the same without the activation: $\partial\mathcal L/\partial W_o=\bar o\,h_2^\top+\bar o'\,h_2'^\top$ and $\partial\mathcal L/\partial b_o=\bar o$. The recursion stops at $h_0=(\sin\theta,\cos\theta)$, which has no parameters.

**What this shows.**
1. Every weight gets two gradient contributions: one through the value path ($h$) and one through the derivative path ($h'$).
2. The derivative path brings in $\sigma(1-\sigma)$, the second derivative of softplus. That is the "double backprop" which makes $C^2$ activations mandatory (§7.6).
3. Biases receive gradient only through $\bar z$, never through $\bar z'$.

**Cost.** The ~2.6× per-step cost of DeLaN relative to the MLP (batch 512) comes from carrying $h'$ forward and $\bar h'$ backward through two networks.

### 8.7 Inverse (Euler–Lagrange residual) loss, DeLaN only

Use the recorded $\ddot q$ as input and predict the force:
$$\mathcal L_{inv}=\frac1n\sum_i\Big[\underbrace{\Big(\frac{\hat\tau_{x,i}-\tau_{x,i}}{\sigma_\tau}\Big)^2}_{r_{x,i}^2}+\underbrace{\Big(\frac{\hat\tau_{\theta,i}}{\mathrm{sg}(M_{22,i})\,\sigma_{\ddot\theta}}\Big)^2}_{r_{\theta,i}^2}\Big].$$

**Why the θ-row is divided by $M_{22}$.** Expand the θ-row:
$$\hat\tau_\theta = M_{12}\ddot x+M_{22}\ddot\theta+(C\dot q)_2+V'+d_\theta\dot\theta
\quad\Rightarrow\quad \frac{\hat\tau_\theta}{M_{22}}=\ddot\theta-\ddot\theta_{implied},\qquad \ddot\theta_{implied}=-\frac{M_{12}\ddot x+(C\dot q)_2+V'+d_\theta\dot\theta}{M_{22}} .$$
- $\ddot\theta_{implied}$ is the angular acceleration the model's θ-equation predicts, given the true $\ddot x$.
- The target is 0, since the hinge is unactuated.
- With a *fixed* normaliser, the network could make $\hat\tau_\theta$ small by shrinking every θ-row quantity together ($M_{22}$, $V'$, $d_\theta$, …). That is a degenerate direction that does not fit the physics.
- The ratio above is invariant to that scaling, so it measures an *acceleration* error instead.

**Why stop the gradient on $M_{22}$.** The stop-gradient makes $1/M_{22}^2$ a per-row weight that is fixed at each step, as in iteratively reweighted least squares. Gradient then flows only through the numerator, and the denominator cannot be optimised to shrink the residual. The forward loss always stays in the total loss.

**Gradient.** Let
$$\mu_i=\Big(\frac{2r_{x,i}}{n\,\sigma_\tau},\ \frac{2r_{\theta,i}}{n\,M_{22,i}\,\sigma_{\ddot\theta}}\Big)=\frac{\partial\mathcal L_{inv}}{\partial\hat\tau_i}.$$

$\hat\tau$ is **linear** in every learned quantity. There is no solve, so there is no $1/\mu_{min}$ amplification, unlike §8.3:
$$\bar M_{11}=\mu_1\ddot q_1,\quad \bar M_{12}=\mu_1\ddot q_2+\mu_2\ddot q_1,\quad \bar M_{22}=\mu_2\ddot q_2\ (\text{numerator only}),$$
$$\bar M'_{11}=\mu_1\dot\theta\dot x-\tfrac12\mu_2\dot x^2,\quad \bar M'_{12}=\mu_1\dot\theta^2,\quad \bar M'_{22}=\tfrac12\mu_2\dot\theta^2,\quad \bar V'=\mu_2,\quad \bar d=\mu\odot\dot q .$$

These are the stage-2 formulas with $-\lambda$ replaced by $+\mu$, plus the direct $M\ddot q$ terms. Stages 3–4 (§8.5–8.6) are then identical.

### 8.8 Total loss

$$\mathcal L=\mathcal L_{fwd}+\lambda_{inv}\,\mathcal L_{inv}\quad(\text{DeLaN}),\qquad \mathcal L=\mathcal L_{fwd}\quad(\text{MLP}).$$

**Choosing $\lambda_{inv}$.** The candidates were $\{0,\ 0.1,\ 1\}$. The rule, fixed in advance, was the lowest mean validation loss over A20 and B20 at seed 0:

| | λ = 0 | λ = 0.1 | λ = 1 |
|---|---|---|---|
| A20 | 1.04×10⁻⁷ | 9.1×10⁻⁸ | 7.9×10⁻⁸ |
| B20 | 1.94×10⁻⁷ | 2.23×10⁻⁷ | 1.84×10⁻⁷ |
| mean | 1.49×10⁻⁷ | 1.57×10⁻⁷ | **1.31×10⁻⁷** |

$\lambda_{inv}=1$ won by 12 % on one seed, and the ordering is not monotone, so the gain is **not shown to be significant** (ISSUES T2). The inverse loss also doubles DeLaN's cost per step. *Source: `results/p3_select.json`.*

---

## 9. Optimisation and the training protocol

Code: [cartpole/train.py](cartpole/train.py), [scripts/p3_train.py](scripts/p3_train.py).

### 9.1 Minibatches

At every step, 512 row indices are drawn **with replacement** from the training rows (`torch.randint`), using a generator seeded by the run seed.

### 9.2 Gradient clipping

Let $G$ be the vector of all parameter gradients. If $\lVert G\rVert_2>10$, then
$$G\leftarrow G\cdot\frac{10}{\lVert G\rVert_2}.$$

The direction is kept and the length capped. This guards against the $1/\mu_{min}(M)$ spikes of §8.3.

### 9.3 Adam

PyTorch defaults are used: $\beta_1=0.9$, $\beta_2=0.999$, $\varepsilon_{A}=10^{-8}$. At step $t$, for each parameter $p$ with gradient $G_t$:
$$m_t=\beta_1m_{t-1}+(1-\beta_1)G_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)G_t^2,$$
$$\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad \hat v_t=\frac{v_t}{1-\beta_2^t},\qquad p\leftarrow p-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon_A}.$$

- The bias corrections undo the zero initialisation of $m$ and $v$.
- Each parameter gets its own step size of roughly $\eta_t$, independent of its gradient scale.

### 9.4 Cosine learning-rate schedule

With $\eta_0=10^{-3}$, $\eta_{min}=10^{-5}$ and $T=30\,000$:
$$\eta_t=\eta_{min}+\tfrac12(\eta_0-\eta_{min})\Big(1+\cos\frac{\pi t}{T}\Big).$$

For example, $\eta_{10\,000}=0.75\times10^{-3}$. Section 9.7 explains why that number matters.

![Figure 9.1 — The cosine schedule. The shaded band is the 5000-step patience window after a best evaluation at 10k, where three DeLaN runs stopped (T3).](figures/guide/lr_schedule.svg)

*Figure 9.1 — The cosine schedule. The shaded band is the 5000-step patience window after a best evaluation at 10k, where three DeLaN runs stopped (T3).*

### 9.5 Budget, validation and early stopping

| setting | value | reason |
|---|---|---|
| steps | 30 000 for every run | equal compute; epochs are not comparable between N = 1 (~950 rows) and N = 20 |
| validation | every 500 steps, forward loss on the whole validation set | — |
| checkpoint | best validation loss kept | — |
| early stop | after 10 evaluations (5000 steps) without improvement | **ISSUES T3** |
| precision | float32 for training; float64 for every evaluation | round-off cannot pollute the drift test |
| seeds | 5 for N = 1; 3 for N = 5 and 20 | each seed changes both the episode subset and the initialisation |
| runs | regime A: (5 + 3 + 3) × 2 models = 22; regime B: (3 + 3) × 2 = 12; total 34 | — |

### 9.6 Phase 3 results: best validation loss

Median over seeds, with [min, max]:

| config | rows | MLP | DeLaN | MLP / DeLaN |
|---|---|---|---|---|
| A1 (5 seeds) | ~1000 | 2.7×10⁻³ [8.2×10⁻⁴, 3.6×10⁻²] | 6.4×10⁻⁵ [3.1×10⁻⁵, 6.0×10⁻⁴] | 43× |
| A5 | 4800 | 1.1×10⁻⁵ [8.0×10⁻⁶, 1.9×10⁻⁵] | 1.8×10⁻⁷ [4.8×10⁻⁸, 3.8×10⁻⁶] | 60× |
| A20 | 19 170 | 7.1×10⁻⁶ [6.6×10⁻⁶, 8.9×10⁻⁶] | 4.5×10⁻⁷ [7.9×10⁻⁸, 1.2×10⁻⁶] | 16× |
| B5 | 12 700 | 6.2×10⁻⁵ [2.8×10⁻⁵, 8.0×10⁻⁵] | 2.3×10⁻⁶ [1.7×10⁻⁷, 9.8×10⁻⁶] | 27× |
| B20 | 48 835 | 2.5×10⁻⁵ [2.2×10⁻⁵, 2.6×10⁻⁵] | 1.8×10⁻⁷ [1.8×10⁻⁷, 2.9×10⁻⁶] | 140× |

*Source: `results/p3_training.json`.*

- DeLaN's seeds spread much more widely, up to 79× (A5). The MLP spreads at most 2.9× outside A1.
- Most N ≥ 5 runs reached their best checkpoint at 29–30 k steps. The **step budget**, not convergence, sets their final accuracy.
- Regime-B validation contains harder states, so A and B losses are not comparable with each other.

![Figure 9.2 — Training and validation curves of the Phase 3 grid (scripts/p3_structure.py).](figures/p3_training_curves.png)

*Figure 9.2 — Training and validation curves of the Phase 3 grid (scripts/p3_structure.py).*

### 9.7 ISSUES T3: early stopping during loss spikes (open)

**Evidence.**
- Three DeLaN runs stopped at 14.5–15 k steps during a run of loss spikes: B5 seeds 1 and 2, B20 seed 1.
- At that point the learning rate was still about $0.75\times10^{-3}$ (§9.4), and patience is only 10 evaluations.
- Their losses are 10–60× above the DeLaN seeds that ran the full 30 000 steps.

**Direction of the bias.** It works **against DeLaN**, so the comparison is conservative.

**Proposed fix.** Remove early stopping, train the full budget and keep the best checkpoint.

**What pr-2 found.** Across 8 metrics × 5 configurations, the *worst* DeLaN seed still beats the *best* MLP seed in 36 of 40 cells. T3 therefore affects seed-spread claims only.

---

## 10. Reading physics out of a trained DeLaN

Code: [scripts/p3_structure.py](scripts/p3_structure.py). Results: `results/p3_identification.json`.

### 10.1 One-basis least squares

To fit a learned function $y(\theta)$ to $c\cdot\beta(\theta)$ on a basis function $\beta$, minimise $\sum_k(y_k-c\beta_k)^2$. Setting the derivative to zero gives
$$\hat c=\frac{\beta^\top y}{\beta^\top\beta},\qquad \text{relative residual}=\frac{\mathrm{rms}(y-\hat c\beta)}{\mathrm{rms}(y)} .$$

The sums run over the **training angles of that run**, so only states the model was trained on count.

| learned quantity | basis $\beta$ | gives | true value |
|---|---|---|---|
| $M_{11}(\theta)$ | 1 (mean) | $m_c+m_p$ | 1.1 kg |
| $M_{12}(\theta)$ | $\cos\theta$ | $m_pl$ (**inertial**) | 0.05 kg m |
| $M_{22}(\theta)$ | 1 (mean) | $J$ | 0.0344246 kg m² |
| $V'(\theta)$ | $-g\sin\theta$ | $m_pl$ (**gravitational**) | 0.05 kg m |

**Why these choices.**
- **Two independent estimates of $m_pl$.** One comes from the inertia network and one from the potential network. Their agreement is a physics consistency check that an MLP cannot offer.
- **Fit $V'$, not $V$.** $V$ has a free constant (§7.10); $V'$ does not.
- **No free constant in the $M_{12}$ fit.** In regime A, $\cos\theta\approx-1$ everywhere, so a constant and $\cos\theta$ would be almost collinear.

### 10.2 Results

Relative error $\lvert\hat c/c_{true}-1\rvert$, median over seeds, fitted on the training angles. The full-circle fit is in brackets. *Source: pr-2 RESULTS, from `results/p3_identification.json`.*

| config | $M_t$ | $m_pl$ inertial | $J$ | $m_pl$ gravitational | inertial / gravitational − 1 |
|---|---|---|---|---|---|
| A1 | 1.7×10⁻³ (7.2×10⁻³) | 2.5×10⁻² (2.0×10⁻¹) | 2.6×10⁻² (5.0×10⁻²) | 2.6×10⁻² (2.0×10⁻²) | 1.1×10⁻³ |
| A5 | 1.4×10⁻⁵ (2.3×10⁻³) | 1.8×10⁻⁴ (2.6×10⁻²) | 1.0×10⁻⁴ (1.1×10⁻²) | 1.9×10⁻⁴ (1.5×10⁻²) | 5.4×10⁻⁵ |
| A20 | 1.4×10⁻⁵ (2.0×10⁻³) | 1.1×10⁻⁴ (4.1×10⁻²) | 4.4×10⁻⁵ (2.3×10⁻²) | 3.4×10⁻⁵ (2.4×10⁻²) | 8.9×10⁻⁵ |
| B5 | 1.7×10⁻⁴ (1.8×10⁻⁴) | 4.2×10⁻³ (3.9×10⁻³) | 3.8×10⁻³ (3.4×10⁻³) | 1.9×10⁻³ (1.9×10⁻³) | 1.4×10⁻³ |
| B20 | 1.4×10⁻⁵ (5.2×10⁻⁵) | 4.8×10⁻⁴ (3.2×10⁻⁴) | 3.6×10⁻⁴ (2.7×10⁻⁴) | 8.5×10⁻⁵ (9.6×10⁻⁵) | 5.5×10⁻⁴ |

**Reading the table.**
- Inside its support, DeLaN identifies $M_t$, $m_pl$ and $J$ to 10⁻⁵–10⁻⁴ (A5, A20).
- Over the full circle, regime A degrades to 2–4 %, because it never saw upright. Regime B is uniform.
- **Damping is not identified.** The learned $b_x$ is 6×10⁻⁶–2×10⁻⁵ against a true 5×10⁻⁴; it moved *away* from its 10⁻⁴ initialisation. This is P5 in action (ISSUES E3).

![Figure 10.1 — Learned M₁₁, M₁₂, M₂₂ and V(θ) − V(π) against the truth over θ ∈ [−π, π], regimes A20 and B20, training support shaded (scripts/p3_structure.py).](figures/p3_learned_structure.png)

*Figure 10.1 — Learned M₁₁, M₁₂, M₂₂ and V(θ) − V(π) against the truth over θ ∈ [−π, π], regimes A20 and B20, training support shaded (scripts/p3_structure.py).*

---

## 11. Open-loop evaluation: metric definitions and results

Code: [scripts/p4_eval.py](scripts/p4_eval.py) on master (torch); `scripts/p4_eval.py` and `cartpole/npdyn.py` on pr-2 (numpy). Every model runs in **float64** through the same RK4 at $h=0.01$. Rail rows are always excluded.

### 11.1 One-step error

For a set of rows $\mathcal R$ and axis $j$:
$$\mathrm{nRMSE}_j(\mathcal R)=\frac{1}{\sigma_j}\sqrt{\frac1{|\mathcal R|}\sum_{i\in\mathcal R}(\hat{\ddot q}_{ij}-\ddot q_{ij})^2}.$$

The two implementations normalise differently:
- **pr-2.** $\sigma_j$ is the std over *all* test rows (4.80 m/s², 9.66 rad/s²), one constant for every region, so regions can be compared. Tables report $\sqrt{(\mathrm{nRMSE}_{\ddot x}^2+\mathrm{nRMSE}_{\ddot\theta}^2)/2}$.
- **master.** $\sigma_j$ is the std of each test pool, and tables report the $\ddot\theta$ axis.

**Regions.**

| region | rule |
|---|---|
| hanging | $\cos\theta<-0.8$ |
| mid | between hanging and upright |
| upright | $\cos\theta>0.8$ |
| balance | S_test rows |
| OOR-angle | E_test rows with $\cos\theta>0$ |
| OOR-velocity | E_test rows with $\cos\theta<-0.8$ and $\lvert\dot\theta\rvert>5.29$ |
| in / out of support | §4.7, using *that model's own* training rows |

Hanging dominates the data (61 % of R_train has $\cos\theta<-0.95$), so an overall average alone would hide region-wise failures (ISSUES D4).

### 11.2 Rollouts and valid-prediction time

**Windows.** Each window is 200 steps (2 s) long, and a new one starts every 25 steps. Windows touching a rail row are dropped, leaving 214 on R_test, 321 on E_test and 165 on S_test.

**Replay.** The recorded $\tau$ is replayed open loop, so every model sees exactly the plant's inputs.

![Figure 11.1 — Rollout windows: 200 steps each, a new start every 25 steps; red windows touch rail rows and are dropped.](figures/guide/rollout_windows.svg)

*Figure 11.1 — Rollout windows: 200 steps each, a new start every 25 steps; red windows touch rail rows and are dropped.*

**Error at horizon $T$**, per window, with $n_T$ steps:
$$e_\theta(T)=\sqrt{\frac1{n_T}\sum_{k=1}^{n_T}\mathrm{wrap}(\hat\theta_k-\theta_k)^2}.$$
- **Wrap** so that a full turn does not count as a $2\pi$ error.
- **Aggregate** with the median over windows, then the median over seeds. Near upright, errors grow like $e^{3.9t}$, so a few windows would dominate any mean.

**Valid-prediction time (VPT).** The first $t$ with $\lvert\mathrm{wrap}(\Delta\theta)\rvert>0.1$ rad, capped at 2 s and averaged over windows. Unlike RMSE, it degrades gracefully after a model diverges. It saturates at the cap on R_test (ISSUES E4).

### 11.3 Energy drift

Use the U pool with $\tau=0$ and integrate for 1000 steps. The score uses the **true** energy along the **predicted** trajectory:
$$\Delta H=\max_{0\le t\le10\,\mathrm s}\frac{\lvert H_{true}(\hat s_t)-H_{true}(s_0)\rvert}{m_pgl},\qquad H_{true}=\tfrac12\dot q^\top M(\theta)\dot q+ag\cos\theta .$$

- **Why the true energy.** It is the only energy score that is fair to the MLP, which has no energy of its own.
- **The normaliser.** $m_pgl=0.4905$ J is the pole's natural energy scale.
- **DeLaN with $D=0$.** pr-2's main setting (learned $D$ in brackets) matches the undamped ground truth. Master's tables report DeLaN *with learned D*.

### 11.4 Why DeLaN's true-energy drift is bounded

Add and subtract DeLaN's own energy $H_\psi$:
$$H_{true}(\hat s_t)-H_{true}(s_0)=\underbrace{[H_{true}-H_\psi](\hat s_t)-[H_{true}-H_\psi](s_0)}_{\text{model mismatch}}+\underbrace{H_\psi(\hat s_t)-H_\psi(s_0)}_{\text{RK4 floor, }\approx10^{-6}\ \text{(§7.5)}} .$$

$V$ is free up to a constant $c$, so
$$\lvert\Delta H_{true}\rvert\le2\inf_c\sup_{\text{visited states}}\lvert H_{true}-H_\psi-c\rvert+\text{floor}.$$

This bound **does not grow with time**. The MLP has no conserved quantity, so its error can accumulate without bound.

**Measured.** DeLaN's drift of its own $H_\psi$ is 0.9–1.0×10⁻⁶ in the fast_rotating group: the RK4 floor, as predicted.

### 11.5 Extrapolation maps, inverse dynamics, compute

- **Heat map.** The one-step nRMSE per $(\theta,\dot\theta)$ cell, with the model's support contour drawn on it.
- **Error vs. distance.** The Chebyshev distance in bins (θ periodic) to the nearest supported bin, with error reported against it.
- **Inverse dynamics.** DeLaN's $\hat\tau_x$ is compared with the recorded $\tau_x$, and $\hat\tau_\theta$ should be 0.
- **Compute.** The wall time of one batched `qdd` call at batch 512.

### 11.6 Results

#### One-step nRMSE (pr-2; RMS over both axes, median over seeds)

| model | all | hanging | upright | balance | OOR-angle | OOR-velocity |
|---|---|---|---|---|---|---|
| MLP A1 | 4.6×10⁻¹ | 4.2×10⁻² | 8.5×10⁻¹ | 8.8×10⁻¹ | 5.4×10⁻¹ | 1.3×10⁻¹ |
| DeLaN A1 | 1.3×10⁻¹ | 2.4×10⁻³ | 2.4×10⁻¹ | 2.6×10⁻¹ | 1.1×10⁻¹ | 6.7×10⁻³ |
| MLP A20 | 1.4×10⁻¹ | 1.2×10⁻² | 2.7×10⁻¹ | 2.9×10⁻¹ | 1.4×10⁻¹ | 3.9×10⁻² |
| DeLaN A20 | 4.1×10⁻² | 5.2×10⁻⁴ | 7.7×10⁻² | 8.3×10⁻² | 3.9×10⁻² | 1.5×10⁻³ |
| MLP B20 | 2.3×10⁻³ | 1.8×10⁻³ | 1.8×10⁻³ | 1.4×10⁻³ | 3.0×10⁻³ | 4.2×10⁻³ |
| DeLaN B20 | 3.4×10⁻⁴ | 2.6×10⁻⁴ | 3.2×10⁻⁴ | 2.4×10⁻⁴ | 5.3×10⁻⁴ | 6.6×10⁻⁴ |
| thin rod | 2.4×10⁻² | 2.2×10⁻² | 1.5×10⁻² | 1.6×10⁻² | 2.7×10⁻² | 1.9×10⁻² |
| +1 % params | 9.6×10⁻³ | 1.1×10⁻² | 9.0×10⁻³ | 9.7×10⁻³ | 6.3×10⁻³ | 8.1×10⁻³ |

A5 and B5 follow the same pattern; they are in pr-2's RESULTS.

- DeLaN is lower in **every** region and configuration, by 3–54×.
- **OOR-velocity** (A20) shows the largest gap, 25×. This was expected: $\ddot q$ is exactly quadratic in $\dot q$, so DeLaN extrapolates in velocity by construction.
- **OOR-angle** (A20) shows 3.6×. This was "open" before running, because both models have to extrapolate in θ.

![Figure 11.4 — One-step error over the (θ, θ̇) plane with the training-support contour (master's Phase 4 evaluation).](figures/p4_oor_heatmap.png)

*Figure 11.4 — One-step error over the (θ, θ̇) plane with the training-support contour (master's Phase 4 evaluation).*

![Figure 11.5 — One-step error against distance to the training support (master's Phase 4 evaluation).](figures/p4_oor_distance.png)

*Figure 11.5 — One-step error against distance to the training support (master's Phase 4 evaluation).*

Master's numbers ($\ddot\theta$ only, per-pool std, `results/p4_tables.md`) agree in direction. For example, E_test OOR-velocity in A20 is MLP 2.61×10⁻² against DeLaN 1.84×10⁻³.

#### Rollout θ-RMSE [rad] at 1 s, and VPT [s] (pr-2)

| model | R 1 s | E 1 s | S 1 s | S 2 s | VPT E | VPT S |
|---|---|---|---|---|---|---|
| +1 % params | 1.7×10⁻³ | 6.9×10⁻³ | 1.2×10⁻² | 4.1×10⁻¹ | 1.92 | 1.34 |
| MLP A20 | 1.6×10⁻⁴ | 2.0×10⁻² | 7.3×10⁻¹ | 1.3 | 1.39 | 0.37 |
| DeLaN A20 | 1.1×10⁻⁴ | 1.2×10⁻² | 1.6×10⁻¹ | 1.2 | 1.57 | 0.69 |
| MLP B20 | 2.6×10⁻⁴ | 1.1×10⁻³ | 1.9×10⁻³ | 7.2×10⁻² | 1.99 | 1.73 |
| DeLaN B20 | 7.3×10⁻⁵ | 1.7×10⁻⁴ | 6.7×10⁻⁴ | 2.5×10⁻² | 2.00 | 1.93 |

- **DeLaN B20 beats the +1 % analytical model** on every pool and horizon.
- Near upright, every learned model degrades sharply between 1 s and 2 s, as the upright eigenvalue $\lambda=3.9$ s⁻¹ predicts.

![Figure 11.2 — Rollout error against horizon (master's Phase 4 evaluation, scripts/p4_eval.py).](figures/p4_rollout.png)

*Figure 11.2 — Rollout error against horizon (master's Phase 4 evaluation, scripts/p4_eval.py).*

#### Energy drift, $\max\lvert\Delta H_{true}\rvert/(m_pgl)$ (pr-2; worst state per group, median over seeds; DeLaN with $D=0$, learned $D$ in brackets)

| model | small | large | rotating | fast_rotating |
|---|---|---|---|---|
| analytical (= MuJoCo floor) | 5.1×10⁻⁹ | 8.5×10⁻⁸ | 2.2×10⁻⁷ | 1.0×10⁻⁶ |
| +1 % params | 3.7×10⁻⁴ | 8.0×10⁻³ | 8.3×10⁻³ | 8.4×10⁻³ |
| MLP A1 | 1.3×10⁻² | 1.1×10² | 1.6×10² | 2.5×10² |
| DeLaN A1 | 1.5×10⁻⁴ (1.2×10⁻³) | 4.0×10⁻² (4.6×10⁻²) | 5.9×10⁻² (8.1×10⁻²) | 1.8×10⁻¹ (2.4×10⁻¹) |
| MLP A20 | 1.2×10⁻³ | 8.5 | 9.2 | 10 |
| DeLaN A20 | 2.6×10⁻⁵ (3.6×10⁻⁴) | 4.8×10⁻² (4.8×10⁻²) | 6.8×10⁻² (7.3×10⁻²) | 1.9×10⁻¹ (2.1×10⁻¹) |
| MLP B20 | 1.9×10⁻³ | 1.7×10⁻² | 2.2×10⁻² | 2.2 |
| DeLaN B20 | 4.8×10⁻⁵ (2.6×10⁻⁴) | 4.5×10⁻⁴ (2.9×10⁻³) | 6.3×10⁻⁴ (4.3×10⁻³) | 2.2×10⁻³ (1.3×10⁻²) |

- DeLaN drifts 21–2800× less than the MLP.
- The regime-A MLPs blow up to 5–250 $m_pgl$ on the large and rotating groups, exactly where they never saw data.
- DeLaN's margin is by far the largest at N = 1: 2700× on "large", against 170–180× at N = 5 and 20.
- The learned $D$ makes DeLaN up to 23× worse, because the learned $D$ is wrong (§10.2).

![Figure 11.3 — Energy drift over 10 s of unforced motion (master's Phase 4 evaluation; its DeLaN runs keep the learned D).](figures/p4_energy.png)

*Figure 11.3 — Energy drift over 10 s of unforced motion (master's Phase 4 evaluation; its DeLaN runs keep the learned D).*

#### Inverse dynamics (DeLaN, pr-2)

| config | $\tau_x$ RMSE [N] | $\hat\tau_\theta$ RMS [N m] (should be 0) |
|---|---|---|
| A20 | 2.1×10⁻² | 1.8×10⁻² |
| B20 | 5.9×10⁻⁴ | 1.5×10⁻⁴ |

#### Compute per `qdd` call (batch 512, float64)

| backend | analytical | MLP | DeLaN |
|---|---|---|---|
| master (torch) | 158 µs | 1758 µs | 3625 µs |
| pr-2 (numpy) | 26 µs | 2479 µs | 4788 µs |

#### Data efficiency

- **Energy drift.** DeLaN's advantage is largest at N = 1.
- **One-step error.** The margin is 3.7× at N = 1, 5.8× at N = 5 and 3.4× at N = 20.
- From N = 5 to N = 20 neither model improves much, which again points to the 30 000-step budget as the limit (§9.6).

![Figure 11.6 — Data efficiency: metrics against N = 1, 5, 20 episodes, mean ± std over seeds (master's Phase 4 evaluation).](figures/p4_data_efficiency.png)

*Figure 11.6 — Data efficiency: metrics against N = 1, 5, 20 episodes, mean ± std over seeds (master's Phase 4 evaluation).*

---

## 12. Closed-loop control: MPPI, LQR and the PID baseline

Code: [cartpole/mppi.py](cartpole/mppi.py) (master, torch), [cartpole/mppi_np.py](cartpole/mppi_np.py) (pr-2's numpy version, copied unchanged into `pid-baseline-changed-plant`), [cartpole/closedloop.py](cartpole/closedloop.py), [cartpole/pid.py](cartpole/pid.py).

### 12.1 The control problem

Start from hanging and reach a "balanced" state, $\lvert\mathrm{wrap}\,\theta\rvert<0.2$ and $\lvert\dot\theta\rvert<1$, then hold it, without touching the rail.

**The same MPPI controller is used with every model**, and the model only enters through `qdd` inside the planner's rollouts. This is a fair test because MPPI needs nothing from a model except a forward simulator.

![Figure 12.1 — One MPPI iteration. Only step 2 touches the model.](figures/guide/mppi_loop.svg)

*Figure 12.1 — One MPPI iteration. Only step 2 touches the model.*

### 12.2 MPPI, derived from first principles

**Setup.** Planning horizon $H=75$ steps of $\Delta t_{plan}=0.02$ s, i.e. 1.5 s, about one pendulum period. A control sequence is $V=(v_0,\dots,v_{H-1})$, and $S(V)$ is the cost of rolling the model out under $V$ (§12.3).

**Step 1: the free energy and its variational bound.** Let $p$ be a base distribution over sequences, and $\lambda>0$ a temperature. Define the free energy
$$\mathcal F=-\lambda\log\mathbb E_{V\sim p}\big[e^{-S(V)/\lambda}\big].$$

For any distribution $q$ (absolutely continuous w.r.t. $p$), rewrite the expectation under $q$ and apply Jensen's inequality ($-\log$ is convex):
$$\mathcal F=-\lambda\log\mathbb E_q\Big[e^{-S/\lambda}\frac pq\Big]\le\mathbb E_q[S]+\lambda\,\mathrm{KL}(q\Vert p).$$

The right-hand side is "expected cost + λ × how far we move from $p$". It is minimised, with equality, by
$$q^*(V)=\frac{p(V)\,e^{-S(V)/\lambda}}{\mathbb E_p[e^{-S/\lambda}]}.$$

**Step 2: project onto Gaussians we can execute.** Restrict the controller to $q_U=\mathcal N(U,\Sigma)$ and choose $U$ to minimise $\mathrm{KL}(q^*\Vert q_U)$:
$$\mathrm{KL}(q^*\Vert q_U)=\text{const}+\tfrac12\mathbb E_{q^*}\big[(V-U)^\top\Sigma^{-1}(V-U)\big]\ \Rightarrow\ U^*=\mathbb E_{q^*}[V].$$

**Step 3: importance sampling from the current plan.** Sample $V_k=U+\varepsilon_k$ with $\varepsilon_k\sim\mathcal N(0,\Sigma)$, i.e. from $q_U$. Then
$$U^*=\mathbb E_{q_U}\Big[V\frac{q^*(V)}{q_U(V)}\Big],\qquad \frac{q^*}{q_U}\propto e^{-S/\lambda}\frac{p}{q_U}.$$

With the base $p=\mathcal N(0,\Sigma)$ (no control):
$$\frac{p(V)}{q_U(V)}=\exp\big(-\tfrac12V^\top\Sigma^{-1}V+\tfrac12\varepsilon^\top\Sigma^{-1}\varepsilon\big)=\exp\big(-U^\top\Sigma^{-1}\varepsilon-\tfrac12U^\top\Sigma^{-1}U\big).$$

The last factor is the same for every sample, so it cancels on normalisation. The self-normalised estimate is
$$\boxed{w_k=\frac{\exp\big(-\tfrac1\lambda[S_k-\min_jS_j]-\gamma\,U^\top\Sigma^{-1}\varepsilon_k\big)}{\sum_j(\cdot)},\qquad U\leftarrow U+\sum_kw_k\varepsilon_k}$$

- Theory gives $\gamma=1$.
- Subtracting $\min S$ only stabilises the exponent; it changes no weight.

![Figure 12.2 — The MPPI update in one dimension (illustrative): samples from q_U are reweighted by e^(−S/λ), and the plan moves to the mean of q*.](figures/guide/mppi_update.svg)

*Figure 12.2 — The MPPI update in one dimension (illustrative): samples from q_U are reweighted by e^(−S/λ), and the plan moves to the mean of q*.*

**Step 4: the control-cost term, and why the project sets γ = 0 (ISSUES C2).** The term $\gamma U^\top\Sigma^{-1}\varepsilon_k=\gamma\sum_tU_t\varepsilon_{k,t}/\sigma^2$ enters the logits **independently of λ**.
- With σ = 0.5 and H = 75 it spans about ±40 nats, which swamps the path-cost differences.
- It pulled $U$ towards 0, and the swing-up never started. With γ = 1, the analytical model got 0/10 on every one of 10 configurations tried (`results/p5_tuning_v1_ctrlcost1.csv`).
- With γ = 0 the defaults passed 10/10 at the first try (`results/p5_tuning.csv`).

**Interpretation of γ = 0.** It amounts to taking the base distribution $p=q_U$, the current plan itself, instead of "zero control". The KL term then regularises towards the previous plan, like a trust region. Control effort is still penalised through the $0.1u^2$ stage cost.

### 12.3 The cost

Stage cost and total cost (both implementations):
$$c(s,u)=10(1-\cos\theta)+x^2+\Big(\frac{\dot x}{2}\Big)^2+\Big(\frac{\dot\theta}{5}\Big)^2+0.1u^2+10^3\,\mathrm{relu}(\lvert x\rvert-1.6)^2,$$
$$S_k=\sum_{t=0}^{H-1}c(s_{k,t},u_{k,t})+10\,c(s_{k,H},0).$$

- **Bryson-style weights.** Each term is $O(1)$ at its acceptable deviation: $1-\cos\theta\in[0,2]$, $\lvert x\rvert\sim1$ m, $\lvert\dot x\rvert\sim2$ m/s, $\lvert\dot\theta\rvert\sim5$ rad/s.
- **Barrier.** It keeps 0.2 m of margin to a rail that no model knows about (ISSUES A2).
- **Divergence.** Diverged rollouts (NaN or ∞) get the worst possible cost.

### 12.4 Exploration noise: AR(1)

$$\varepsilon_{k,t}=a\,\varepsilon_{k,t-1}+\sqrt{1-a^2}\,\sigma\,n_{k,t},\qquad a=0.8,\ \sigma=0.5\ (=5\text{ N}),\ n\sim\mathcal N(0,1).$$

- The stationary variance is $\sigma^2$, by the same argument as the OU noise in §4.4.
- The autocorrelation is $a^{\lvert k\rvert}$, with correlation time $-\Delta t_{plan}/\ln a=0.090$ s. This gives smooth forces.
- Strictly, $\Sigma$ is then not $\sigma^2I$. The control-cost term in §12.2 uses $\sigma^{-2}I$ anyway, but at γ = 0 this does not matter.

**Clipping.** $U_k=\mathrm{clip}(U+\varepsilon_k,-1,1)$.
- pr-2 then uses the *effective* perturbation $\varepsilon_k\leftarrow U_k-U$, so the update never pushes $U$ outside its bounds.
- master uses the raw $\varepsilon_k$ and clamps $U$ after the update.

### 12.5 Temperature by an effective-sample-size target

Kish's effective sample size,
$$\mathrm{ESS}=\frac{1}{\sum_kw_k^2}\in[1,K],$$
runs from 1 as $\lambda\to0$ (all weight on the best sample) to $K$ as $\lambda\to\infty$ (a uniform average).

Each step, λ is found by bisection on $\log\lambda$ so that $\mathrm{ESS}\in[0.1K,0.2K]=[51,102]$ for $K=512$.

**Why.** A fixed λ either collapses onto one sample when the cost spread is large, or averages everything when the spread is small. Targeting ESS keeps the estimator's bias–variance balance the same throughout swing-up and balance, with no hand-tuned temperature.

### 12.6 Execution loop and warm start

1. Plan with K = 512 rollouts in one batched RK4 pass, at $\Delta t_{plan}=0.02$ s.
2. Apply $U_0$.
3. Shift $U$ by one planning step, repeating the last entry, so the next plan starts from the previous one.

The timing differs between the branches (ISSUES C1):
- **master** calls the controller at 100 Hz and shifts every second call.
- **pr-2** replans at 50 Hz and holds $u$ for two simulator steps.

Both make the warm-start shift match real time.

### 12.7 LQR hand-over near upright (master only)

**Gain from the model under test.** Linearise *that model's* `qdd` at upright, $s=0,\ u=0$.
- master uses autograd Jacobians; pr-2 uses central differences.
- Solve the Riccati equation of §4.5 with the same Bryson weights.
- Reject the gain if the closed loop is not stable, e.g. for a model that never saw upright.

So **the feedback gain also comes only from the learned model.**

**Switching with hysteresis.**
- MPPI → LQR when $\lvert\theta\rvert<0.3$, $\lvert\dot\theta\rvert<2$ and $\lvert x\rvert<1.6$.
- LQR → MPPI when $\lvert\theta\rvert>0.6$ or $\lvert\dot\theta\rvert>4$.

pr-2 implements the hand-over but disables it (`lqr = False`), so that the model under test drives every control step.

![Figure 12.3 — Swing-up and balance modes with hysteresis. MPPI's LQR hand-over and the PID baseline use the same switching box.](figures/guide/modes.svg)

*Figure 12.3 — Swing-up and balance modes with hysteresis. MPPI's LQR hand-over and the PID baseline use the same switching box.*

**Why the "wrong-looking" positive $x$ gain.** $u=+1.00x+\dots$ pushes the cart *further* from the centre. The cart-pole is non-minimum phase in $x$. Eliminate θ from the linearised equations at upright to get the transfer function from force to cart position:
$$\frac{X(s)}{F(s)}=\frac{Js^2-ag}{s^2\big[(M_tJ-a^2)s^2-M_tag\big]}.$$
- It has a **right-half-plane zero** at $s=+\sqrt{ag/J}=3.775$ s⁻¹.
- So to bring the cart back, the controller first moves it away. The pole then leans towards the centre, and the angle loop carries the cart home.

### 12.8 Making the planners fast (pr-2)

One plan needs $H\times4=300$ batched model calls of size K = 512.

**DeLaN as a lookup table in θ.** $M$, $M'$ and $V'$ depend on θ alone, so a trained DeLaN is just 7 periodic scalar functions of θ plus 2 damping constants.
- They are sampled once on $n=8192$ points and interpolated linearly.
- **Error bound.** On an interval $[\theta_0,\theta_1]$ of width $h$, linear interpolation has error $f(\theta)-p(\theta)=\tfrac12f''(\xi)(\theta-\theta_0)(\theta-\theta_1)$. The product's magnitude peaks at $h^2/4$ at the midpoint, so $\lvert f-p\rvert\le\tfrac{h^2}{8}\max\lvert f''\rvert$ with $h=2\pi/n$.
- **Measured.** $2\times10^{-7}$ of the $\ddot q$ std, about 1000× below DeLaN's own error.
- $\dot q$ and $\tau$ still enter through the exact Euler–Lagrange algebra.

The MLP takes 6 inputs and cannot be tabulated this way. This is a practical benefit of the structured model.

### 12.9 Scoring, Wilson intervals and results

**Definitions** (fixed in PLAN before running).
- **balanced:** $\lvert\mathrm{wrap}\,\theta\rvert<0.2$ and $\lvert\dot\theta\rvert<1$.
- **time-to-balance:** the first $t$ from which "balanced" holds for 2 s.
- **success:** a time-to-balance exists within 10 s, and the rail limit never became active.
- **held to end** (pr-2, added after seeing the data, ISSUES E5): success *and* balanced over the whole final 2 s.

**Wilson 95 % interval.** Solve $\lvert\hat p-p\rvert\le z\sqrt{p(1-p)/n}$ for $p$. Squaring gives a quadratic in $p$:
$$p^2(1+\tfrac{z^2}{n})-p(2\hat p+\tfrac{z^2}{n})+\hat p^2=0\ \Rightarrow\ p_\pm=\frac{\hat p+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}} .$$

With $n=20$: 20/20 gives [0.84, 1.00], 18/20 gives [0.70, 0.97], and 8/20 gives [0.22, 0.61].

**Protocol.**
- Tuning used **only** the analytical model, on seeds 100–109, and the configuration was then frozen (`results/p5_mppi_config.json`).
- Evaluation uses env seeds 0–19.
- Each learned model uses the seed with the best validation loss.

#### master: MuJoCo plant, MPPI + LQR hand-over (`results/p5_closed_loop.json`)

| model | success | Wilson 95 % | median time-to-balance | mean max $\lvert x\rvert$ | mean return | ms per control step |
|---|---|---|---|---|---|---|
| analytical | 20/20 | [0.84, 1.00] | 1.66 s | 0.74 m | 870.5 | 10.5 |
| thin rod | 20/20 | [0.84, 1.00] | 1.62 s | 0.73 m | 870.4 | 9.6 |
| DeLaN-B20 | 20/20 | [0.84, 1.00] | 1.66 s | 0.74 m | 870.6 | 355 |
| MLP-B20 | 20/20 | [0.84, 1.00] | 1.66 s | 0.74 m | 870.2 | 167 |
| PID baseline (§12.10) | 20/20 | [0.84, 1.00] | 1.56 s | 1.31 m | — | 0.0014 |

![Figure 12.4 — Closed-loop success with Wilson 95 % intervals (master's Phase 5, scripts/p5_mppi.py).](figures/p5_success.png)

*Figure 12.4 — Closed-loop success with Wilson 95 % intervals (master's Phase 5, scripts/p5_mppi.py).*

![Figure 12.5 — θ, x and u against time for one seed per model (master's Phase 5).](figures/p5_trajectories.png)

*Figure 12.5 — θ, x and u against time for one seed per model (master's Phase 5).*

![Figure 12.6 — Time to balance per model (master's Phase 5).](figures/p5_time_to_balance.png)

*Figure 12.6 — Time to balance per model (master's Phase 5).*

#### pr-2: analytical plant (= MuJoCo off the rail), MPPI only, no LQR

| model | success | held to end | Wilson (held) | balanced after first balance | median TTB | max $\lvert x\rvert$ | return | ms per plan |
|---|---|---|---|---|---|---|---|---|
| analytical | 20/20 | 20/20 | [0.84, 1.00] | 1.000 | 1.97 s | 0.94 | 848 | 13.1 |
| thin rod | 20/20 | 20/20 | [0.84, 1.00] | 1.000 | 1.93 s | 0.93 | 852 | 11.7 |
| DeLaN-B20 | 20/20 | 20/20 | [0.84, 1.00] | 1.000 | 1.97 s | 0.94 | 848 | 32.0 |
| MLP-B20 | 20/20 | 20/20 | [0.84, 1.00] | 1.000 | 1.99 s | 0.93 | 847 | 285 |
| **DeLaN-A20** | 20/20 | **20/20** | **[0.84, 1.00]** | 1.000 | 1.99 s | 0.93 | 848 | 31.1 |
| **MLP-A20** | 20/20 | **8/20** | **[0.22, 0.61]** | 0.674 | 2.19 s | 1.54 | 638 | 280 |

**What the closed loop shows.**
- **Under the planned criterion, every model succeeds 20/20.** With n = 20 the intervals are all [0.84, 1.00], so this metric separates nothing.
- **The stricter "held to end" separates the regime-A models.** Both were trained only on hanging data. DeLaN-A20 holds 20/20, while MLP-A20 balances, falls, swings up again and holds only 8/20. The Wilson intervals are disjoint. This is the one statistically supported closed-loop difference.
- **DeLaN-A20 matches the analytical model** in closed loop (return 848 vs 848), even though it never saw a state above horizontal.
- **With regime-B data**, both learned models match the analytical model.
- **Real time.** The 50 Hz budget is 20 ms. Only the analytical model fits it in single-threaded numpy. DeLaN through its θ table needs 32 ms, and the MLP 285 ms.

### 12.10 Baseline 3: the model-free PID controller

Code: [cartpole/pid.py](cartpole/pid.py), [scripts/p5_pid.py](scripts/p5_pid.py). It uses no model and no physical parameter, only the measured state and the control period.

**Why PID alone cannot swing up.** From hanging the angle error is about π. A linear law just saturates and drives the cart into the rail. So the baseline has two modes.

**Mode 1: swing-up by amplitude feedback.** For a frictionless pendulum, the energy above hanging at swing amplitude $A$ (the angle from hanging at a turning point, where $\dot\theta=0$) is
$$E-E_{hang}=ag(1-\cos A).$$
Reaching upright needs $2ag$, so the normalised **energy deficit** is
$$d=\frac{2ag-ag(1-\cos A)}{2ag}=\frac{1+\cos A}{2}\in[0,1].$$

It is measured from the observed amplitude, so no $J$, $m_pl$ or gear is needed. The amplitude is reset at each turning point, where $\dot\theta$ changes sign. The law is
$$u=\mathrm{clip}\Big(-k_E(d-d_{ref})\tanh\frac{\dot\theta\cos\theta}{w}-k_{cx}x-k_{cv}\dot x\Big).$$

Since $\dot E_p=-a\cos\theta\,\dot\theta\,\ddot x$ (§4.4), pushing against $\dot\theta\cos\theta$ adds energy while $d>d_{ref}$ and brakes once it overshoots. As $w\to0$, the tanh becomes a sign switch: bang-bang pumping.

![Figure 12.7 — The PID swing-up infers its energy deficit d = (1 + cos A)/2 from the measured swing amplitude A, with no physical parameters.](figures/guide/pid_amplitude.svg)

*Figure 12.7 — The PID swing-up infers its energy deficit d = (1 + cos A)/2 from the measured swing amplitude A, with no physical parameters.*

**Mode 2: balance with two PID loops**, entered in the same box as MPPI's LQR hand-over, with the same hysteresis:
$$u=K_p^\theta\theta+K_i^\theta\!\int\!\theta+K_d^\theta\dot\theta\;+\;K_p^xx+K_i^x\!\int\!x+K_d^x\dot x .$$

- **All gains are positive.** This is the same sign structure as the LQR, $u=1.00x+8.60\theta+1.34\dot x+2.14\dot\theta$ (§4.5 and §12.7).
- **Derivative terms** act on the measured rates, so there is no derivative kick.
- **Anti-windup.** Conditional integration (frozen while the output saturates in the same direction), a clamp on each integral contribution (0.5 in $u$ units), and a reset on entering balance mode.

**Tuning, in MuJoCo, on seeds disjoint from evaluation.**
1. **Balance.** Random search, then coordinate refinement, over the six gains. Candidates run for 8 s from 60 fixed starts in the catch box. Half the starts carry a constant actuator bias $b\sim U(\pm0.1)$, which only the integral terms remove; a PD loop would leave the cart offset by $-b/K_p^x$.
   - Rank first by starts held, then by cost $\int_0^8(\theta^2+0.1x^2+0.01u^2)dt+10\int_5^8(\theta^2+x^2)dt$.
   - Result: 54/60 held, from 1649 candidates.
2. **Swing-up.** With the balance gains frozen, random search over $(k_E,d_{ref},k_{cx},k_{cv},w)$ on seeds 100–109. Rank by successes, then a rail margin of max $\lvert x\rvert\le1.4$, then time-to-balance. 601 candidates were tried.

**Frozen gains** (`results/p5_pid_config.json`):
- Pole: $K_p^\theta=13.34$, $K_i^\theta=0.17$, $K_d^\theta=3.15$.
- Cart: $K_p^x=2.31$, $K_i^x=0.036$, $K_d^x=1.85$.
- Swing-up: $k_E=6.93$, $d_{ref}=0.091$, $w=0.027$.

**Result** (`results/p5_pid.json`).
- 20/20 successes, Wilson [0.84, 1.00], median time-to-balance 1.56 s, no rail contact.
- But the mean max $\lvert x\rvert$ is 1.31 m, against 0.74 m for MPPI, so it uses far more of the rail.
- It costs microseconds per step.

The baseline shows that, on the nominal plant, a well-tuned classical controller matches MPPI's success rate. Section 13 asks what happens when the plant changes.

---

## 13. Phase 6: a changed plant

Code: [scripts/p6_adapt.py](scripts/p6_adapt.py), `params.modify_plant`. Note: [docs/PART6_PID_AND_CHANGED_PLANT.md](docs/PART6_PID_AND_CHANGED_PLANT.md). Results: `results/p6_adapt.json`, `results/p6_training.json`. All of it is on branch `pid-baseline-changed-plant`, and the results are final (`61f428f`).

**Answer first.** When the pole becomes 2× or 3× longer, the frozen PID gains and MPPI with the old equations both fail every episode. MPPI with a DeLaN re-learned from 200 s of random pushing swings up 20/20 on both plants, within 0.1 s of MPPI with the exact new equations. An MLP of the same size, trained on the same data with the same budget, manages only 0/20 (×2) and 9/20 (×3).

### 13.1 The plants

`pole_l` = $s$ scales the pole uniformly: the COM distance $l\to sl$ and the inertia about the COM $I_c\to s^2I_c$. Mass, cart and motor are unchanged. Then
$$a\to s\,a,\qquad J\to s^2J,\qquad \omega^2=\frac{agM_t}{M_tJ-a^2}\to\frac{s\,agM_t}{s^2(M_tJ-a^2)}=\frac{\omega^2}{s}.$$


![Figure 13.1 — The three plants to scale, with their hanging frequency and period (computed).](figures/guide/changed_plant.svg)

*Figure 13.1 — The three plants to scale, with their hanging frequency and period (computed).*

| plant | $s$ | $l$ [m] | $J$ [kg m²] | $\omega$ [rad/s] | period [s] |
|---|---|---|---|---|---|
| standard | 1 | 0.5 | 0.0344 | 3.906 | 1.609 |
| long2 | 2 | 1.0 | 0.1377 | 2.762 | 2.275 |
| long3 | 3 | 1.5 | 0.3098 | 2.255 | 2.786 |

- The upright instability rate drops by the same factor $1/\sqrt s$.
- Upright needs $2ag$, which grows by $s$, so the swing-up needs more energy.
- The pump's phase and timing change, and a PID tuned for $\omega=3.9$ is mistuned here.

### 13.2 Protocol

**Controllers.** All of them run on the changed plant in MuJoCo, with frozen settings: the PID gains from §12.10 and the MPPI configuration from Phase 5. Only the model inside MPPI differs, and the LQR hand-over gain is recomputed from each model.

| name | model inside |
|---|---|
| PID | none; gains frozen |
| MPPI + standard-plant equations | the exact equations of the **old** plant (the model-based analogue of frozen gains) |
| MPPI + exact changed-plant equations | perfect identification |
| MPPI + re-learned DeLaN | trained on the changed plant's data, planned through the θ table (§12.8) |
| MPPI + re-learned MLP | trained on the same data, planned with its torch model (it takes 6 inputs, so it cannot be tabulated) |

**Data.** Regime A only: 20 training and 5 validation episodes of random pushing on the changed plant.
- Random pushing needs no controller, so the models get no knowledge of the new plant beyond the data.
- The pole never goes more than 1.04 rad (×2) or 1.10 rad (×3) from hanging, so the models must extrapolate to upright.

**Training.** The Phase 3 recipe: 30 000 Adam steps, λ_inv = 1, seeds 0–2, best seed by validation loss.

| plant | DeLaN best val. loss (seed) | MLP best val. loss (seed) |
|---|---|---|
| ×2 | 3.8×10⁻⁷ (s1) | 1.7×10⁻⁶ (s0) |
| ×3 | 1.8×10⁻⁷ (s2) | 2.0×10⁻⁶ (s2) |

On the validation set, DeLaN is 4–11× lower than the MLP. That is a far smaller gap than in closed loop, because validation data also stays near hanging. *Source: `results/p6_training.json`.*

### 13.3 Results

MuJoCo, env seeds 0–19 for every controller, Wilson 95 % intervals in brackets. "Ever balanced" counts episodes that met the balance criterion (held for 2 s) at some point, even if the rail was hit later. *Source: `results/p6_adapt.json`.*

| controller | pole ×2 | pole ×3 |
|---|---|---|
| PID, frozen gains | 0/20 [0.00, 0.16]; ever balanced 0; rail hit 20/20 | 0/20 [0.00, 0.16]; ever balanced 0; rail hit 20/20 |
| PID balance loop alone (60 near-upright starts, 8 s) | held 30/60 | held **0/60** |
| MPPI + standard-plant equations | 0/20 [0.00, 0.16]; ever balanced 0 | 0/20 [0.00, 0.16]; ever balanced 0 |
| MPPI + exact changed-plant equations | 20/20 [0.84, 1.00]; median TTB 2.40 s | 20/20 [0.84, 1.00]; median TTB 4.35 s |
| **MPPI + re-learned DeLaN** | **20/20 [0.84, 1.00]; 2.32 s; no rail hit** | **20/20 [0.84, 1.00]; 4.40 s; no rail hit** |
| MPPI + re-learned MLP | 0/20 [0.00, 0.16]; ever balanced 8/20; rail hit 20/20 | 9/20 [0.26, 0.66]; 6.82 s; ever balanced 17/20; rail hit 11/20 |

Mean max |x| (rail at 1.8 m), ×2 / ×3: DeLaN 1.49 / 1.50 m, exact new equations 1.32 / 1.50 m, MLP 1.84 / 1.74 m.

**The headline differences are statistically supported.** On both plants DeLaN's interval [0.84, 1.00] is disjoint from the MLP's: [0.00, 0.16] on ×2, [0.26, 0.66] on ×3. It is also disjoint from the frozen PID's and the old equations' [0.00, 0.16].

![Figure 13.2 — Phase 6 swing-up success with Wilson 95 % intervals (scripts/p6_adapt.py).](figures/p6_adapt.png)

*Figure 13.2 — Phase 6 swing-up success with Wilson 95 % intervals (scripts/p6_adapt.py).*

**Reading the results.**
- **The frozen gains no longer stabilise the plant.** Even the balance loop alone, started near upright, holds only 30/60 starts on the ×2 pole and none on the ×3 pole. The full PID controller fails every episode and hits the rail every time.
- **The old physics fails in the same way.** MPPI with the standard plant's exact equations also fails every episode. So the improvement is not "MPPI vs PID": it comes from re-learning the model.
- **The re-learned DeLaN matches perfect knowledge**, from data that never lifts the pole above horizontal. Its times to balance are within 0.1 s of the exact new equations.
- **The re-learned MLP mostly fails, and how it fails is informative.**
  - It often gets the pole up: 8/20 and 17/20 episodes are balanced at some point.
  - But it does so late (6.8 s against 4.4 s for DeLaN on ×3), with the cart drifting to the rail (mean max |x| 1.84 m on ×2).
  - This matches Phase 4 on the standard plant. The MLP is accurate near its data and degrades away from it, here near upright, which random pushing never reaches. DeLaN's $M(\theta)$ and $V(\theta)$, fitted near hanging, extend to upright through the Euler–Lagrange structure (§11.4, §11.6).
- **The MLP did better on ×3 than on ×2.** This was not investigated. Each learned row uses one trained model (the best validation seed of three), so closed-loop spread across training seeds is not measured.

**The fair way to state the PID comparison.** The PID could be re-tuned for each new plant too. But tuning it for the standard plant used up to about 237 h of simulated trial and error on the plant itself (1 649 × 60 × 8 s of balance trials plus 601 × 10 × 10 s of swing-up trials; an upper bound). DeLaN needed 200 s of data that any random input produces.

**The θ table is faithful.** The table reproduces the network's accelerations to ≤ 4.2×10⁻⁷ of their spread. Planning takes 18 ms per step against about 1330 ms for the full network. On the 28 seeds where both were run (all 20 on ×2, 8 on ×3), success and time-to-balance are identical.

**Demo.** `python scripts/demo.py --part swingup --plant long3 --model delan --table --seed 0 --video out.mp4` renders the ×3-pole swing-up with the re-learned DeLaN. The committed video `figures/p6_long3_delan_seed0.mp4` is identical to the evaluated episode: balanced at 4.48 s, max |x| 1.51 m.

**Limits** (from the PART6 note).
- The PID swing-up was tuned for speed and is brittle. The plants were therefore chosen where the *balance loop itself* fails, so the conclusion does not rest on the brittle swing-up.
- Re-tuning the PID for each plant would very likely restore it. The comparison is "frozen gains vs. a re-learned model".
- Only one kind of change (a longer pole) was tested, at two sizes, in simulation.
- One trained model per learned row. The closed-loop spread across training seeds is not measured, which matters most for the MLP.

---

## 14. Known issues, in one table

Full log: [docs/ISSUES.md](docs/ISSUES.md). The issues marked † exist only on the pr-2 branch.

| id | issue | severity | status |
|---|---|---|---|
| D1 | max-based support is set by rail impacts | High | fixed: density support |
| D2 | constraint forces appear as force inputs | Medium | decided: rail rows dropped |
| D3 | balance region almost absent from the data | High | fixed: pool S |
| D4 | data dominated by hanging states | Medium | errors reported per region |
| D5 / D10 | drift groups and velocity support outside the training data | Medium | fixed: groups rebuilt, density support |
| D6 | one episode is a narrow dataset | Medium | per-seed subsets |
| D7 | labels are noise-free | Low/Med | Phase 7 ablation |
| P1 | damping initialised too high | High | fixed: $\mathrm{sp}^{-1}(10^{-4})$ |
| P2 | drift test asymmetry (DeLaN can set D = 0) | Medium | both settings reported |
| T1 | DeLaN loss non-monotone at lr 10⁻³ | Medium | cosine decay, clipping, best checkpoint |
| T2 | λ_inv = 1 chosen on a thin margin | Medium | kept; reported honestly |
| **T3** | early stopping cuts DeLaN runs during spikes | High | **open**; ordering unaffected (pr-2) |
| A2 | no model includes the rail | Medium | barrier at 1.6 m; rail contact = failure |
| E1† | Phases 4–5 ran before T3 was decided | Medium | documented |
| E2† | numpy backend; analytical plant in Phase 5 | Medium | verified to 10⁻¹⁴; master's run is in MuJoCo |
| C1† | warm-start shift off by half a step | Low | fixed |
| C2† | IT control-cost term overwhelms the path cost | High | fixed: γ = 0 (also on master: `ctrl_cost = 0`) |
| E3† | damping not identifiable | Low | D = 0 for the drift test |
| E4† | VPT saturates on R_test | Low | reported on E and S only |
| E5† | success criterion counts balance-then-fall as success | High | "held to end" reported alongside |

---

## 15. Explaining it to someone: talking points and likely questions

### 15.1 Two-minute version

1. **The task.** We learn a cart-pole's dynamics from data, then use the learned model to plan a swing-up.
2. **The black box.** An MLP learns $(\text{state},\text{force})\mapsto\text{acceleration}$ with no physics.
3. **DeLaN.** It learns only the *ingredients* of mechanics: a mass matrix kept positive definite through a Cholesky factor, and a potential energy. The Euler–Lagrange equations turn those into accelerations, so Coriolis terms come for free and energy balance is guaranteed for *any* weights.
4. **The data trap.** Random pushing never lifts the pole: a random-walk argument gives about 92 s to reach upright, against 10 s episodes. So we add energy-pumping and balance data, and use the random-only models as an extrapolation test.
5. **Open-loop results.** DeLaN is 3–54× more accurate one step ahead and drifts 21–2800× less in energy. It recovers the true masses and lengths to 10⁻⁴, and two independent estimates of $m_pl$ agree.
6. **Closed-loop results.** Every model swings up. Trained on hanging data only, the DeLaN keeps the pole up 20/20 while the MLP keeps it up 8/20.
7. **A changed plant.** Make the pole 2× or 3× longer. Frozen PID gains and the old equations fail 0/20. A DeLaN re-learned from 200 s of random pushing succeeds 20/20, as well as the exact new equations; an MLP re-learned from the same data gets 0/20 and 9/20.

### 15.2 Likely questions, with answers

**Q: Why is $C\dot q=\dot M\dot q-\tfrac12\partial_q(\dot q^\top M\dot q)$?** It is what the Euler–Lagrange equations produce from $T=\tfrac12\dot q^\top M\dot q$ (§7.2). The first term comes from $\frac{d}{dt}(M\dot q)$, the second from $\partial_qT$.

**Q: Why does DeLaN conserve energy even untrained?** Because $\dot q^\top(\dot M-2C)\dot q=0$ for any $M$ when $C$ is defined that way (§7.5). The gravity terms cancel, so $\dot H=\dot q^\top(\tau-D\dot q)$.

**Q: Then why isn't DeLaN's measured energy drift zero?** It conserves *its own* $H_\psi$, and $H_\psi\ne H_{true}$. The true-energy drift is bounded by the model error and does not accumulate (§11.4).

**Q: Why $M=LL^\top+\epsilon I$ with a softplus diagonal?** It guarantees $M\succ0$, so kinetic energy is positive and $M$ is invertible. It bounds $\lVert M^{-1}\rVert\le1/\epsilon$, which bounds the dynamics and the gradient (§8.3). The positive diagonal makes the factor unique. And $\epsilon=10^{-3}$ is 30× below the true smallest eigenvalue, so it introduces no bias.

**Q: Why softplus and not ReLU?** The loss depends on $M'$ and $V'$. Their gradients need the activation's *second* derivative, $\sigma(1-\sigma)$, which is zero almost everywhere for ReLU (§8.6).

**Q: Is it unfair that DeLaN's networks see only θ?** It is a translational-symmetry prior that the MLP does not get. Physics justifies it (Noether, P2), it is stated openly, and a Phase 7 ablation with $x$ as an input is planned.

**Q: What is the inverse loss for, and why divide by $\mathrm{sg}(M_{22})$?** It enforces the Euler–Lagrange residual directly, and it is linear in the network outputs, with no $M^{-1}$. Dividing the unactuated row by $M_{22}$ turns it into an acceleration error, $\ddot\theta-\ddot\theta_{implied}$, which the network cannot reduce by shrinking the row (§8.7). Its benefit here is small and not significant (T2).

**Q: Why normalise the loss per axis?** $\sigma_{\ddot\theta}$ is 2–3× $\sigma_{\ddot x}$, so an unnormalised MSE would mostly fit $\ddot\theta$.

**Q: How are the MPPI weights derived?** From the free energy, the optimal distribution is $q^*\propto p\,e^{-S/\lambda}$. Projecting it onto Gaussians gives the mean $U^*=\mathbb E_{q^*}[V]$, and importance sampling around the current plan gives $w_k\propto e^{-S_k/\lambda}$ times a control-cost factor (§12.2). We drop that factor (γ = 0) because it swamped the cost.

**Q: Why choose the temperature by ESS?** It holds the estimator's bias–variance balance constant without hand-tuning (§12.5).

**Q: Why are rail rows dropped from training?** They carry impulsive constraint forces up to 178 N that no test ever applies. Keeping them would stretch the MLP's input normalisation and favour DeLaN for a non-physics reason (D2).

**Q: Why does the PID's cart loop have positive gains?** The cart-pole is non-minimum phase: the force-to-position transfer function has a zero at $+3.775$ s⁻¹ (§12.7). The LQR has the same sign structure.

**Q: Isn't the Phase 6 comparison unfair to the PID, which could just be re-tuned?** Yes, it could, and the guide says so. The point is the cost: re-tuning used up to about 237 h of simulated plant interaction, while DeLaN needed 200 s of random data. Also, MPPI with the *old* equations fails just like the frozen PID, so the gain comes from re-learning the model, not from MPPI itself (§13.3).

**Q: Why does the re-learned MLP fail where DeLaN succeeds?** Random pushing never reaches upright, so swing-up needs a model that extrapolates there. The MLP's error grows away from its data. DeLaN's θ-only $M$ and $V$ carry the Euler–Lagrange structure to upright, as in Phase 4 (§11.6, §13.3).

**Q: What would you change?** Decide T3 by retraining without early stopping. Rerun Phase 5 from pr-2 in MuJoCo. Measure Phase 6's closed-loop spread across all three training seeds, especially for the MLP. Then the ablations: the $x$ input, λ_inv = 0 at more seeds, and noisy labels.

---

## 16. Appendix: file map and commands

| file | role |
|---|---|
| [cartpole/params.py](cartpole/params.py) | reads every parameter from MuJoCo; `make_env`; `modify_plant` (Phase 6) |
| [cartpole/analytical.py](cartpole/analytical.py) | analytical model, thin rod, `solve2` |
| [cartpole/integrators.py](cartpole/integrators.py) | batched RK4 (zero-order hold), rollout, `wrap_angle` |
| [cartpole/data.py](cartpole/data.py) | episode recording, random / pumping / LQR policies, U states, support |
| [cartpole/dataset.py](cartpole/dataset.py) | regimes A/B, per-seed subsets, normalisation stats, MLP features |
| [cartpole/models/mlp.py](cartpole/models/mlp.py) | MLP baseline |
| [cartpole/models/delan.py](cartpole/models/delan.py) | DeLaN: `DualMLP`, `lagrangian_dynamics`, inverse, energy |
| [cartpole/train.py](cartpole/train.py) | losses, Adam + cosine + clipping, checkpointing |
| [cartpole/mppi.py](cartpole/mppi.py) | torch MPPI + LQR hand-over (master) |
| [cartpole/mppi_np.py](cartpole/mppi_np.py), [cartpole/npdyn.py](cartpole/npdyn.py) | numpy MPPI, θ table, torch-free checkpoint reader (from pr-2) |
| [cartpole/closedloop.py](cartpole/closedloop.py) | dm_control episodes, scoring, Wilson interval |
| [cartpole/pid.py](cartpole/pid.py) | PID baseline |
| [docs/PART6_PID_AND_CHANGED_PLANT.md](docs/PART6_PID_AND_CHANGED_PLANT.md) | PID and Phase 6 note |
| [scripts/guide_figures.py](scripts/guide_figures.py), [figures/guide/](figures/guide/) | the diagrams in this guide |
| [scripts/](scripts/) | one entry point per phase: `p1_validate`, `p2_collect`, `p3_train`, `p3_structure`, `p4_eval`, `p5_mppi`, `p5_tune`, `p5_pid`, `p6_adapt`, `demo` |
| [tests/](tests/) | 29 tests: analytical vs MuJoCo, data labels, model structure, PID |

**Commands** (Python 3.12, CPU; see [README.md](README.md) for setup):

```bash
python scripts/p1_validate.py            # Phase 1 checks
python scripts/p2_collect.py             # datasets (about 50 s)
python scripts/p3_train.py               # lambda_inv selection + 34-run grid (resumable)
python scripts/p3_structure.py           # identification + figures
python scripts/p4_eval.py --stage all    # open-loop evaluation
python scripts/p5_mppi.py                # MPPI closed loop
python scripts/p5_pid.py --stage all     # PID baseline
python scripts/p6_adapt.py --stage check # Phase 6 (then collect, train, eval, report)
python scripts/demo.py --part swingup --plant long3 --model delan --table --seed 0   # Phase 6 demo
python3 scripts/guide_figures.py         # redraw this guide's diagrams
pytest -q tests/
```

**pr-2's versions** of the docs and results: `git show origin/pr-2:docs/RESULTS.md`, `git show origin/pr-2:docs/PART4_EVAL.md`, `git show origin/pr-2:docs/PART5_MPPI.md`.
