"""Diagrams for GOLD_GUIDE.md (pure standard library, no numpy/matplotlib).

Writes figures/guide/*.svg. Every curve that represents physics (energy levels,
phase portrait, learning-rate schedule, error growth) is computed here from the
project's parameters, so the pictures are to scale where they claim to be.

Usage: python3 scripts/guide_figures.py
"""
from __future__ import annotations

import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "figures" / "guide"

# palette (model colours match cartpole/plotting.py)
INK, QUIET, GRID, LIGHT = "#1f2937", "#6b7280", "#d1d5db", "#f3f4f6"
BLUE, RED, GREEN, AMBER = "#2563eb", "#dc2626", "#1b9e77", "#d97706"
MLP_C, DELAN_C, ANA_C, PID_C = "#d95f02", "#7570b3", "#1b9e77", "#e7298a"
COLORS = [INK, QUIET, BLUE, RED, GREEN, AMBER, MLP_C, DELAN_C, PID_C]

# physical constants (results/p1_validation.json)
M_C, M_P, L_COM, I_C, G = 1.0, 0.1, 0.5, 0.009424592767295598, 9.81
M_T, A = M_C + M_P, M_P * L_COM
J = I_C + M_P * L_COM ** 2
AG = A * G


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class SVG:
    def __init__(self, w: int, h: int, title: str):
        self.w, self.h, self.title, self.body = w, h, title, []

    # ---- primitives -------------------------------------------------------------
    def add(self, s: str):
        self.body.append(s)

    def line(self, x1, y1, x2, y2, c=INK, w=1.5, dash=None, end=False, start=False, op=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = (f' marker-end="url(#a{c[1:]})"' if end else "") + (f' marker-start="url(#s{c[1:]})"' if start else "")
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" '
                 f'stroke-width="{w}" stroke-opacity="{op}" stroke-linecap="round"{d}{m}/>')

    def path(self, d, c=INK, w=1.5, fill="none", dash=None, end=False, op=1.0, fop=1.0):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#a{c[1:]})"' if end else ""
        self.add(f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="{fill}" stroke-opacity="{op}" '
                 f'fill-opacity="{fop}" stroke-linejoin="round" stroke-linecap="round"{da}{m}/>')

    def poly(self, pts, c=INK, w=1.5, dash=None, op=1.0):
        if len(pts) < 2:
            return
        d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        self.path(d, c, w, dash=dash, op=op)

    def rect(self, x, y, w, h, c=INK, fill="white", sw=1.25, rx=8, fop=1.0, dash=None):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
                 f'stroke="{c}" stroke-width="{sw}" fill="{fill}" fill-opacity="{fop}"{da}/>')

    def circle(self, cx, cy, r, c=INK, fill="white", sw=1.25):
        self.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" stroke="{c}" stroke-width="{sw}" fill="{fill}"/>')

    def text(self, x, y, s, size=13, c=INK, anchor="start", weight="normal", italic=False, rot=None):
        st = ' font-style="italic"' if italic else ""
        tr = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot is not None else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{c}" text-anchor="{anchor}" '
                 f'font-weight="{weight}"{st}{tr}>{esc(s)}</text>')

    def lines(self, x, y, rows, size=12.5, c=INK, anchor="start", dy=None, weight="normal"):
        dy = dy or size * 1.35
        for i, r in enumerate(rows):
            self.text(x, y + i * dy, r, size, c, anchor, weight)

    def box(self, x, y, w, h, title, rows=(), c=INK, fill="white", fop=1.0, tsize=13.5, size=12, sw=1.25):
        """Rounded box with a bold centred title and centred body lines."""
        self.rect(x, y, w, h, c, fill, sw, fop=fop)
        n = len(rows)
        total = tsize + n * size * 1.35
        y0 = y + (h - total) / 2 + tsize * 0.85
        self.text(x + w / 2, y0, title, tsize, INK, "middle", "600")
        for i, r in enumerate(rows):
            self.text(x + w / 2, y0 + (i + 1) * size * 1.35, r, size, INK, "middle")

    def arrow(self, x1, y1, x2, y2, c=INK, w=1.5, dash=None):
        self.line(x1, y1, x2, y2, c, w, dash, end=True)

    def elbow(self, pts, c=INK, w=1.5, dash=None):
        d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        self.path(d, c, w, dash=dash, end=True)

    # ---- output -------------------------------------------------------------------
    def save(self, name: str):
        markers = []
        for c in COLORS:
            k = c[1:]
            markers.append(f'<marker id="a{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                           f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>')
            markers.append(f'<marker id="s{k}" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="7" '
                           f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>')
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
               f'height="{self.h}" font-family="Helvetica, Arial, sans-serif" xml:space="preserve" style="white-space:pre" role="img" aria-label="{esc(self.title)}">'
               f'<title>{esc(self.title)}</title><defs>{"".join(markers)}</defs>'
               f'<rect width="100%" height="100%" fill="white"/>'
               f'<text x="20" y="28" font-size="16" font-weight="600" fill="{INK}">{esc(self.title)}</text>'
               + "".join(self.body) + "</svg>")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{name}.svg").write_text(svg, encoding="utf-8")
        print("wrote", OUT / f"{name}.svg")


class Axes:
    """Linear data -> pixel mapping for simple plots."""

    def __init__(self, svg: SVG, x0, y0, w, h, xlim, ylim):
        self.s, self.x0, self.y0, self.w, self.h, self.xlim, self.ylim = svg, x0, y0, w, h, xlim, ylim

    def X(self, x):
        return self.x0 + (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def Y(self, y):
        return self.y0 + self.h - (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def frame(self, xticks, yticks, xlabel, ylabel, grid=True):
        s = self
        for v, lab in xticks:
            if grid:
                s.s.line(s.X(v), s.y0, s.X(v), s.y0 + s.h, GRID, 1)
            s.s.text(s.X(v), s.y0 + s.h + 18, lab, 12, QUIET, "middle")
        for v, lab in yticks:
            if grid:
                s.s.line(s.x0, s.Y(v), s.x0 + s.w, s.Y(v), GRID, 1)
            s.s.text(s.x0 - 8, s.Y(v) + 4, lab, 12, QUIET, "end")
        s.s.rect(s.x0, s.y0, s.w, s.h, QUIET, "none", 1, rx=0)
        s.s.text(s.x0 + s.w / 2, s.y0 + s.h + 40, xlabel, 13, INK, "middle")
        s.s.text(s.x0 - 52, s.y0 + s.h / 2, ylabel, 13, INK, "middle", rot=-90)

    def curve(self, xs, ys, c=INK, w=1.8, dash=None):
        self.s.poly([(self.X(x), self.Y(y)) for x, y in zip(xs, ys)], c, w, dash)

    def band(self, x1, x2, y1, y2, fill, op=0.18, stroke="none", dash=None):
        X1, X2, Y1, Y2 = self.X(x1), self.X(x2), self.Y(y2), self.Y(y1)
        self.s.rect(X1, Y1, X2 - X1, Y2 - Y1, stroke, fill, 1.2 if stroke != "none" else 0, rx=0, fop=op, dash=dash)


def linspace(a, b, n):
    return [a + (b - a) * i / (n - 1) for i in range(n)]


# =====================================================================================
# 1. geometry
# =====================================================================================
def fig_geometry():
    s = SVG(760, 480, "Cart-pole geometry and coordinates (side view, to scale)")
    S, x0, Gy = 140.0, 330.0, 440.0                   # px per metre, x = 0, floor z = 0
    yh = Gy - 1.0 * S                                  # hinge / rail height z_c = 1 m
    xc = x0 + 0.9 * S                                  # cart at x = 0.9 m
    th = math.radians(35)
    st, ct = math.sin(th), math.cos(th)
    tip = (xc + 1.0 * S * st, yh - 1.0 * S * ct)
    com = (xc + L_COM * S * st, yh - L_COM * S * ct)

    # floor and z_c
    s.line(20, Gy, 740, Gy, GRID, 2)
    s.text(738, Gy - 8, "floor, z = 0", 12, QUIET, "end")
    s.line(28, Gy, 28, yh, QUIET, 1.2, start=True, end=True)
    s.text(36, (Gy + yh) / 2 + 30, "z_c = 1 m", 12.5, QUIET)
    # rail with soft limits
    s.line(x0 - 1.8 * S, yh, x0 + 1.8 * S, yh, QUIET, 3)
    for sgn in (-1, 1):
        xe = x0 + sgn * 1.8 * S
        s.line(xe, yh - 10, xe, yh + 10, RED, 3)
        s.text(xe, yh + 30, f"x = {'+' if sgn > 0 else '−'}1.8 m", 12, RED, "middle")
    s.text(x0 - 1.8 * S + 6, yh - 12, "rail (soft limit at |x| = 1.8 m)", 12, QUIET)
    s.line(x0, yh - 8, x0, yh + 8, INK, 2)
    s.text(x0, yh + 30, "x = 0", 12, INK, "middle")
    # x and x + l sin(theta) dimensions
    s.line(x0, yh + 36, x0, yh + 92, GRID, 1, dash="3 3")
    s.line(xc, yh + 18, xc, yh + 64, GRID, 1, dash="3 3")
    s.line(x0, yh + 56, xc, yh + 56, INK, 1.2, start=True, end=True)
    s.text((x0 + xc) / 2, yh + 50, "x", 14, INK, "middle", italic=True)
    s.line(com[0], com[1] + 6, com[0], yh + 92, RED, 1, dash="3 3")
    s.line(x0, yh + 84, com[0], yh + 84, RED, 1.2, start=True, end=True)
    s.text(x0 + 6, yh + 104, "x + l sin θ  (horizontal position of the pole COM)", 12, RED)
    # cart
    s.rect(xc - 40, yh - 18, 80, 36, INK, "#e5e7eb", 1.5, rx=4, fop=0.95)
    s.text(xc - 21, yh + 5, "cart", 11.5, INK, "middle")
    # actuator force
    s.arrow(xc - 112, yh - 9, xc - 43, yh - 9, MLP_C, 3.2)
    s.text(xc - 78, yh - 20, "τ_x = 10u N", 12.5, MLP_C, "middle", "600")
    # vertical reference and the angle
    s.line(xc, yh, xc, yh - 150, BLUE, 1.2, dash="5 4")
    s.text(xc, yh - 156, "θ = 0 (upright)", 12, BLUE, "middle")
    r = 36
    s.path(f"M{xc:.1f} {yh - r:.1f} A{r} {r} 0 0 1 {xc + r * st:.1f} {yh - r * ct:.1f}", BLUE, 1.6, end=True)
    s.text(xc + 12, yh - 44, "θ", 16, BLUE, "middle", "600", italic=True)
    # pole (capsule) and hinge
    s.line(xc, yh, tip[0], tip[1], INK, 14)
    s.line(xc, yh, tip[0], tip[1], "#9ca3af", 10.5)
    s.circle(xc, yh, 4.5, INK, "white", 1.5)
    s.text(tip[0] + 12, tip[1] + 2, "tip: capsule ℓ = 1 m, r = 0.045 m", 12, QUIET)
    # l dimension, offset to the left of the pole
    n = (-ct, -st)
    o = 30
    p1 = (xc + 20 * st + o * n[0], yh - 20 * ct + o * n[1])
    p2 = (com[0] + o * n[0], com[1] + o * n[1])
    s.line(xc + o * n[0] * 0.2, yh + o * n[1] * 0.2, p1[0] + 2 * n[0], p1[1] + 2 * n[1], GREEN, 0.8, dash="2 2")
    s.line(com[0] - 6 * n[0], com[1] - 6 * n[1], p2[0] + 2 * n[0], p2[1] + 2 * n[1], GREEN, 0.8, dash="2 2")
    s.line(p1[0], p1[1], p2[0], p2[1], GREEN, 1.3, start=True, end=True)
    mid = ((p1[0] + p2[0]) / 2 + 12 * n[0], (p1[1] + p2[1]) / 2 + 12 * n[1])
    s.text(mid[0], mid[1] + 4, "l = 0.5 m", 12.5, GREEN, "end", "600")
    # pole COM
    s.circle(com[0], com[1], 5.5, RED, RED)
    s.text(com[0] + 16, com[1] - 8, "pole COM, m_p = 0.1 kg", 12, RED)
    # l cos(theta) dimension
    xr = 650
    s.line(com[0] + 8, com[1], xr + 8, com[1], RED, 1, dash="3 3")
    s.line(x0 + 1.8 * S + 8, yh, xr + 8, yh, GRID, 1, dash="3 3")
    s.line(xr, yh, xr, com[1], RED, 1.2, start=True, end=True)
    s.text(xr + 8, (yh + com[1]) / 2 + 4, "l cos θ", 12.5, RED)
    # axes icon and gravity
    ax, ay = 46, 150
    s.arrow(ax, ay, ax + 44, ay, INK, 1.5)
    s.arrow(ax, ay, ax, ay - 44, INK, 1.5)
    s.text(ax + 48, ay + 4, "+x", 12.5)
    s.text(ax - 4, ay - 50, "+z", 12.5)
    s.circle(ax, ay, 6, INK, "white", 1.2)
    s.line(ax - 4, ay - 4, ax + 4, ay + 4, INK, 1.2)
    s.line(ax - 4, ay + 4, ax + 4, ay - 4, INK, 1.2)
    s.text(ax - 10, ay + 22, "+y into the page", 11, QUIET)
    s.arrow(170, 104, 170, 154, INK, 2)
    s.text(178, 134, "g = 9.81 m/s²", 12.5)
    # formula box
    s.rect(404, 42, 340, 86, GRID, LIGHT, 1, rx=8)
    s.lines(416, 62, ["q = (x, θ),   τ = (10u, 0),   u ∈ [−1, 1]",
                      "pole COM:  p = (x + l sin θ,  z_c + l cos θ)",
                      "θ = 0 upright,  θ = π hanging (the start)",
                      "cart m_c = 1 kg; hinge (white dot) is unactuated"], 12, dy=17)
    s.save("geometry")


def _mini_cartpole(s, cx, cy, th, S=70):
    s.line(cx - 70, cy, cx + 70, cy, GRID, 2)
    s.rect(cx - 22, cy - 11, 44, 22, INK, "#e5e7eb", 1.3, rx=3)
    tip = (cx + S * math.sin(th), cy - S * math.cos(th))
    s.line(cx, cy, tip[0], tip[1], INK, 9)
    s.line(cx, cy, tip[0], tip[1], "#9ca3af", 6)
    s.circle(cx, cy, 3.5, INK, "white", 1.2)
    com = (cx + S / 2 * math.sin(th), cy - S / 2 * math.cos(th))
    s.circle(com[0], com[1], 4, RED, RED)


def fig_angles():
    s = SVG(760, 340, "Angle convention: θ is measured from upright, positive towards +x")
    cases = [(0.0, "θ = 0: upright", ["unstable saddle, λ = ±3.906 /s", "V = +m_p g l  (energy maximum)", "coupling a cos θ = +a"]),
             (math.pi / 2, "θ = π/2: horizontal", ["tip towards +x", "V = 0", "coupling a cos θ = 0 (none)"]),
             (math.pi, "θ = π: hanging (the start)", ["stable, ω = 3.906 rad/s", "V = −m_p g l  (energy minimum)", "coupling a cos θ = −a"])]
    for i, (th, head, rows) in enumerate(cases):
        cx = 130 + i * 250
        cy = 182
        _mini_cartpole(s, cx, cy, th)
        s.line(cx, cy, cx, cy - 84, BLUE, 1, dash="4 3")
        s.text(cx, 282, head, 13.5, INK, "middle", "600")
        s.lines(cx, 302, rows, 11.5, QUIET, "middle", dy=15)
    s.text(20, 52, "θ is not wrapped by MuJoCo (it counts full turns); only sin θ and cos θ enter the model.", 12, QUIET)
    s.text(20, 68, "Angle differences are compared after wrap(α) = atan2(sin α, cos α) ∈ (−π, π].", 12, QUIET)
    s.save("angle_convention")


def fig_velocity():
    s = SVG(760, 400, "Pole COM velocity: the cart's motion plus the swing, which is perpendicular to the pole")
    S, xc, yh = 150.0, 230.0, 330.0
    th = math.radians(35)
    st, ct = math.sin(th), math.cos(th)
    com = (xc + L_COM * S * st, yh - L_COM * S * ct)
    tip = (xc + S * st, yh - S * ct)
    s.line(60, yh, 420, yh, GRID, 3)
    s.rect(xc - 40, yh - 18, 80, 36, INK, "#e5e7eb", 1.5, rx=4)
    s.line(xc, yh, xc, yh - 170, BLUE, 1.2, dash="5 4")
    s.line(xc, yh, tip[0], tip[1], INK, 14)
    s.line(xc, yh, tip[0], tip[1], "#9ca3af", 10.5)
    s.circle(xc, yh, 4.5, INK, "white", 1.5)
    r = 40
    s.path(f"M{xc:.1f} {yh - r:.1f} A{r} {r} 0 0 1 {xc + r * st:.1f} {yh - r * ct:.1f}", BLUE, 1.5, end=True)
    s.text(xc + 14, yh - 48, "θ", 15, BLUE, "middle", "600", italic=True)
    # cart velocity
    s.arrow(xc + 44, yh + 30, xc + 124, yh + 30, MLP_C, 2.5)
    s.text(xc + 84, yh + 50, "cart: ẋ", 13, MLP_C, "middle", "600")
    # at the COM
    vx = 80.0
    vr = 70.0
    a1 = (com[0] + vx, com[1])
    a2 = (com[0] + vr * ct, com[1] + vr * st)            # l thd (cos, -sin) in (x, z) -> screen (cos, +sin)
    res = (com[0] + vx + vr * ct, com[1] + vr * st)
    s.arrow(com[0], com[1], a1[0], a1[1], MLP_C, 2.5)
    s.arrow(com[0], com[1], a2[0], a2[1], BLUE, 2.5)
    s.line(a1[0], a1[1], res[0], res[1], GRID, 1.2, dash="4 3")
    s.line(a2[0], a2[1], res[0], res[1], GRID, 1.2, dash="4 3")
    s.arrow(com[0], com[1], res[0], res[1], DELAN_C, 2.8)
    s.circle(com[0], com[1], 5.5, RED, RED)
    s.text(a1[0] + 6, a1[1] - 6, "ẋ", 14, MLP_C, weight="600")
    s.text(a2[0] - 8, a2[1] + 20, "l θ̇  (⟂ pole)", 13, BLUE, "middle", "600")
    s.text(res[0] + 8, res[1] + 6, "ṗ", 15, DELAN_C, weight="600")
    s.text(com[0] - 12, com[1] - 8, "COM", 12, RED, "end")
    # equations
    x = 440
    s.rect(x - 12, 56, 330, 300, GRID, LIGHT, 1)
    s.lines(x, 80, ["Differentiate p = (x + l sin θ, z_c + l cos θ):"], 12.5, weight="600")
    s.lines(x, 102, ["ṗ = (ẋ + l cos θ · θ̇,  −l sin θ · θ̇)"], 12.5)
    s.lines(x, 132, ["Square and use cos²θ + sin²θ = 1:"], 12.5, weight="600")
    s.lines(x, 154, ["|ṗ|² = ẋ² + 2 l cos θ ẋθ̇ + l² θ̇²"], 12.5)
    s.lines(x, 184, ["Kinetic energy (König):"], 12.5, weight="600")
    s.lines(x, 206, ["T = ½ M_t ẋ² + a cos θ ẋθ̇ + ½ J θ̇²",
                     "with M_t = m_c + m_p, a = m_p l, J = I_c + m_p l²"], 12.5)
    s.lines(x, 260, ["The cross term a cos θ ẋθ̇ is the coupling:"], 12.5, weight="600")
    s.lines(x, 282, ["• largest when the pole is vertical: the swing",
                     "   velocity l θ̇ is horizontal, parallel to ẋ",
                     "• zero when the pole is horizontal: l θ̇ is",
                     "   vertical, perpendicular to ẋ"], 12, QUIET, dy=16)
    s.save("velocity")


def fig_centripetal():
    s = SVG(760, 360, "Where C q̇ comes from: the centripetal force on the pole COM must pass through the cart")
    S, xc, yh = 170.0, 200.0, 250.0
    th = math.radians(40)
    st, ct = math.sin(th), math.cos(th)
    com = (xc + L_COM * S * st, yh - L_COM * S * ct)
    tip = (xc + S * st, yh - S * ct)
    s.line(40, yh, 400, yh, GRID, 3)
    s.rect(xc - 40, yh - 18, 80, 36, INK, "#e5e7eb", 1.5, rx=4)
    R = L_COM * S
    s.add(f'<circle cx="{xc}" cy="{yh}" r="{R}" fill="none" stroke="{GRID}" stroke-dasharray="4 4"/>')
    s.line(xc, yh, tip[0], tip[1], INK, 14)
    s.line(xc, yh, tip[0], tip[1], "#9ca3af", 10.5)
    s.circle(xc, yh, 4.5, INK, "white", 1.5)
    # centripetal force, drawn beside the pole (offset perpendicular to it)
    n = (ct, st)
    o = 16
    a0 = (com[0] + o * n[0], com[1] + o * n[1])
    f = 56
    d = (-st, ct)
    a1 = (a0[0] + f * d[0], a0[1] + f * d[1])
    s.line(com[0] + 4 * n[0], com[1] + 4 * n[1], a0[0], a0[1], GRID, 1, dash="2 2")
    s.arrow(a0[0], a0[1], a1[0], a1[1], RED, 2.6)
    s.text(a0[0] + 12, a0[1] + 18, "m_p l θ̇²", 12.5, RED, weight="600")
    s.text(a0[0] + 12, a0[1] + 34, "towards the hinge", 12, RED)
    # its horizontal component, at the COM
    s.arrow(com[0], com[1], com[0] - f * st, com[1], AMBER, 2.4)
    s.text(com[0] - f * st - 8, com[1] - 8, "horizontal part a sin θ θ̇²", 12.5, AMBER, "end", "600")
    s.circle(com[0], com[1], 5.5, RED, RED)
    s.text(xc + R + 6, yh + 34, "COM circle, radius l", 11.5, QUIET)
    x = 440
    s.rect(x - 12, 56, 330, 280, GRID, LIGHT, 1)
    s.lines(x, 80, ["Euler–Lagrange gives"], 12.5, weight="600")
    s.lines(x, 102, ["C q̇ = (−a sin θ θ̇²,  0)"], 12.5)
    s.lines(x, 132, ["Reading it:"], 12.5, weight="600")
    s.lines(x, 154, ["• the COM moves on a circle, so it needs a",
                     "   centripetal force m_p l θ̇² towards the hinge",
                     "• its horizontal part a sin θ θ̇² can only be",
                     "   supplied through the cart, so it appears",
                     "   in the x row",
                     "• the θ row has no such term: the radial force",
                     "   passes through the hinge, so it has no torque"], 12, QUIET, dy=16)
    s.lines(x, 300, ["Only Christoffel symbol ≠ 0:  c122 = −a sin θ"], 12.5)
    s.save("centripetal")


# =====================================================================================
# 2. energy, phase portrait, error growth
# =====================================================================================
def fig_energy_landscape():
    s = SVG(760, 380, "Potential energy V(θ) = m_p g l cos θ: random forcing climbs it far too slowly")
    ax = Axes(s, 90, 60, 420, 240, (0, 2 * math.pi), (-1.25, 1.35))
    ax.frame([(0, "0"), (math.pi / 2, "π/2"), (math.pi, "π"), (3 * math.pi / 2, "3π/2"), (2 * math.pi, "2π")],
             [(-1, "−m_p g l"), (0, "0"), (1, "+m_p g l")], "θ  (0 and 2π = upright, π = hanging)", "V(θ)")
    xs = linspace(0, 2 * math.pi, 240)
    ax.curve(xs, [math.cos(x) for x in xs], INK, 2.2)
    ax.s.circle(ax.X(math.pi), ax.Y(-1), 6, GREEN, GREEN)
    ax.s.circle(ax.X(0), ax.Y(1), 6, RED, RED)
    ax.s.circle(ax.X(2 * math.pi), ax.Y(1), 6, RED, RED)
    ax.s.text(ax.X(math.pi) + 12, ax.Y(-1.17), "hanging (stable)", 12, GREEN, weight="600")
    ax.s.text(ax.X(0) + 14, ax.Y(1.17), "upright (unstable)", 12, RED, weight="600")
    xa = ax.X(math.pi)
    s.line(xa, ax.Y(-1) - 8, xa, ax.Y(1), BLUE, 1.6, end=True)
    s.line(xa - 40, ax.Y(1), xa + 40, ax.Y(1), BLUE, 1, dash="3 3")
    s.text(xa + 8, ax.Y(0.45), "2 m_p g l", 12.5, BLUE, weight="600")
    s.text(xa + 8, ax.Y(0.45) + 16, "= 0.981 J", 12.5, BLUE, weight="600")
    x = 540
    s.rect(x - 12, 60, 222, 240, GRID, LIGHT, 1)
    s.lines(x, 84, ["Random forcing u ~ U[−1, 1]"], 12.5, weight="600")
    s.lines(x, 106, ["adds energy like a random walk:",
                     "E[Ẽ](t) = ½ J_eff β² σ_F² h · t",
                     "        = 0.0107 J/s · t"], 12, dy=17)
    s.lines(x, 172, ["Time to reach upright:"], 12.5, weight="600")
    s.lines(x, 194, ["0.981 / 0.0107 ≈ 92 s",
                     "versus 10 s episodes"], 12, dy=17)
    s.lines(x, 244, ["Measured: 0.0104 J/s before", "rail contact (−3 % vs theory);",
                     "max cos θ in R_train = −0.229"], 11.5, QUIET, dy=15)
    s.save("energy_landscape")


def _thd_level(E_over_ag, th):
    """thd >= 0 on the internal-energy level set E (in units of m_p g l), or None."""
    Jeff = J - A ** 2 * math.cos(th) ** 2 / M_T
    rhs = 2 * AG * (E_over_ag - (1 + math.cos(th))) / Jeff
    return math.sqrt(rhs) if rhs >= 0 else None


def fig_phase_portrait():
    s = SVG(760, 560, "Phase portrait of the internal energy, with what each dataset covers")
    ax = Axes(s, 80, 60, 420, 400, (0, 2 * math.pi), (-12, 12))
    # regions first
    for xa, xb in ((0, math.pi / 2), (3 * math.pi / 2, 2 * math.pi)):
        ax.band(xa, xb, -12, 12, RED, 0.07)
    c08 = math.acos(0.8)
    ax.band(math.pi - c08, math.pi + c08, 5.29, 12, AMBER, 0.20)
    ax.band(math.pi - c08, math.pi + c08, -12, -5.29, AMBER, 0.20)
    cR = math.acos(0.229)
    ax.band(math.pi - cR, math.pi + cR, -5.29, 5.29, BLUE, 0.06, stroke=BLUE, dash="6 4")
    ax.band(0, 0.2, -1, 1, GREEN, 0.45)
    ax.band(2 * math.pi - 0.2, 2 * math.pi, -1, 1, GREEN, 0.45)
    ax.frame([(0, "0"), (math.pi / 2, "π/2"), (math.pi, "π"), (3 * math.pi / 2, "3π/2"), (2 * math.pi, "2π")],
             [(-10, "−10"), (-5, "−5"), (0, "0"), (5, "5"), (10, "10")],
             "θ  (0, 2π = upright;  π = hanging)", "θ̇  [rad/s]")
    # level sets
    xs = linspace(0, 2 * math.pi, 400)
    levels = [(0.11, QUIET, 1.1), (0.5, QUIET, 1.1), (1.0, QUIET, 1.1), (1.5, QUIET, 1.1),
              (2.0, INK, 2.4), (2.5, QUIET, 1.1), (3.5, QUIET, 1.1)]
    for E, c, w in levels:
        for sign in (1, -1):
            seg = []
            for x in xs:
                v = _thd_level(E, x)
                if v is None:
                    if seg:
                        ax.curve([p[0] for p in seg], [p[1] for p in seg], c, w)
                        seg = []
                    continue
                seg.append((x, sign * v))
            if seg:
                ax.curve([p[0] for p in seg], [p[1] for p in seg], c, w)
    # separatrix label
    vs = _thd_level(2.0, math.pi)
    t1 = 1.05
    v1 = _thd_level(2.0, t1)
    s.line(ax.X(0.35), ax.Y(-10.6), ax.X(t1), ax.Y(-v1), INK, 1)
    s.circle(ax.X(t1), ax.Y(-v1), 3, INK, INK)
    s.text(ax.X(0.08), ax.Y(-11.1), "separatrix (bold)", 11.5, INK, weight="600")
    s.text(ax.X(math.pi) + 4, ax.Y(vs) - 5, f"{vs:.2f} rad/s", 11, INK, weight="600")
    s.text(ax.X(math.pi), ax.Y(0.6), "swings", 11.5, QUIET, "middle")
    s.text(ax.X(math.pi), ax.Y(10.9), "full rotations", 11.5, QUIET, "middle")
    # legend
    lx, ly = 522, 74
    items = [(BLUE, 0.06, "R data: max-based box", True),
             (AMBER, 0.20, "OOR-velocity test set", False),
             (RED, 0.07, "OOR-angle (cos θ > 0)", False),
             (GREEN, 0.45, "balance region (MPPI target)", False)]
    for i, (c, op, lab, dashed) in enumerate(items):
        y = ly + i * 44
        s.rect(lx, y, 22, 16, c if dashed else "none", c, 1.2, rx=2, fop=op, dash="4 3" if dashed else None)
        s.text(lx + 30, y + 12, lab, 11.5)
    s.lines(lx, ly + 186, ["Curves: level sets of the internal", "energy, computed to scale:",
                           "Ẽ = ½ J_eff(θ) θ̇² + m_p g l (1 + cos θ)",
                           "Ẽ/(m_p g l) = 0.11, 0.5, 1, 1.5,", "2 (separatrix), 2.5, 3.5"], 11, QUIET, dy=14)
    s.lines(lx, ly + 270, ["R never leaves the blue box.", "E (energy pumping) fills the",
                           "swings and the rotations.", "S (LQR) fills the green region",
                           "and its surroundings."], 11, QUIET, dy=14)
    s.text(80, 520, "Regions follow PART2 §6: R box cos θ ≤ −0.229, |θ̇| ≤ 5.29; OOR-velocity cos θ < −0.8, |θ̇| > 5.29;", 11.5, QUIET)
    s.text(80, 536, "balance |wrap θ| < 0.2, |θ̇| < 1. The training support actually used is density-based (sparser than the box).", 11.5, QUIET)
    s.save("phase_portrait")


def fig_error_growth():
    s = SVG(760, 340, "Near upright every model error grows like e^(3.906 t): why 2 s rollouts are hard")
    ax = Axes(s, 100, 56, 420, 220, (0, 2.0), (0, 3.6))
    ax.frame([(0, "0"), (0.5, "0.5"), (1, "1"), (1.5, "1.5"), (2, "2")],
             [(0, "1×"), (1, "10×"), (2, "100×"), (3, "1000×")], "time t [s]", "error amplification")
    lam = 3.9058577
    xs = linspace(0, 2, 200)
    ax.curve(xs, [lam * x / math.log(10) for x in xs], RED, 2.4)
    for t in (0.5, 1.0, 2.0):
        v = math.exp(lam * t)
        ax.s.circle(ax.X(t), ax.Y(math.log10(v)), 5, RED, RED)
        dy = 20 if t == 2.0 else -10
        ax.s.text(ax.X(t) - 10, ax.Y(math.log10(v)) + dy, f"×{v:,.0f}", 12.5, RED, "end", "600")
    x = 548
    s.rect(x - 12, 56, 214, 220, GRID, LIGHT, 1)
    s.lines(x, 80, ["Linearised upright:"], 12.5, weight="600")
    s.lines(x, 100, ["J_eff φ̈ − m_p g l φ = 0", "eigenvalues λ = ±3.906 /s",
                     "(a saddle)"], 12, dy=17)
    s.lines(x, 168, ["Errors double every", "ln 2 / λ = 0.177 s."], 12, dy=17)
    s.lines(x, 222, ["Rollout errors are read", "against the +1 % parameter", "reference, not against zero."], 11.5, QUIET, dy=15)
    s.save("error_growth")


# =====================================================================================
# 3. project structure
# =====================================================================================
def fig_pipeline():
    s = SVG(760, 420, "Project pipeline: each phase feeds the next; all models share one interface")
    W, H = 220, 96
    xs = [24, 270, 516]
    y1, y2 = 56, 236
    boxes = [
        (xs[0], y1, "Phase 1: physics", ["Euler–Lagrange model", "checked vs MuJoCo to 10⁻¹⁴", "RK4 = MuJoCo's integrator"]),
        (xs[1], y1, "Phase 2: data", ["pools R, E, S, U", "exact q̈ labels (qacc)", "support + OOR sets"]),
        (xs[2], y1, "Phase 3: models", ["MLP and DeLaN, ~34 k params", "34-run grid (A1…B20)", "identification of M, V"]),
        (xs[0], y2, "Phase 4: open loop", ["one-step, rollouts, energy", "drift, OOR, data efficiency"]),
        (xs[1], y2, "Phase 5: closed loop", ["same MPPI with each model", "+ model-free PID baseline"]),
        (xs[2], y2, "Phase 6: changed plant", ["pole ×2, ×3: frozen PID vs", "MPPI + re-learned model"]),
    ]
    for x, y, t, rows in boxes:
        s.box(x, y, W, H, t, rows)
    s.arrow(xs[0] + W, y1 + H / 2, xs[1] - 4, y1 + H / 2)
    s.arrow(xs[1] + W, y1 + H / 2, xs[2] - 4, y1 + H / 2)
    s.elbow([(xs[2] + W / 2, y1 + H), (xs[2] + W / 2, 186), (xs[0] + W / 2, 186), (xs[0] + W / 2, y2 - 4)])
    s.arrow(xs[1] + W / 2, 186, xs[1] + W / 2, y2 - 4)
    s.arrow(xs[2] + W / 2, 186, xs[2] + W / 2, y2 - 4)
    s.text(xs[1] + W / 2 + 8, 180, "trained weights", 11.5, QUIET)
    s.elbow([(xs[0] + 40, y1 + H), (xs[0] + 40, y2 - 4)], QUIET, 1.2, "4 3")
    s.text(xs[0] + 46, y1 + H + 28, "analytical", 11, QUIET)
    s.text(xs[0] + 46, y1 + H + 42, "baselines", 11, QUIET)
    s.rect(24, 356, 712, 46, DELAN_C, DELAN_C, 1.5, fop=0.08)
    s.text(380, 384, "Every model exposes  qdd(q, q̇, τ) → q̈ ; RK4, evaluation and MPPI call nothing else.", 13, INK, "middle", "600")
    s.save("pipeline")


def fig_interface():
    s = SVG(760, 330, "One interface, three models: only qdd changes between comparisons")
    models = [("Analytical", ["hand-derived M, C, g, D"], ANA_C),
              ("MLP", ["black box f(x, sin θ, cos θ,", "ẋ, θ̇, τ_x)"], MLP_C),
              ("DeLaN", ["learned M(θ), V(θ), D", "+ Euler–Lagrange algebra"], DELAN_C)]
    for i, (t, sub, c) in enumerate(models):
        y = 60 + i * 86
        s.box(24, y, 220, 66, t, sub, c, c, 0.08, sw=1.8)
        s.arrow(244, y + 33, 318, 147 + 18 * i)
    s.box(322, 128, 150, 74, "qdd(q, q̇, τ)", ["→ q̈ (batched)"], INK, LIGHT)
    s.arrow(472, 165, 526, 165)
    s.box(530, 124, 90, 82, "RK4", ["h = 0.01 s", "zero-order", "hold on τ"], INK, "white", tsize=13, size=11)
    uses = ["one-step error", "rollouts + energy drift", "MPPI planner", "LQR gain (Jacobian)"]
    for i, u in enumerate(uses):
        y = 66 + i * 58
        s.arrow(620, 165, 630, y + 15)
        s.rect(634, y, 120, 30, GRID, "white", 1, rx=6)
        s.text(694, y + 19, u, 10.5, INK, "middle")
    s.lines(24, 312, ["MPPI makes 300 batched calls of 512 states per plan; the LQR gain is the model's own linearisation at upright."], 11.5, QUIET)
    s.save("interface")


def fig_branches():
    s = SVG(760, 330, "Git history: two implementations of Phases 4–5, and Phase 6 on its own branch")
    yM, yA, yB = 170, 106, 250
    xs = {"459ad0e": 40, "80c9723": 90, "15bca61": 140, "aa8b610": 190, "66df579": 240, "ed0afd5": 300,
          "97be3d9": 390, "37380d0": 470, "5e1c973": 610, "302e08c": 420}
    s.line(30, yM, 700, yM, INK, 2.5)
    s.text(704, yM + 4, "master", 13, INK, weight="600")
    for k in ("459ad0e", "80c9723", "15bca61", "aa8b610", "66df579", "ed0afd5", "37380d0"):
        s.circle(xs[k], yM, 7, INK, "white", 2)
    s.text(40, yM + 26, "Phases 0–2", 11.5, QUIET)
    s.text(215, yM + 26, "Phase 3 grid", 11.5, QUIET, "middle")
    s.text(300, yM + 26, "ed0afd5", 11.5, QUIET, "middle")
    s.text(300, yM + 41, "RESULTS 1–3", 11.5, QUIET, "middle")
    s.text(470, yM + 26, "37380d0", 11.5, QUIET, "middle")
    s.text(470, yM + 41, "merge PR #1", 11.5, QUIET, "middle")
    # phase3-6-code -> PR #1
    s.path(f"M{xs['ed0afd5']} {yM} C335 {yM} 345 {yA} 375 {yA} L{xs['97be3d9']} {yA}", MLP_C, 2.2)
    s.circle(xs["97be3d9"], yA, 7, MLP_C, "white", 2)
    s.path(f"M{xs['97be3d9']} {yA} C425 {yA} 435 {yM} {xs['37380d0']} {yM}", MLP_C, 2.2)
    s.text(60, yA - 4, "phase3-6-code (97be3d9): torch Phase 4–5,", 11.5, MLP_C, weight="600")
    s.text(60, yA + 11, "MPPI + LQR in MuJoCo; merged as PR #1", 11.5, MLP_C)
    # pid-baseline-changed-plant
    s.path(f"M{xs['37380d0']} {yM} C510 {yM} 520 {yA} 560 {yA} L{xs['5e1c973']} {yA}", PID_C, 2.2)
    s.line(xs["5e1c973"], yA, 660, yA, PID_C, 2.2)
    s.circle(xs["5e1c973"], yA, 7, PID_C, "white", 2)
    s.circle(660, yA, 7, PID_C, "white", 2)
    s.line(668, yA, 700, yA, PID_C, 1.5, dash="4 4")
    s.text(496, yA - 30, "pid-baseline-changed-plant (5e1c973, 61f428f),", 11.5, PID_C, weight="600")
    s.text(496, yA - 15, "pushed, not merged: PID + Phase 6 (final)", 11.5, PID_C)
    # pr-2
    s.path(f"M{xs['ed0afd5']} {yM} C340 {yM} 350 {yB} 390 {yB} L{xs['302e08c']} {yB}", DELAN_C, 2.2)
    s.circle(xs["302e08c"], yB, 7, DELAN_C, "white", 2)
    s.line(xs["302e08c"] + 8, yB, 560, yB, DELAN_C, 1.5, dash="4 4")
    s.text(430, yB + 26, "pr-2 = claude-phase3-5-eval (302e08c), not merged:", 11.5, DELAN_C, weight="600")
    s.text(430, yB + 42, "numpy Phase 4–5, θ-table MPPI, PART4/PART5 notes,", 11.5, DELAN_C)
    s.text(430, yB + 58, "issues E1–E5, C1, C2", 11.5, DELAN_C)
    s.text(20, 52, "All branches use the same Phase 3 weights. 5e1c973 copies pr-2's npdyn.py and mppi_np.py.", 11.5, QUIET)
    s.save("branches")


def fig_data_regimes():
    s = SVG(760, 470, "Data: four pools, split by episode, combined into two training regimes")
    pools = [("R: random", "u ~ U[−1, 1] iid", "20 / 5 / 10", BLUE),
             ("E: energy pumping", "Åström–Furuta + OU noise", "20 / 5 / 10", AMBER),
             ("S: LQR balance", "LQR at upright + OU noise", "10 / 3 / 5", GREEN),
             ("U: unforced, undamped", "u = 0, damping = 0", "40 states (test)", QUIET)]
    for i, (t, sub, split, c) in enumerate(pools):
        y = 58 + i * 82
        s.box(24, y, 230, 66, t, [sub, f"train / val / test: {split}"], c, c, 0.08, size=11.5, sw=1.6)
    s.box(330, 70, 190, 86, "Regime A", ["N R_train episodes", "N ∈ {1, 5, 20}", "val: R_val"], BLUE, "white", sw=1.6)
    s.box(330, 190, 190, 96, "Regime B", ["N R + N E + ⌈N/2⌉ S", "N ∈ {5, 20}", "val: R_val + E_val + S_val"], DELAN_C, "white", sw=1.6)
    s.arrow(254, 91, 326, 105, BLUE)
    s.arrow(254, 91, 326, 220, DELAN_C)
    s.arrow(254, 173, 326, 236, DELAN_C)
    s.arrow(254, 255, 326, 256, DELAN_C)
    s.box(580, 70, 160, 86, "Tests", ["R_test: in range", "E_test: OOR sets", "S_test: balance"], INK, LIGHT, size=11.5)
    s.box(580, 190, 160, 96, "Energy drift", ["U pool, 4 groups:", "small, large,", "rotating, fast"], INK, LIGHT, size=11.5)
    s.elbow([(254, 337), (550, 337), (550, 238), (576, 238)], QUIET, 1.3, "4 3")
    s.lines(24, 396, ["Rail-limit rows are dropped from every training set (ISSUES D2).",
                       "The episode subset is drawn with rng([seed, N, regime]):",
                       "each seed sees different episodes (ISSUES D6).",
                       "Regime A never sees the pole above horizontal: the extrapolation test."], 11.5, QUIET, dy=16)
    s.save("data_regimes")


def fig_rollout_windows():
    s = SVG(760, 260, "Rollout windows: 2 s long, a new start every 25 steps, rail-touching windows dropped")
    x0, x1 = 60, 700
    ax = lambda k: x0 + (x1 - x0) * k / 1000
    s.line(x0, 210, x1, 210, INK, 1.5)
    for k in range(0, 1001, 100):
        s.line(ax(k), 206, ax(k), 214, INK, 1)
        s.text(ax(k), 230, str(k), 11, QUIET, "middle")
    s.text(x1, 248, "step (100 Hz) within a 10 s test episode", 11.5, QUIET, "end")
    s.rect(ax(640), 50, ax(700) - ax(640), 160, RED, RED, 0, rx=0, fop=0.08)
    s.text(ax(670), 64, "rail rows", 11, RED, "middle")
    for i, k0 in enumerate(range(0, 801, 25)):
        if i > 22:
            break
        y = 74 + (i % 11) * 11
        bad = k0 + 200 > 640 and k0 < 700
        c = RED if bad else DELAN_C
        s.line(ax(k0), y, ax(k0 + 200), y, c, 3.5, op=0.85)
    s.text(ax(0), 52, "each bar = one window (200 steps)", 11.5, DELAN_C)
    for k, lab in ((50, "0.5 s"), (100, "1 s"), (200, "2 s")):
        s.line(ax(k), 70, ax(k), 200, AMBER, 1, dash="3 3")
        s.text(ax(k) + 3, 200, lab, 11, AMBER, "start", "600")
    s.save("rollout_windows")


# =====================================================================================
# 4. models
# =====================================================================================
def fig_mlp():
    s = SVG(760, 250, "Baseline MLP: 6 inputs → 3 × 128 softplus → 2 outputs (34 178 parameters)")
    y, h = 70, 110
    blocks = [("inputs", ["x, sin θ, cos θ,", "ẋ, θ̇, τ_x"], 110, LIGHT),
              ("standardise", ["(φ − μ_φ) / s_φ", "train stats"], 104, "white"),
              ("128", ["Linear +", "softplus"], 74, "white"),
              ("128", ["Linear +", "softplus"], 74, "white"),
              ("128", ["Linear +", "softplus"], 74, "white"),
              ("2", ["Linear"], 60, "white"),
              ("de-standardise", ["ŷ ⊙ σ_q̈ + μ_q̈"], 110, LIGHT)]
    x = 20
    prev = None
    for t, rows, w, fill in blocks:
        s.box(x, y, w, h, t, rows, MLP_C if fill == "white" else INK, fill, size=11.5, tsize=13)
        if prev is not None:
            s.arrow(prev, y + h / 2, x - 3, y + h / 2, MLP_C)
        prev = x + w
        x += w + 18
    s.text(prev - 55, y + h + 22, "→ (ẍ, θ̈)", 13, INK, "middle", "600")
    s.lines(20, 222, ["No structure: affine-in-τ, quadratic-in-q̇, x-independence and energy balance must all be learned from data,",
                      "and none is guaranteed outside the data. Same activation as DeLaN, so smoothness is not a confound."], 11.5, QUIET, dy=15)
    s.save("mlp")


def fig_delan():
    s = SVG(760, 590, "DeLaN forward pass: two small networks of θ, then exact Euler–Lagrange algebra")
    # inputs
    s.box(20, 60, 160, 70, "θ", ["(sin θ, cos θ)", "d/dθ: (cos θ, −sin θ)"], INK, LIGHT, size=11.5)
    s.box(20, 330, 160, 70, "q̇ = (ẋ, θ̇),  τ", ["τ = (10u, 0)"], INK, LIGHT, size=11.5)
    # networks
    s.box(220, 44, 180, 86, "L-net (dual MLP)", ["2 → 128 → 128 → 3", "outputs r11, l21, r22", "and their d/dθ"], DELAN_C, DELAN_C, 0.08, size=11.5)
    s.box(220, 160, 180, 78, "V-net (dual MLP)", ["2 → 128 → 128 → 1", "outputs V and V′"], DELAN_C, DELAN_C, 0.08, size=11.5)
    s.arrow(180, 90, 216, 88, DELAN_C)
    s.arrow(180, 104, 216, 190, DELAN_C)
    s.box(220, 280, 180, 56, "gravity g = (0, V′)", ["V itself is never used"], INK, "white", size=11.5)
    s.arrow(310, 238, 310, 276, INK)
    # Cholesky
    s.box(440, 44, 300, 116, "Cholesky:  M = L Lᵀ + ε I", ["l11 = sp(r11) > 0,  l22 = sp(r22) > 0",
                                                        "M11 = l11² + ε,  M12 = l11 l21", "M22 = l21² + l22² + ε",
                                                        "M′ by the product rule"], INK, "white", size=11.5)
    s.arrow(400, 88, 436, 96, INK)
    # Coriolis directly below Cholesky
    s.box(440, 196, 300, 104, "Coriolis + damping", ["C q̇ = Ṁ q̇ − ½ ∂q(q̇ᵀ M q̇)",
                                                    "= ( θ̇ (M′11 ẋ + M′12 θ̇),  ½ M′22 θ̇² − ½ M′11 ẋ² )",
                                                    "D q̇ with D = diag(sp(d)) ≥ 0"], INK, "white", size=11.5)
    s.arrow(560, 160, 560, 192, INK)
    s.text(566, 182, "M′", 12, INK)
    s.elbow([(180, 350), (200, 350), (200, 258), (436, 258)], INK)
    s.text(206, 252, "q̇", 12, INK)
    # right-hand side
    s.box(440, 336, 300, 66, "b = τ − C q̇ − g − D q̇", ["right-hand side of M q̈ = b"], INK, "white", size=11.5)
    s.arrow(590, 300, 590, 332, INK)
    s.elbow([(400, 308), (420, 308), (420, 360), (436, 360)], INK)
    s.text(406, 326, "g", 12, INK)
    s.arrow(180, 385, 436, 385, INK)
    s.text(300, 379, "τ", 12, INK)
    # solve
    s.box(440, 440, 300, 66, "q̈ = M⁻¹ b", ["closed-form 2×2 solve;  ‖M⁻¹‖ ≤ 1/ε = 1000"], DELAN_C, DELAN_C, 0.12, sw=2, size=11.5)
    s.arrow(590, 402, 590, 436, INK)
    s.elbow([(740, 70), (752, 70), (752, 473), (744, 473)], INK)
    s.text(752, 62, "M", 12, INK, "middle")
    # free extras
    s.box(20, 440, 190, 66, "Inverse dynamics", ["τ̂ = M q̈ + C q̇ + g + D q̇"], QUIET, "white", size=11.5)
    s.box(226, 440, 190, 66, "Energy", ["H = ½ q̇ᵀ M q̇ + V"], QUIET, "white", size=11.5)
    s.text(20, 432, "available for free:", 11.5, QUIET)
    s.lines(20, 540, ["Guaranteed for every weight: M ≻ 0;  q̇ᵀ(Ṁ − 2C)q̇ = 0, so dH/dt = q̇ᵀ(τ − D q̇);",
                      "q̈ exactly quadratic in q̇ and affine in τ; no dependence on x.   Parameters: 17 283 + 17 025 + 2 = 34 310."], 11.5, QUIET, dy=16)
    s.save("delan")


def fig_dual_layer():
    s = SVG(760, 330, "One dual layer: forward carries (h, h′ = dh/dθ); backward brings σ′ = σ(1 − σ)")
    s.box(20, 70, 150, 80, "(h, h′)", ["value and", "θ-derivative"], INK, LIGHT, size=11.5)
    s.box(230, 60, 220, 100, "Linear (W, b)", ["z = W h + b", "z′ = W h′", "(bias has no θ-derivative)"], DELAN_C, "white", size=11.5)
    s.box(510, 60, 230, 100, "softplus", ["h⁺ = sp(z)", "h⁺′ = σ(z) ⊙ z′", "(chain rule)"], DELAN_C, "white", size=11.5)
    s.arrow(170, 110, 226, 110, DELAN_C, 2)
    s.arrow(450, 110, 506, 110, DELAN_C, 2)
    s.text(380, 54 - 4, "forward", 12, DELAN_C, "middle", "600")
    # backward
    y = 205
    s.text(380, y - 10, "backward (given h̄⁺ and h̄⁺′ from the layer above)", 12, RED, "middle", "600")
    s.rect(20, y, 720, 92, RED, RED, 1.2, fop=0.05)
    r1, r2, r3 = y + 26, y + 52, y + 78
    s.text(36, r1, "z̄ = σ(z) ⊙ h̄⁺ + σ(z)(1 − σ(z)) ⊙ z′ ⊙ h̄⁺′", 12.5)
    s.text(470, r1, "z̄′ = σ(z) ⊙ h̄⁺′", 12.5)
    s.text(36, r2, "∂L/∂W = z̄ hᵀ + z̄′ h′ᵀ", 12.5)
    s.text(250, r2, "∂L/∂b = z̄", 12.5)
    s.text(380, r2, "h̄ = Wᵀ z̄", 12.5)
    s.text(500, r2, "h̄′ = Wᵀ z̄′", 12.5)
    s.text(36, r3, "The second term of z̄ contains softplus's SECOND derivative σ(1 − σ); with ReLU it is 0 almost everywhere.", 12, RED)
    s.save("dual_layer")


def fig_backprop():
    s = SVG(760, 690, "Gradient of the forward loss through DeLaN, stage by stage (checked to 10⁻⁸)")
    rows = [
        ("Loss", "L = (1/n) Σᵢ ‖Σ⁻¹(q̈̂ᵢ − q̈ᵢ)‖²", "e = ∂L/∂q̈̂ = (2/n) Σ⁻² (q̈̂ − q̈)"),
        ("1. Linear solve (adjoint)", "M q̈ = b  ⇒  dq̈ = M⁻¹(db − dM q̈)", "λ = M⁻¹ e;   b̄ = λ;   M̄ = −λ q̈ᵀ"),
        ("2. Right-hand side b", "b = τ − C q̇ − g − D q̇", "M̄′₁₁ = −λ₁θ̇ẋ + ½λ₂ẋ²,  M̄′₁₂ = −λ₁θ̇²,  M̄′₂₂ = −½λ₂θ̇²,  V̄′ = −λ₂,  d̄ = −λ ⊙ q̇"),
        ("3. Cholesky map", "M = LLᵀ + εI, M′ by product rule", "l̄₁₁ = 2l₁₁M̄₁₁ + l₂₁M̄₁₂ + 2l′₁₁M̄′₁₁ + l′₂₁M̄′₁₂,  … (§8.5)"),
        ("4. Softplus heads", "l = sp(r),  l′ = σ(r) r′", "r̄ = σ(r) l̄ + σ(r)(1 − σ(r)) r′ l̄′,   r̄′ = σ(r) l̄′"),
        ("5. Dual networks", "(h, h′) through each layer", "see the dual-layer figure; stops at (sin θ, cos θ)"),
        ("6. Clip and Adam", "‖G‖ ≤ 10, then Adam", "θ ← θ − η_t m̂ / (√v̂ + 10⁻⁸)"),
    ]
    y = 52
    for i, (t, a, b) in enumerate(rows):
        h = 70
        c = RED if i == 1 else DELAN_C
        s.rect(20, y, 720, h, c, c, 1.3, fop=0.05)
        s.text(36, y + 24, t, 13.5, INK, weight="600")
        s.text(300, y + 24, a, 12.5, INK)
        s.text(36, y + 50, b, 12.5, c if i > 0 else INK)
        if i < len(rows) - 1:
            s.arrow(380, y + h, 380, y + h + 12, RED, 1.6)
        y += h + 14
    s.text(20, 672, "Conditioning: ‖λ‖ ≤ ‖e‖ / μ_min(M) ≤ ‖e‖ / ε, so a nearly singular M amplifies gradients (ISSUES T1) — hence ε and clipping.", 11.5, QUIET)
    s.save("backprop")


def fig_lr():
    s = SVG(760, 330, "Learning rate: cosine decay over 30 000 steps, and why early stopping cut DeLaN runs (T3)")
    ax = Axes(s, 100, 56, 470, 210, (0, 30000), (0, 1.05e-3))
    ax.frame([(0, "0"), (10000, "10k"), (20000, "20k"), (30000, "30k")],
             [(0, "0"), (0.25e-3, "2.5e-4"), (0.5e-3, "5e-4"), (0.75e-3, "7.5e-4"), (1e-3, "1e-3")], "gradient step", "η_t")
    ax.band(10000, 15000, 0, 1.05e-3, RED, 0.10)
    xs = linspace(0, 30000, 300)
    f = lambda t: 1e-5 + 0.5 * (1e-3 - 1e-5) * (1 + math.cos(math.pi * t / 30000))
    ax.curve(xs, [f(t) for t in xs], BLUE, 2.4)
    ax.s.circle(ax.X(10000), ax.Y(f(10000)), 5, BLUE, BLUE)
    ax.s.text(ax.X(10000) + 8, ax.Y(f(10000)) - 8, "η = 0.75 × 10⁻³ at 10k", 12, BLUE, weight="600")
    ax.s.text(ax.X(12500), ax.Y(0.12e-3), "patience: 10 evals", 11, RED, "middle")
    ax.s.text(ax.X(12500), ax.Y(0.05e-3), "= 5000 steps", 11, RED, "middle")
    x = 598
    s.rect(x - 12, 56, 166, 210, GRID, LIGHT, 1)
    s.lines(x, 78, ["η_t = η_min + ½(η₀ − η_min)", "        × (1 + cos(π t / T))"], 11, dy=15)
    s.lines(x, 124, ["Three DeLaN runs spiked", "after their best eval at", "~10k, while η was still",
                     "high, and stopped at", "14.5–15k steps.", "Fix proposed: no early stop,", "keep best checkpoint."], 11, QUIET, dy=15)
    s.save("lr_schedule")


# =====================================================================================
# 5. control
# =====================================================================================
def fig_mppi_loop():
    s = SVG(760, 470, "MPPI: one planning iteration (repeated at 50–100 Hz)")
    cx = [40, 290, 540]
    W, H = 190, 84
    steps = [
        (cx[0], 60, "1. Sample noise", ["K = 512 AR(1) sequences", "ε_k ∈ ℝ^H, σ = 0.5, a = 0.8"]),
        (cx[1], 60, "2. Roll out (batched)", ["U + ε_k through the MODEL", "RK4, Δt = 0.02 s, H = 75"]),
        (cx[2], 60, "3. Cost", ["S_k = Σ c(s, u) + 10 c(s_H)", "diverged → worst cost"]),
        (cx[2], 210, "4. Temperature", ["bisect log λ so that", "ESS = 1/Σw² ∈ [51, 102]"]),
        (cx[1], 210, "5. Weights", ["w_k ∝ exp(−(S_k − min S)/λ)", "(control-cost term γ = 0)"]),
        (cx[0], 210, "6. Update", ["U ← clip(U + Σ w_k ε_k)", "warm start: shift U by 1"]),
    ]
    for x, y, t, rows in steps:
        s.box(x, y, W, H, t, rows, DELAN_C if t.startswith("2") else INK, "white", size=11.5)
    s.arrow(cx[0] + W, 102, cx[1] - 4, 102)
    s.arrow(cx[1] + W, 102, cx[2] - 4, 102)
    s.arrow(cx[2] + W / 2, 144, cx[2] + W / 2, 206)
    s.arrow(cx[2], 252, cx[1] + W + 4, 252)
    s.arrow(cx[1], 252, cx[0] + W + 4, 252)
    s.elbow([(cx[0] + 30, 210), (cx[0] + 30, 160), (cx[0] + 30, 148)], QUIET, 1.3, "4 3")
    s.text(cx[0] + 38, 182, "next plan", 11, QUIET)
    # plant
    s.box(cx[0], 340, W, 70, "apply u = U₀", ["held for 0.02 s"], INK, LIGHT, size=11.5)
    s.box(cx[1], 340, W + 40, 70, "Plant: MuJoCo (master)", ["or analytical RK4 (pr-2)"], ANA_C, ANA_C, 0.08, size=11.5)
    s.arrow(cx[0] + W / 2, 294, cx[0] + W / 2, 336)
    s.arrow(cx[0] + W, 375, cx[1] - 4, 375)
    s.elbow([(cx[1] + W + 40, 375), (510, 375), (510, 172), (cx[1] + W / 2, 172), (cx[1] + W / 2, 148)], ANA_C, 1.6)
    s.text(518, 310, "measured state s:", 11.5, ANA_C, weight="600")
    s.text(518, 325, "every rollout starts here", 11.5, ANA_C)
    s.text(40, 446, "Only step 2 touches the model, so swapping analytical / MLP / DeLaN is the only difference between closed-loop runs.", 11.5, QUIET)
    s.save("mppi_loop")


def fig_kl():
    s = SVG(760, 330, "MPPI's update, in one dimension: reweight samples by exp(−S/λ), move to the weighted mean")
    ax = Axes(s, 80, 56, 470, 210, (-3, 3.5), (0, 1.05))
    ax.frame([(-2, "−2"), (-1, "−1"), (0, "0 = U"), (1, "1"), (2, "2"), (3, "3")], [(0, "0"), (0.5, "0.5"), (1, "1")],
             "control value v (one time step, illustrative)", "density / weight", grid=False)
    xs = linspace(-3, 3.5, 400)
    q = [math.exp(-0.5 * x * x) for x in xs]
    S = [1.2 * (x - 1.6) ** 2 for x in xs]
    lam = 1.0
    qs = [a * math.exp(-c / lam) for a, c in zip(q, S)]
    m = max(qs)
    qs = [v / m for v in qs]
    Smax = max(S)
    ax.curve(xs, q, QUIET, 2)
    ax.curve(xs, [c / Smax for c in S], AMBER, 1.6, "5 4")
    ax.curve(xs, qs, DELAN_C, 2.4)
    num = sum(x * v for x, v in zip(xs, qs))
    den = sum(qs)
    mean = num / den
    ax.s.line(ax.X(0), ax.Y(0), ax.X(0), ax.Y(1.0), QUIET, 1.2, dash="3 3")
    ax.s.line(ax.X(mean), ax.Y(0), ax.X(mean), ax.Y(1.0), DELAN_C, 1.6, dash="3 3")
    ax.s.arrow(ax.X(0), ax.Y(0.93), ax.X(mean) - 3, ax.Y(0.93), DELAN_C, 2)
    ax.s.text(ax.X(0) - 6, ax.Y(0.93) + 4, "Σ w_k ε_k", 12, DELAN_C, "end", "600")
    x = 578
    s.rect(x - 12, 56, 182, 210, GRID, LIGHT, 1)
    items = [(QUIET, "sampling q_U = N(U, σ²)"), (AMBER, "cost S(v) (scaled)"), (DELAN_C, "q* ∝ q_U · e^(−S/λ)")]
    for i, (c, lab) in enumerate(items):
        y = 80 + i * 26
        s.line(x, y - 4, x + 22, y - 4, c, 2.4, dash="5 4" if c == AMBER else None)
        s.text(x + 28, y, lab, 11.5)
    s.lines(x, 176, ["New plan = mean of q*,", "estimated by self-", "normalised importance", "weights w_k over K samples."], 11.5, QUIET, dy=15)
    s.save("mppi_update")


def fig_modes():
    s = SVG(760, 330, "Two modes with hysteresis: swing-up far from upright, linear feedback near it")
    s.box(40, 110, 250, 110, "Swing-up mode", ["MPPI (model-based)", "or PID baseline: energy pump", "u ∝ −(d − d_ref) sign(θ̇ cos θ)"], INK, "white", size=11.5)
    s.box(470, 110, 250, 110, "Balance mode", ["LQR with K from the model's", "own Jacobian (master MPPI)", "or two PID loops (θ and x)"], GREEN, GREEN, 0.08, size=11.5, sw=1.8)
    s.path("M290 140 C350 100 410 100 470 140", INK, 1.6, end=True)
    s.path("M470 190 C410 230 350 230 290 190", RED, 1.6, end=True)
    s.text(380, 92, "enter: |θ| < 0.3, |θ̇| < 2, |x| < 1.6", 12, INK, "middle", "600")
    s.text(380, 252, "leave: |θ| > 0.6 or |θ̇| > 4", 12, RED, "middle", "600")
    s.text(380, 268, "(pr-2: 0.5; hand-over implemented but disabled there)", 11, QUIET, "middle")
    s.circle(165, 66, 7, INK, INK)
    s.arrow(165, 73, 165, 106)
    s.text(176, 70, "start: hanging, θ ≈ π", 11.5, QUIET)
    s.lines(40, 300, ["The gap between the entry box and the exit box (hysteresis) stops the controller chattering between modes.",
                      "Success = balanced (|wrap θ| < 0.2, |θ̇| < 1) for 2 s within 10 s, rail never touched."], 11.5, QUIET, dy=16)
    s.save("modes")


def fig_amplitude():
    s = SVG(760, 340, "PID swing-up without parameters: measure the swing amplitude A, infer the energy deficit")
    px, py, R = 200, 80, 190
    A = math.radians(70)
    s.line(120, py, 280, py, GRID, 3)
    s.circle(px, py, 5, INK, "white", 1.5)
    s.line(px, py, px, py + R + 20, BLUE, 1.2, dash="5 4")
    s.text(px - 6, py + R + 34, "hanging, θ = π", 11.5, BLUE, "middle")
    s.add(f'<path d="M{px - R * math.sin(A):.1f} {py + R * math.cos(A):.1f} A{R} {R} 0 0 0 {px + R * math.sin(A):.1f} {py + R * math.cos(A):.1f}" '
          f'fill="none" stroke="{GRID}" stroke-dasharray="4 4"/>')
    tip = (px + R * math.sin(A), py + R * math.cos(A))
    s.line(px, py, tip[0], tip[1], INK, 9)
    s.line(px, py, tip[0], tip[1], "#9ca3af", 6)
    r = 70
    s.path(f"M{px:.1f} {py + r:.1f} A{r} {r} 0 0 0 {px + r * math.sin(A):.1f} {py + r * math.cos(A):.1f}", PID_C, 2, end=True)
    s.text(px + 30, py + r + 22, "A", 16, PID_C, "middle", "600", italic=True)
    s.text(tip[0] - 4, tip[1] + 24, "turning point (θ̇ = 0)", 11.5, QUIET, "end")
    x = 400
    s.rect(x - 12, 56, 350, 250, GRID, LIGHT, 1)
    s.lines(x, 80, ["Energy above hanging at amplitude A:"], 12.5, weight="600")
    s.lines(x, 100, ["E − E_hang = m_p g l (1 − cos A)"], 12.5)
    s.lines(x, 130, ["Upright needs 2 m_p g l, so the deficit is"], 12.5, weight="600")
    s.lines(x, 150, ["d = (1 + cos A) / 2 ∈ [0, 1]"], 12.5)
    s.lines(x, 170, ["(1 at rest hanging, 0 at upright)"], 11.5, QUIET)
    s.lines(x, 200, ["Pump (sign from dE_p/dt = −a cos θ θ̇ ẍ):"], 12.5, weight="600")
    s.lines(x, 220, ["u = −k_E (d − d_ref) tanh(θ̇ cos θ / w)", "     − k_cx x − k_cv ẋ"], 12.5, dy=18)
    s.lines(x, 270, ["No J, m_p l, masses or gear are used.", "A resets at each turning point (θ̇ changes sign)."], 11.5, QUIET, dy=15)
    s.save("pid_amplitude")


def fig_changed_plant():
    s = SVG(760, 380, "Phase 6 plants: a uniformly longer pole (l → s l, I_c → s² I_c) is slower and needs more energy")
    py = 70
    for i, sc in enumerate((1, 2, 3)):
        px = 130 + i * 230
        l = L_COM * sc
        Jx = I_C * sc ** 2 + M_P * l ** 2
        a = M_P * l
        w = math.sqrt(a * G * M_T / (M_T * Jx - a * a))
        L = 75 * sc
        s.line(px - 60, py, px + 60, py, GRID, 3)
        s.rect(px - 24, py - 12, 48, 24, INK, "#e5e7eb", 1.3, rx=3)
        s.line(px, py, px, py + L, INK, 9)
        s.line(px, py, px, py + L, "#9ca3af", 6)
        s.circle(px, py + L / 2, 4.5, RED, RED)
        s.circle(px, py, 3.5, INK, "white", 1.2)
        name = ["standard", "long2 (×2)", "long3 (×3)"][i]
        s.text(px + 30, py + 40, name, 13, INK, weight="600")
        s.lines(px + 30, py + 60, [f"l = {l:.1f} m", f"J = {Jx:.4f} kg m²", f"ω = {w:.3f} rad/s", f"period {2 * math.pi / w:.2f} s"], 11.5, QUIET, dy=15)
    s.text(20, 350, "ω² = m_p g l M_t / (M_t J − (m_p l)²) scales as 1/s; the upright instability rate drops by the same factor 1/√s.", 11.5, QUIET)
    s.text(20, 366, "Upright needs 2 m_p g l, which grows ×s. Frozen PID gains and the standard-plant equations both fail here.", 11.5, QUIET)
    s.save("changed_plant")


def main():
    for f in (fig_geometry, fig_angles, fig_velocity, fig_centripetal, fig_energy_landscape, fig_phase_portrait,
              fig_error_growth, fig_pipeline, fig_interface, fig_branches, fig_data_regimes, fig_rollout_windows,
              fig_mlp, fig_delan, fig_dual_layer, fig_backprop, fig_lr, fig_mppi_loop, fig_kl, fig_modes,
              fig_amplitude, fig_changed_plant):
        f()


if __name__ == "__main__":
    main()
