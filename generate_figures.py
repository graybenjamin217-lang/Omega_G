#!/usr/bin/env python3
"""
Generate publication-quality figures for:
"The Variable-Exponent Feedback Operator Omega_G and Its Odd Extension
on Unital C*-Algebras" (Paper 1).

Usage:
    python generate_figures.py          # Writes 300-DPI PNGs to figures/
    python generate_figures.py --pdf    # Also writes vector PDFs to figures/
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. Unified Academic Style & Muted Colorblind-Safe Palette
# ---------------------------------------------------------------------------

NAVY = "#1F4E79"
TEAL = "#2A7B6F"
RUST = "#B23A2B"
AMBER = "#C68B2C"
SLATE = "#4A5568"
LIGHT_NAVY = "#D9E6F2"
LIGHT_RUST = "#F6DFDC"
LIGHT_GRAY = "#ECEFF2"


def configure_style() -> None:
    """Lock a consistent LaTeX-matched publication style across all figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 10.5,
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#999999",
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.8,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


# ---------------------------------------------------------------------------
# 2. Core Scalar & Hermitian Functional Calculus Helpers
# ---------------------------------------------------------------------------

def f_pos(x: np.ndarray | float) -> np.ndarray:
    """Scalar generator f(x) = x^(1/x - 1) on [0, inf), f(0) = 0."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    mask = arr > 1e-12
    xm = arr[mask]
    # Use log-form for numerical stability; clip huge negative exponents cleanly
    expo = ((1.0 - xm) / xm) * np.log(xm)
    out[mask] = np.where(expo > -700.0, np.exp(np.maximum(expo, -700.0)), 0.0)
    return out


def f_odd(x: np.ndarray | float) -> np.ndarray:
    """Smooth odd extension f_odd(x) = sgn(x) * f(|x|) on R."""
    arr = np.asarray(x, dtype=np.float64)
    return np.sign(arr) * f_pos(np.abs(arr))


def f_prime(x: np.ndarray | float) -> np.ndarray:
    """First derivative f'(x) = f(x) * (1 - x - ln x) / x^2 on (0, inf)."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    mask = arr > 1e-3
    xm = arr[mask]
    out[mask] = f_pos(xm) * (1.0 - xm - np.log(xm)) / (xm * xm)
    return out


def f_second(x: np.ndarray | float) -> np.ndarray:
    """Second derivative f''(x) on (0, inf)."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    mask = arr > 1e-3
    xm = arr[mask]
    term1 = ((1.0 - xm - np.log(xm)) / (xm * xm)) ** 2
    term2 = (xm - 3.0 + 2.0 * np.log(xm)) / (xm ** 3)
    out[mask] = f_pos(xm) * (term1 + term2)
    return out


def bisect(func, a: float, b: float, tol: float = 1e-14, max_iter: int = 100) -> float:
    """Simple bisection solver so the script has zero SciPy dependency."""
    fa = func(a)
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        fm = func(mid)
        if abs(fm) < tol or 0.5 * (b - a) < tol:
            return mid
        if np.sign(fa) == np.sign(fm):
            a, fa = mid, fm
        else:
            b = mid
    return 0.5 * (a + b)


def herm_expm(A: np.ndarray) -> np.ndarray:
    """Exact matrix exponential for a Hermitian matrix via eigendecomposition."""
    vals, vecs = np.linalg.eigh(A)
    return (vecs * np.exp(vals)) @ vecs.conj().T


def omega_g_hermitian(A: np.ndarray) -> np.ndarray:
    """Apply Omega_G via continuous functional calculus on a positive Hermitian matrix."""
    vals, vecs = np.linalg.eigh(A)
    return (vecs * f_pos(np.maximum(vals, 0.0))) @ vecs.conj().T


# Exact constants verified directly from the definitions
X_MAX = bisect(lambda t: float(f_pos(t)) - 0.5, 1.0, 5.0)
X_CRIT = bisect(lambda t: float(f_prime(t)) - 1.0, 0.5, 1.0)
DELTA = 1.0 - X_CRIT
K_DELTA = (1.0 - float(f_pos(X_CRIT))) / (DELTA ** 2)
C_DELTA = 0.5 * abs(float(f_second(X_CRIT)))


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, write_pdf: bool) -> None:
    fig.savefig(out_dir / f"{stem}.png")
    if write_pdf:
        fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Figure 1: Scalar Generator f_odd(x), Fixed Points, and Global Basins
# ---------------------------------------------------------------------------

def build_fig1(out_dir: Path, write_pdf: bool) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.0))

    x = np.linspace(-4.0, 4.0, 2000)
    y = f_odd(x)

    # Shaded dynamical basins
    ax.axvspan(0.5, X_MAX, color=LIGHT_NAVY, alpha=0.65, label=r"$B(+1) = (\frac{1}{2}, x_{\max})$")
    ax.axvspan(-X_MAX, -0.5, color=LIGHT_RUST, alpha=0.65, label=r"$B(-1) = (-x_{\max}, -\frac{1}{2})$")
    ax.axvspan(-0.5, 0.5, color=LIGHT_GRAY, alpha=0.80, label=r"$B(0)$")
    ax.axvspan(X_MAX, 4.0, color=LIGHT_GRAY, alpha=0.80)
    ax.axvspan(-4.0, -X_MAX, color=LIGHT_GRAY, alpha=0.80)

    # Boundary vertical guides
    for bx in (-X_MAX, -0.5, 0.5, X_MAX):
        ax.axvline(bx, color=SLATE, linestyle=":", linewidth=0.9, alpha=0.8)

    # Diagonal y = x and generator curve
    ax.plot(x, x, color=SLATE, linestyle="--", linewidth=1.1, alpha=0.8, label=r"$y = x$")
    ax.plot(x, y, color=NAVY, linewidth=2.0, label=r"$f_{\mathrm{odd}}(x)$")

    # Superattracting fixed points {-1, 0, +1}
    ax.scatter(
        [-1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        color=NAVY,
        edgecolor="white",
        s=52,
        zorder=5,
        label=r"Superattractors $\{-1, 0, +1\}$",
    )

    # Hyperbolic repellers {-1/2, +1/2}
    ax.scatter(
        [-0.5, 0.5],
        [-0.5, 0.5],
        facecolor="white",
        edgecolor=RUST,
        linewidth=1.6,
        s=54,
        zorder=5,
        label=r"Repellers $\pm \frac{1}{2}$",
    )

    # Pre-fixed outer boundary points (+/- x_max, +/- 1/2)
    ax.scatter(
        [-X_MAX, X_MAX],
        [-0.5, 0.5],
        marker="D",
        color=AMBER,
        edgecolor="white",
        s=42,
        zorder=5,
        label=r"Boundary $\pm x_{\max}$",
    )

    # Clean non-overlapping annotations for +/- x_max
    ax.annotate(
        rf"$x_{{\max}} \approx {X_MAX:.2f}$",
        xy=(X_MAX, 0.5),
        xytext=(X_MAX + 0.12, 0.85),
        fontsize=9,
        color=SLATE,
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.8),
    )
    ax.annotate(
        rf"$-x_{{\max}} \approx -{X_MAX:.2f}$",
        xy=(-X_MAX, -0.5),
        xytext=(-3.88, -0.95),
        fontsize=9,
        color=SLATE,
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.8),
    )

    ax.axhline(0.0, color="#333333", linewidth=0.7, alpha=0.5)
    ax.axvline(0.0, color="#333333", linewidth=0.7, alpha=0.5)
    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(-1.35, 1.35)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$f_{\mathrm{odd}}(x)$")
    ax.legend(loc="upper left", ncol=2, fontsize=8.3)

    save_figure(fig, out_dir, "fig1_generator_basins", write_pdf)


# ---------------------------------------------------------------------------
# 4. Figure 2: Iterates f_odd^(o n)(x) Sharpening into the Three-Tier Gate
# ---------------------------------------------------------------------------

def build_fig2(out_dir: Path, write_pdf: bool) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 3.8))

    x = np.linspace(-4.0, 4.0, 3000)
    iter_counts = [1, 2, 3, 5, 10]
    colors = ["#A9C4DF", "#6B9AC4", "#3B75AF", TEAL, NAVY]
    widths = [1.3, 1.4, 1.5, 1.7, 2.0]

    # Compute iterates sequentially
    y = x.copy()
    curves = {}
    for k in range(1, max(iter_counts) + 1):
        y = f_odd(y)
        if k in iter_counts:
            curves[k] = y.copy()

    # Exact limiting three-tier step function P_+ - P_-
    limit_step = np.where((x > 0.5) & (x < X_MAX), 1.0, 0.0) - np.where(
        (x < -0.5) & (x > -X_MAX), 1.0, 0.0
    )
    ax.plot(
        x,
        limit_step,
        color=RUST,
        linestyle="--",
        linewidth=1.3,
        alpha=0.85,
        label=r"Limit $\mathbf{1}_{B(+1)} - \mathbf{1}_{B(-1)}$",
    )

    for n, col, lw in zip(iter_counts, colors, widths):
        ax.plot(x, curves[n], color=col, linewidth=lw, label=rf"$n = {n}$")

    for bx in (-X_MAX, -0.5, 0.5, X_MAX):
        ax.axvline(bx, color=SLATE, linestyle=":", linewidth=0.8, alpha=0.65)

    ax.axhline(0.0, color="#333333", linewidth=0.7, alpha=0.45)
    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(-1.18, 1.18)
    ax.set_xlabel(r"Spectral parameter $\lambda$")
    ax.set_ylabel(r"$f_{\mathrm{odd}}^{\circ n}(\lambda)$")
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)

    save_figure(fig, out_dir, "fig2_spectral_gate_iterates", write_pdf)


# ---------------------------------------------------------------------------
# 5. Figure 3: Contraction Window & Quadratic Error Decay (Two-Panel)
# ---------------------------------------------------------------------------

def build_fig3(out_dir: Path, write_pdf: bool) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.7))

    # Panel (a): |f'(x)| on (0, 2.5] highlighting [1 - delta, 1 + delta]
    x = np.linspace(0.05, 2.5, 1500)
    abs_fp = np.abs(f_prime(x))

    ax1.axvspan(
        1.0 - DELTA,
        1.0 + DELTA,
        color=LIGHT_NAVY,
        alpha=0.75,
        label=r"$[1-\delta, 1+\delta]$",
    )
    ax1.axhline(1.0, color=RUST, linestyle="--", linewidth=1.1, label=r"$|f'(x)| = 1$")
    ax1.plot(x, abs_fp, color=NAVY, linewidth=1.9, label=r"$|f'(x)|$")

    ax1.scatter(
        [X_CRIT],
        [1.0],
        color=RUST,
        edgecolor="white",
        s=48,
        zorder=5,
    )
    ax1.annotate(
        rf"$x_{{\mathrm{{crit}}}} \approx {X_CRIT:.4f}$",
        xy=(X_CRIT, 1.0),
        xytext=(X_CRIT + 0.22, 1.45),
        fontsize=8.8,
        color=SLATE,
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.8),
    )

    ax1.set_xlim(0.05, 2.5)
    ax1.set_ylim(0.0, 2.75)
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$|f'(x)|$")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.text(0.03, 0.94, "(a)", transform=ax1.transAxes, fontweight="bold", va="top")

    # Panel (b): Quadratic error decay from worst-case boundary e_0 = delta
    steps = np.arange(0, 6)
    e_actual = [DELTA]
    val = X_CRIT
    for _ in steps[1:]:
        val = float(f_pos(val))
        e_actual.append(abs(val - 1.0))

    # Avoid log(0) once machine precision is reached
    e_actual_arr = np.maximum(np.array(e_actual), 1e-16)
    e_sharp = (1.0 / K_DELTA) * (K_DELTA * DELTA) ** (2.0 ** steps)
    e_lagrange = (1.0 / C_DELTA) * (C_DELTA * DELTA) ** (2.0 ** steps)

    ax2.semilogy(
        steps,
        e_lagrange,
        color=RUST,
        linestyle=":",
        marker="s",
        markersize=4.5,
        label=rf"Lagrange bound ($C_\delta \approx {C_DELTA:.2f}$)",
    )
    ax2.semilogy(
        steps,
        e_sharp,
        color=TEAL,
        linestyle="--",
        marker="^",
        markersize=5.0,
        label=rf"Sharp bound ($K_\delta \approx {K_DELTA:.2f}$)",
    )
    ax2.semilogy(
        steps,
        e_actual_arr,
        color=NAVY,
        linestyle="-",
        marker="o",
        markersize=5.2,
        label=r"Actual $|f^{\circ n}(x_{\mathrm{crit}}) - 1|$",
    )

    ax2.axhline(1e-16, color=SLATE, linestyle="-.", linewidth=0.8, alpha=0.6)
    ax2.text(0.15, 2.3e-16, "float64 floor", fontsize=8.0, color=SLATE)
    ax2.set_xticks(steps)
    ax2.set_ylim(5e-17, 1.0)
    ax2.set_xlabel(r"Iteration $n$")
    ax2.set_ylabel(r"Error $e_n = |f^{\circ n}(x_0) - 1|$")
    ax2.legend(loc="lower left", fontsize=8.2)
    ax2.text(0.03, 0.94, "(b)", transform=ax2.transAxes, fontweight="bold", va="top")

    fig.tight_layout(w_pad=2.0)
    save_figure(fig, out_dir, "fig3_stability_quadratic", write_pdf)


# ---------------------------------------------------------------------------
# 6. Figure 4: Symmetric BCH Non-Commutative Fourth-Order Scaling
# ---------------------------------------------------------------------------

def build_fig4(out_dir: Path, write_pdf: bool) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))

    # Non-commuting Hermitian base generators normalized so ||X0|| + ||Y0|| = 1
    X0 = np.array([[1.0, 0.3], [0.3, -1.0]], dtype=np.float64)
    Y0 = np.array([[0.2, 0.9], [0.9, -0.4]], dtype=np.float64)
    norm_sum = np.linalg.norm(X0, 2) + np.linalg.norm(Y0, 2)
    X0 /= norm_sum
    Y0 /= norm_sum

    epsilons = np.logspace(-2.5, -0.6, 28)
    comm_residuals = []
    fifth_order_residuals = []

    def comm(U: np.ndarray, V: np.ndarray) -> np.ndarray:
        return U @ V - V @ U

    for eps in epsilons:
        X = eps * X0
        Y = eps * Y0
        S = X + Y

        # Symmetric product A = exp(X/2) exp(Y) exp(X/2)
        eX2 = herm_expm(0.5 * X)
        A = eX2 @ herm_expm(Y) @ eX2
        A = 0.5 * (A + A.T)  # Enforce exact symmetry against float rounding

        # Abelian reference exp(X + Y)
        A_abel = herm_expm(S)

        omega_A = omega_g_hermitian(A)
        omega_abel = omega_g_hermitian(A_abel)

        # Third-order symmetric BCH nested commutator C_3
        C3 = -(1.0 / 24.0) * comm(X, comm(X, Y)) - (1.0 / 12.0) * comm(Y, comm(X, Y))
        fourth_order_term = -(S @ C3 + C3 @ S)

        diff = omega_A - omega_abel
        comm_residuals.append(np.linalg.norm(diff, 2))
        fifth_order_residuals.append(np.linalg.norm(diff - fourth_order_term, 2))

    comm_residuals = np.array(comm_residuals)
    fifth_order_residuals = np.array(fifth_order_residuals)

    # Reference slope-4 and slope-5 lines anchored at the midpoint
    mid = len(epsilons) // 2
    ref4 = comm_residuals[mid] * (epsilons / epsilons[mid]) ** 4
    ref5 = fifth_order_residuals[mid] * (epsilons / epsilons[mid]) ** 5

    ax.loglog(
        epsilons,
        comm_residuals,
        color=NAVY,
        marker="o",
        markersize=4.5,
        linewidth=1.8,
        label=r"$\|\hat{\Omega}_G(e^{\hat{X}/2}e^{\hat{Y}}e^{\hat{X}/2}) - \hat{\Omega}_G(e^{\hat{S}})\|$",
    )
    ax.loglog(
        epsilons,
        ref4,
        color=RUST,
        linestyle="--",
        linewidth=1.2,
        label=r"Slope $4$ ($\mathcal{O}(\varepsilon^4)$)",
    )
    ax.loglog(
        epsilons,
        fifth_order_residuals,
        color=TEAL,
        marker="s",
        markersize=4.0,
        linewidth=1.6,
        label=r"Remainder after $-(\hat{S}\hat{C}_3 + \hat{C}_3\hat{S})$",
    )
    ax.loglog(
        epsilons,
        ref5,
        color=AMBER,
        linestyle=":",
        linewidth=1.3,
        label=r"Slope $5$ ($\mathcal{O}(\varepsilon^5)$)",
    )

    ax.set_xlabel(r"$\varepsilon = \|\hat{X}\| + \|\hat{Y}\|$")
    ax.set_ylabel(r"Operator norm residual")
    ax.legend(loc="lower right", fontsize=8.3)

    save_figure(fig, out_dir, "fig4_bch_fourth_order", write_pdf)


# ---------------------------------------------------------------------------
# 7. Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Paper 1 figures for Omega_G.")
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Also export vector PDF versions alongside 300-DPI PNGs.",
    )
    args = parser.parse_args()

    out_dir = Path("figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    build_fig1(out_dir, args.pdf)
    build_fig2(out_dir, args.pdf)
    build_fig3(out_dir, args.pdf)
    build_fig4(out_dir, args.pdf)

    print(f"Generated 4 figures in {out_dir.resolve()}/")
    print(f"Verified constants: x_max={X_MAX:.8f}, x_crit={X_CRIT:.8f}, "
          f"delta={DELTA:.8f}, K_delta={K_DELTA:.6f}, C_delta={C_DELTA:.6f}")


if __name__ == "__main__":
    main()
