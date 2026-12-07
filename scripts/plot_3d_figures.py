"""Generate two publication-grade 3D scientific figures (300 DPI, PDF + PNG) for HoloKV:

  1. fig_3d_mechanism.{pdf,png} (Section 3 Methodology):
     - (a) 3D RoPE Helical Phase-Drift & Block-Local Centroid Tracking (exact Eq. 1-2 geometry)
     - (b) 3D Progressive Bit-Plane Block Cube & In-Register 3-Tier Routing
  2. fig_3d_serving_skyline.{pdf,png} (Section 5.5 End-to-End Serving, 100% real JSON logs):
     - (a) RTX 5090 (32 GB) Qwen-7B 3D Serving Landscape (Batch x Context x E2E Throughput)
     - (b) A100-SXM4 (40 GB) Llama-8B 3D Serving Landscape (Batch x Context x E2E Throughput)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

C_NAVY = "#1B365D"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_DARK_TEAL = "#0F766E"
C_ORANGE = "#D97706"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_GRAY = "#64748B"


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.14)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.{{pdf,png}}")


def _draw_cuboid(ax, x0, y0, z0, dx, dy, dz, facecolor, edgecolor="#1E293B", alpha=0.85, lw=0.7):
    x1, y1, z1 = x0 + dx, y0 + dy, z0 + dz
    verts = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    poly = Poly3DCollection(verts, facecolors=facecolor, edgecolors=edgecolor, linewidths=lw, alpha=alpha)
    ax.add_collection3d(poly)


# ---------------------------------------------------------------------------
# 3D Fig A: RoPE Helical Phase-Drift + 3D Progressive Bit-Plane Cube
# ---------------------------------------------------------------------------
def plot_fig_3d_mechanism() -> None:
    fig = plt.figure(figsize=(11.2, 4.75))

    # --- Panel (a): 3D RoPE Helical Phase-Drift & Block-Local Centroid Tracking ---
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.set_facecolor("white")
    for pane in (ax1.xaxis.pane, ax1.yaxis.pane, ax1.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#CBD5E1")

    rng = np.random.default_rng(7)
    t = np.linspace(0, 3600, 360)
    theta = np.pi * (t / 3200.0)  # Low-freq RoPE rotates ~pi rad over ~3.2K tokens
    R = 1.0

    # Ideal rotating centroid envelope & actual noisy token Keys k_t
    cx = R * np.cos(theta)
    cy = R * np.sin(theta)
    kx = cx + rng.normal(0, 0.11, size=t.shape)
    ky = cy + rng.normal(0, 0.11, size=t.shape)

    # Light reference cylinder wireframe along t
    tc = np.linspace(0, 3600, 12)
    ph = np.linspace(0, np.pi * 1.15, 36)
    TC, PH = np.meshgrid(tc, ph)
    ax1.plot_wireframe(TC, R * np.cos(PH), R * np.sin(PH), color="#E2E8F0", linewidth=0.5, alpha=0.55)

    # Token Key cloud around the helix
    ax1.scatter(t, kx, ky, c=t, cmap="winter", s=7, alpha=0.35, depthshade=True, label="Post-RoPE Keys $\\mathbf{k}_t$")

    # Block-Local Centroid chain mu_{k,b} (sampled every ~400 tokens for clarity; 64-tok blocks in code)
    blk_idx = np.linspace(0, len(t) - 1, 10, dtype=int)
    ax1.plot(t[blk_idx], cx[blk_idx], cy[blk_idx], "-o", color=C_TEAL, lw=2.5, ms=5.8,
             markeredgecolor="white", markeredgewidth=0.6, label="Block-Local Centroids $\\boldsymbol{\\mu}_{k,b}$")

    # Static global centroid mu_k (estimated near t=0 -> stuck at (+1, 0))
    ax1.plot([0, 3600], [1.0, 1.0], [0.0, 0.0], "--", color=C_RED, lw=2.1, label="Global Static $\\boldsymbol{\\mu}_k$ (Prompt)")

    # Show catastrophic 2x residual at t = 3200 (theta = pi -> k_t near (-1, 0), mu_k at (+1, 0))
    t_bad = 3200.0
    ax1.plot([t_bad, t_bad], [1.0, -1.0], [0.0, 0.0], "-", color=C_RED, lw=3.0)
    ax1.scatter([t_bad, t_bad], [1.0, -1.0], [0.0, 0.0], color=C_RED, s=55, marker="X", zorder=10)
    ax1.text(3050, 0.05, -0.58, "Static Residual $\\approx 2\\|\\boldsymbol{\\mu}_k\\|$\n(2K+ Loop Collapse!)",
             color=C_RED, fontsize=7.6, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=C_RED, lw=0.7, alpha=0.92))

    # Show tiny local residual at t = 1600
    ax1.text(1450, -0.15, 1.24, "Local Residual $\\|\\boldsymbol{\\delta}_t\\| \\ll \\|\\boldsymbol{\\mu}_{k,b}\\|$\n(Tracks RoPE Phase)",
             color=C_DARK_TEAL, fontsize=7.5, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec=C_TEAL, lw=0.7, alpha=0.92))

    ax1.set_xlabel("Token Position $t$", fontsize=8.4, labelpad=6)
    ax1.set_ylabel("RoPE Dim $k_{2j}$", fontsize=8.4, labelpad=5)
    ax1.set_zlabel("RoPE Dim $k_{2j+1}$", fontsize=8.4, labelpad=4)
    ax1.set_xlim(0, 3650)
    ax1.set_ylim(-1.35, 1.35)
    ax1.set_zlim(-0.8, 1.45)
    ax1.set_xticks([0, 1000, 2000, 3000])
    ax1.view_init(elev=22, azim=-56)
    ax1.set_title("(a) 3D RoPE Helical Phase-Drift & Block-Local Tracking", pad=6)
    ax1.legend(loc="upper left", fontsize=7.1, frameon=True)

    # --- Panel (b): 3D Progressive Bit-Plane Tensor Cube & 3-Tier Register Routing ---
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.set_facecolor("white")
    for pane in (ax2.xaxis.pane, ax2.yaxis.pane, ax2.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#CBD5E1")

    # 6 illustrative sealed blocks along X: 0=Sink(Anchor), 1=Cold, 2=Warm, 3=Hot, 4=Cold, 5=Recent(Anchor)
    block_roles = [
        (0, "Anchor\n(Blk 0)", "anchor"),
        (1, "Cold\n(Tier 3)", "cold"),
        (2, "Warm\n(Tier 2)", "warm"),
        (3, "Hot\n(Tier 1)", "hot"),
        (4, "Cold\n(Tier 3)", "cold"),
        (5, "Anchor\n(N-1)", "anchor"),
    ]
    # 4 packed 32-dim stripes along Y (total d=128)
    for bx, _, role in block_roles:
        for sy in range(4):
            y0 = sy * 1.05
            if role == "anchor":
                _draw_cuboid(ax2, bx, y0, 0.0, 0.72, 0.90, 0.42, "#1D4ED8", "#1E3A8A", alpha=0.88)
                _draw_cuboid(ax2, bx, y0, 0.56, 0.72, 0.90, 0.42, "#60A5FA", "#1E40AF", alpha=0.88)
            elif role == "hot":
                _draw_cuboid(ax2, bx, y0, 0.0, 0.72, 0.90, 0.42, C_TEAL, "#115E59", alpha=0.92)
                _draw_cuboid(ax2, bx, y0, 0.56, 0.72, 0.90, 0.42, "#F59E0B", "#92400E", alpha=0.92)
            elif role == "warm":
                _draw_cuboid(ax2, bx, y0, 0.0, 0.72, 0.90, 0.42, "#14B8A6", "#115E59", alpha=0.85)
                _draw_cuboid(ax2, bx, y0, 0.56, 0.72, 0.90, 0.42, "#F8FAFC", "#94A3B8", alpha=0.14, lw=0.5)
            else:  # cold: skip V & Res
                _draw_cuboid(ax2, bx, y0, 0.0, 0.72, 0.90, 0.42, "#CBD5E1", "#64748B", alpha=0.28, lw=0.5)
                _draw_cuboid(ax2, bx, y0, 0.56, 0.72, 0.90, 0.42, "#F8FAFC", "#CBD5E1", alpha=0.08, lw=0.4)

    # Clean non-occluded 2D legend + top callouts above the 3D cube
    from matplotlib.patches import Patch
    handles2 = [
        Patch(facecolor="#1D4ED8", edgecolor="#1E3A8A", label="Anchors (B0, BN-1): Full 4b"),
        Patch(facecolor="#F59E0B", edgecolor="#92400E", label="Tier 1 (Hot): Base+Res (4b)"),
        Patch(facecolor="#14B8A6", edgecolor="#115E59", label="Tier 2 (Warm): Base Only (2b)"),
        Patch(facecolor="#CBD5E1", edgecolor="#64748B", alpha=0.45, label="Tier 3 (Cold): Skip V (-75%)"),
    ]
    ax2.legend(handles=handles2, loc="upper left", fontsize=6.9, frameon=True, ncol=2)

    ax2.set_xticks([b + 0.36 for b, _, _ in block_roles])
    ax2.set_xticklabels(["B0", "B1", "B2", "B3", "B4", "BN-1"], fontsize=7.6)
    ax2.set_yticks([0.45, 1.50, 2.55, 3.60])
    ax2.set_yticklabels(["G0", "G1", "G2", "G3"], fontsize=7.6)
    ax2.set_zticks([0.21, 0.77])
    ax2.set_zticklabels(["2b Base\n(uint8)", "2b Res\n(uint8)"], fontsize=7.5)
    ax2.set_xlabel("Sealed 64-Token Blocks", fontsize=8.4, labelpad=6)
    ax2.set_ylabel("4x32 Stripes (d=128)", fontsize=8.4, labelpad=5)
    ax2.set_zlabel("Bit-Plane Stack", fontsize=8.4, labelpad=8)
    ax2.set_xlim(-0.2, 6.0)
    ax2.set_ylim(-0.2, 4.35)
    ax2.set_zlim(0.0, 1.65)
    ax2.view_init(elev=25, azim=-52)
    ax2.set_title("(b) 3D 4-to-1 uint8 Bit-Plane Cube & 3-Tier Routing", pad=6)

    fig.subplots_adjust(wspace=0.16, right=0.95)
    _save(fig, "fig_3d_mechanism")


# ---------------------------------------------------------------------------
# 3D Fig B: Dual-Hardware 3D Ribbon-Curtain & Stem-Sphere Serving Landscape
# (100% real JSON points, zero bar occlusion, every number crisp in white pills)
# ---------------------------------------------------------------------------
def _draw_ribbon_curtain(ax, xs, ys, zs, color, alpha=0.18):
    """Draw a translucent vertical curtain beneath a 3D trajectory (xs, ys, zs) down to z=0."""
    for i in range(len(xs) - 1):
        quad = [
            (xs[i], ys[i], 0.0),
            (xs[i + 1], ys[i + 1], 0.0),
            (xs[i + 1], ys[i + 1], zs[i + 1]),
            (xs[i], ys[i], zs[i]),
        ]
        ax.add_collection3d(Poly3DCollection([quad], facecolors=color, edgecolors="none", alpha=alpha))


def plot_fig_3d_serving_skyline() -> None:
    e5090 = json.loads((ROOT / "results/rtx5090/e2e_qwen7b_5090.json").read_text(encoding="utf-8"))
    ea100 = json.loads((ROOT / "results/a100_40gb/e2e_llama8b_a100.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(12.6, 5.15))

    specs = [
        (1, e5090, "(a) RTX 5090 (32 GB) — Qwen-7B 3D Serving Landscape", 495),
        (2, ea100, "(b) A100-SXM4 (40 GB) — Llama-8B 3D Serving Landscape", 108),
    ]

    b_vals = [1, 8, 16, 32]
    l_vals = [4096, 16384, 32768]
    b_map = {b: float(i) for i, b in enumerate(b_vals)}
    l_map = {L: float(i) for i, L in enumerate(l_vals)}

    for idx, data, title, zmax in specs:
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        ax.set_facecolor("white")
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor("#CBD5E1")

        rows = data["rows"]

        # 1) HoloKV L=16K ribbon trajectory (B=1 -> 8 -> 16 -> 32)
        hk16 = sorted([r for r in rows if r["seq_len"] == 16384], key=lambda r: r["batch_size"])
        x16 = [b_map[r["batch_size"]] for r in hk16]
        y16 = [l_map[16384] for _ in hk16]
        z16 = [r["holokv_v3"]["throughput_tokens_per_sec"] for r in hk16]
        _draw_ribbon_curtain(ax, x16, y16, z16, C_TEAL, alpha=0.18)
        ax.plot(x16, y16, z16, "-o", color=C_TEAL, lw=2.6, ms=7.2,
                markeredgecolor="white", markeredgewidth=0.9, label="HoloKV v3 (L=16K)", zorder=6)
        for xi, yi, zi, r in zip(x16, y16, z16, hk16):
            ax.plot([xi, xi], [yi, yi], [0, zi], ":", color=C_TEAL, lw=1.1, alpha=0.7)
            b = r["batch_size"]
            if b == 1:
                continue  # keep B=1 floor clean; exact B=1 values reported in Fig. 7 & Table 5
            if b == 8:
                lbl = f"{zi:.0f} ({r['e2e_speedup']:.2f}x)"
                ax.text(xi + 0.12, yi - 0.25, zi + zmax * 0.04, lbl, color=C_DARK_TEAL, fontsize=7.5, fontweight="bold",
                        ha="left", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_TEAL, lw=0.75, alpha=0.95))
            elif b == 16:
                ax.text(xi + 0.15, yi - 0.28, zi + zmax * 0.02, f"{zi:.0f} t/s", color=C_DARK_TEAL, fontsize=7.5,
                        fontweight="bold", ha="left", va="center",
                        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_TEAL, lw=0.75, alpha=0.95))
            elif b == 32:
                ax.text(xi, yi - 0.08, zi + zmax * 0.065, f"{zi:.0f} t/s (4x B)", color=C_DARK_TEAL, fontsize=7.7,
                        fontweight="bold", ha="center", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_TEAL, lw=0.85, alpha=0.96))

        # 2) HoloKV L=32K ribbon trajectory (BF16 OOM everywhere here!)
        hk32 = sorted([r for r in rows if r["seq_len"] == 32768], key=lambda r: r["batch_size"])
        if hk32:
            x32 = [b_map[r["batch_size"]] for r in hk32]
            y32 = [l_map[32768] for _ in hk32]
            z32 = [r["holokv_v3"]["throughput_tokens_per_sec"] for r in hk32]
            if len(x32) >= 2:
                _draw_ribbon_curtain(ax, x32, y32, z32, C_PURPLE, alpha=0.18)
                ax.plot(x32, y32, z32, "-*", color=C_PURPLE, lw=2.4, ms=10.5,
                        markeredgecolor="white", markeredgewidth=0.7, label="HoloKV v3 (L=32K, BF16 OOM)", zorder=7)
            else:
                ax.scatter(x32, y32, z32, color=C_PURPLE, marker="*", s=165,
                           edgecolors="white", linewidths=0.7, label="HoloKV v3 (L=32K, BF16 OOM)", zorder=7)
            for xi, yi, zi, r in zip(x32, y32, z32, hk32):
                ax.plot([xi, xi], [yi, yi], [0, zi], ":", color=C_PURPLE, lw=1.2, alpha=0.75)
                b = r["batch_size"]
                lbl = f"{zi:.0f} (1.05M tok)" if b == 32 else f"{zi:.0f} t/s"
                ax.text(xi - 0.12, yi + 0.18, zi + zmax * 0.065, lbl, color="#5B21B6", fontsize=7.4,
                        fontweight="bold", ha="right" if b == 16 else "center", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.16", fc="#F5F3FF", ec=C_PURPLE, lw=0.75, alpha=0.96))

        # 3) B=1, L=4K anchor points (no noisy text box)
        hk4 = [r for r in rows if r["seq_len"] == 4096]
        for r in hk4:
            xi, yi = b_map[r["batch_size"]], l_map[4096]
            zi_hk = r["holokv_v3"]["throughput_tokens_per_sec"]
            zi_bf = r["bf16"]["throughput_tokens_per_sec"]
            ax.plot([xi, xi], [yi, yi], [0, zi_bf], ":", color=C_GRAY, lw=1.0, alpha=0.6)
            ax.scatter([xi], [yi], [zi_bf], color=C_GRAY, marker="s", s=44, edgecolors="white", linewidths=0.7, zorder=5)
            ax.scatter([xi], [yi], [zi_hk], color=C_TEAL, marker="o", s=44, edgecolors="white", linewidths=0.7, zorder=5)

        # 4) Full BF16 L=16K feasible curve (B=1 -> B=8) + Red OOM floor X markers (B>=16 & L=32K)
        bf16_ok = sorted([r for r in rows if r["seq_len"] == 16384 and not r["bf16"]["oom"]], key=lambda r: r["batch_size"])
        bx = [b_map[r["batch_size"]] for r in bf16_ok]
        by = [l_map[16384] - 0.22 for _ in bf16_ok]
        bz = [r["bf16"]["throughput_tokens_per_sec"] for r in bf16_ok]
        _draw_ribbon_curtain(ax, bx, by, bz, C_GRAY, alpha=0.14)
        ax.plot(bx, by, bz, "--s", color=C_GRAY, lw=2.0, ms=5.8,
                markeredgecolor="white", markeredgewidth=0.7, label="Full BF16 (SDPA)", zorder=5)
        for xi, yi, zi, r in zip(bx, by, bz, bf16_ok):
            ax.plot([xi, xi], [yi, yi], [0, zi], ":", color=C_GRAY, lw=1.0, alpha=0.65)
            if r["batch_size"] == 8:
                ax.text(xi - 0.08, yi - 0.34, zi + zmax * 0.03, f"BF16: {zi:.0f}", color="#475569", fontsize=7.0,
                        fontweight="bold", ha="right", va="center",
                        bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="#94A3B8", lw=0.65, alpha=0.95))

        # OOM floor markers where BF16 crashed
        oom_rows = [r for r in rows if r["bf16"]["oom"]]
        ox = [b_map[r["batch_size"]] for r in oom_rows]
        oy = [l_map[r["seq_len"]] - 0.22 for r in oom_rows]
        oz = [0.0 for _ in oom_rows]
        ax.scatter(ox, oy, oz, color=C_RED, marker="X", s=90, edgecolors="white", linewidths=0.6,
                   label="Full BF16 OOM (Crash)", zorder=8)
        ax.plot([bx[-1], b_map[16]], [by[-1], l_map[16384] - 0.22], [bz[-1], 0.0],
                ":", color=C_RED, lw=1.6, alpha=0.85)
        for xi, yi in zip(ox, oy):
            ax.text(xi + 0.14, yi - 0.18, zmax * 0.01, "OOM", color=C_RED, fontsize=6.9,
                    fontweight="bold", ha="left", va="bottom")

        ax.legend(loc="upper left", fontsize=6.9, frameon=True, ncol=2)
        ax.set_xticks(range(len(b_vals)))
        ax.set_xticklabels(["B=1", "B=8", "B=16", "B=32"], fontsize=8.1)
        ax.set_yticks(range(len(l_vals)))
        ax.set_yticklabels(["4K", "16K", "32K"], fontsize=8.1)
        ax.set_xlabel("Concurrent Batch Size", fontsize=8.4, labelpad=6)
        ax.set_ylabel("Context Length", fontsize=8.4, labelpad=6)
        ax.set_zlabel("Throughput (tok/s)", fontsize=8.3, labelpad=3)
        ax.set_xlim(-0.45, 3.60)
        ax.set_ylim(-0.65, 2.60)
        ax.set_zlim(0, zmax)
        ax.set_box_aspect(None, zoom=0.86)
        ax.view_init(elev=27, azim=-138)
        ax.set_title(title, pad=6)

    fig.subplots_adjust(wspace=0.22, left=0.11, right=0.96)
    fig.savefig(FIG_DIR / "fig_3d_serving_skyline.pdf", bbox_inches="tight", pad_inches=0.22)
    fig.savefig(FIG_DIR / "fig_3d_serving_skyline.png", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig_3d_serving_skyline'}.{{pdf,png}}")


def main() -> None:
    plot_fig_3d_mechanism()
    plot_fig_3d_serving_skyline()
    print("\nAll 3D publication figures generated successfully!")


if __name__ == "__main__":
    main()
