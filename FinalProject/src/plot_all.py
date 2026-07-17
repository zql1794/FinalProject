# plot_all.py — M8: 完整可视化与展示
# 生成所有静态图：轨道、能量守恒、扫描曲线、残差、灵敏度

import os
import numpy as np

# 使用非交互后端
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from constants import AU, R1, KS, VE, V2, M_SUN, M_EARTH, M_MOON, G
from patched_conic import solve as conic_solve


OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")


def fig_transfer_orbit(rp_au=0.2, filename="transfer_orbit.png"):
    """图 1: 日心转移轨道"""
    rp = rp_au * AU
    result = conic_solve(rp)
    a = result["a"]
    e = result["e"]

    theta = np.linspace(0, 2*np.pi, 1000)
    r = a * (1 - e**2) / (1 + e * np.cos(theta))
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    t = np.linspace(0, 2*np.pi, 500)
    xe = R1 * np.cos(t)
    ye = R1 * np.sin(t)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(xe, ye, "--", color="gray", linewidth=1, label="Earth Orbit ($r_1$)")
    ax.plot(x, y, linewidth=2, color="blue", label=f"Transfer Orbit ($r_p$ = {rp_au} AU)")
    ax.scatter([0], [0], s=300, c="orange", zorder=5, label="Sun")
    ax.scatter([-R1], [0], s=80, c="green", zorder=5, label="Departure/Return")
    ax.scatter([rp], [0], s=60, c="red", zorder=5, label="Perihelion")

    ax.axis("equal")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title(f"Heliocentric Transfer Orbit ($r_p$ = {rp_au} AU, e = {e:.4f})")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


def fig_energy_conservation(filename="energy_conservation.png"):
    """图 2: N-体能量守恒"""
    from nbody_integrator import propagate

    r = R1
    v = np.sqrt(KS / r)
    positions = np.array([[0, 0, 0], [r, 0, 0]])
    velocities = np.array([[0, 0, 0], [0, v, 0]])
    masses = np.array([M_SUN, M_EARTH])

    dt = 3600
    n_steps = 365 * 24

    history = propagate(positions, velocities, masses, dt, n_steps)
    energies = history["energies"]
    E0 = energies[0]
    drifts = np.abs(energies - E0) / np.abs(E0)
    times = history["times"] / 86400

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(times, drifts, linewidth=1.5, color="blue")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Relative Energy Drift")
    ax.set_title(f"Energy Conservation (Velocity-Verlet, dt = {dt}s)")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


def fig_horizons_residuals(filename="horizons_residuals.png"):
    """图 3: Horizons 对比残差（简化版，仅 10 天）"""
    from compare_horizons import compare_with_horizons

    # 使用 10 天快速版本，dt=3600s with Velocity-Verlet for speed
    results = compare_with_horizons(n_days=10, dt=3600.0, verbose=False)
    days = results["days"]
    earth_res = results["Earth-Sun_residuals"]
    moon_res = results["Moon-Sun_residuals"]
    me_res = results["Moon-Earth_residuals"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    ax1.plot(days, earth_res, "b-", linewidth=1.5, label="Earth-Sun")
    ax1.plot(days, moon_res, "r-", linewidth=1.5, label="Moon-Sun")
    ax1.axhline(y=6000, color="gray", linestyle="--", label="6000 km threshold")
    ax1.set_ylabel("Absolute Residual (km)")
    ax1.set_title("N-body vs JPL Horizons Residual (first 10 days)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(days, me_res, "g-", linewidth=1.5, label="Moon-Earth (relative)")
    ax2.set_xlabel("Day")
    ax2.set_ylabel("Relative Residual (km)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


def fig_sensitivity_rm(filename="sensitivity_rm.png"):
    """图 4: 近月距灵敏度"""
    from sensitivity import sensitivity_rm

    rm_vals, dv_rm = sensitivity_rm(verbose=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rm_vals, dv_rm, "b-", linewidth=1.5)
    ax.set_xlabel("Perilune Distance rm (km)")
    ax.set_ylabel("Total Δv (km/s)")
    ax.set_title("Sensitivity: Perilune Distance vs Total Δv")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


def fig_sensitivity_t0(filename="sensitivity_t0.png"):
    """图 5: 发射日期灵敏度"""
    from sensitivity import sensitivity_t0

    t0_vals, dv_t0 = sensitivity_t0(verbose=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t0_vals, dv_t0, "g-", linewidth=1.5)
    ax.set_xlabel("Launch Date t0 (days from 2026-01-01)")
    ax.set_ylabel("Total Δv (km/s)")
    ax.set_title("Sensitivity: Launch Date vs Total Δv")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


def fig_dt_convergence(filename="dt_convergence.png"):
    """图 6: 积分步长收敛性"""
    from sensitivity import sensitivity_dt

    dt_vals, errors = sensitivity_dt(verbose=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    dt_valid = [d for d, e in zip(dt_vals, errors) if np.isfinite(e)]
    err_valid = [e for e in errors if np.isfinite(e)]

    ax.loglog(dt_valid, err_valid, "ro-", linewidth=1.5, markersize=6)

    # 参考线: dt^2 (2nd order)
    dt_ref = np.array(dt_valid)
    err_ref = err_valid[0] * (dt_ref / dt_valid[0])**2
    ax.loglog(dt_ref, err_ref, "k--", linewidth=1, alpha=0.5, label=r"$O(dt^2)$")

    ax.set_xlabel("Time Step dt (s)")
    ax.set_ylabel("Relative Position Error")
    ax.set_title("Velocity-Verlet Convergence (1 year, 2-body circular orbit)")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


def fig_scan_curve(filename="scan_curve.png"):
    """图 7: 全年扫描 Δv 曲线"""
    from annual_scan import annual_scan

    # 快速扫描
    rm_values = np.array([2000, 5000, 10000, 20000, 50000])
    rp_au_values = np.array([0.1, 0.2, 0.3, 0.4])

    results, _, _ = annual_scan(day_step=10, rm_values=rm_values,
                                 rp_au_values=rp_au_values, save_results=False)

    days = [r.get("_day", i*10) for i, r in enumerate(results) if r]
    dv_totals = [r["dv_total"] for r in results if r and np.isfinite(r["dv_total"])]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(days, dv_totals, "b-", linewidth=1.5)
    ax.set_xlabel("Launch Date t0 (days from 2026-01-01)")
    ax.set_ylabel("Total Δv (km/s)")
    ax.set_title("Annual Launch Window Scan: Δv_total vs Launch Date")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


def plot_all():
    """生成所有图"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("\n=== M8: 生成全部可视化图 ===\n")

    fig_transfer_orbit()
    fig_energy_conservation()
    fig_horizons_residuals()
    fig_sensitivity_rm()
    fig_sensitivity_t0()
    fig_dt_convergence()
    fig_scan_curve()

    print(f"\n  共 7 张图已保存到 {OUTPUT_DIR}")


if __name__ == "__main__":
    plot_all()
