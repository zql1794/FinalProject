# plot_orbit.py — 轨道可视化
# 绘制日心过渡椭圆轨道、地球轨道、太阳

import os
import numpy as np

# 使用非交互后端
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from constants import AU, R1, KS
from patched_conic import solve


def plot_transfer_orbit(rp_au=0.2, save_path="transfer_orbit.png"):
    """绘制日心转移轨道"""
    rp = rp_au * AU
    result = solve(rp)
    a = result["a"]
    e = result["e"]

    # 椭圆轨道（极坐标）
    theta = np.linspace(0, 2 * np.pi, 1000)
    r = a * (1 - e**2) / (1 + e * np.cos(theta))

    # 转直角坐标（近日点在 θ=0）
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    # 地球圆轨道
    t = np.linspace(0, 2 * np.pi, 500)
    xe = R1 * np.cos(t)
    ye = R1 * np.sin(t)

    plt.figure(figsize=(8, 8))
    plt.plot(xe, ye, "--", color="gray", label="Earth Orbit (r₁)")
    plt.plot(x, y, linewidth=2, color="blue", label=f"Transfer Orbit (rₚ={rp_au} AU)")

    # 太阳
    plt.scatter([0], [0], s=300, c="orange", zorder=5, label="Sun")

    # 标记关键点
    # 远日点（出发/返回点）
    x_apo = -R1
    y_apo = 0
    plt.scatter([x_apo], [y_apo], s=100, c="green", zorder=5, label="Departure/Return")

    # 近日点
    x_peri = rp
    y_peri = 0
    plt.scatter([x_peri], [y_peri], s=80, c="red", zorder=5, label=f"Perihelion (rₚ)")

    plt.axis("equal")
    plt.legend(loc="upper right")
    plt.xlabel("x (km)")
    plt.ylabel("y (km)")
    plt.title(f"Heliocentric Transfer Orbit (rₚ = {rp_au} AU, e = {e:.4f})")
    plt.grid(True, alpha=0.3)

    # 标注
    plt.annotate(f"r₁ = {R1/AU:.2f} AU", xy=(-R1, R1*0.15), color="gray", fontsize=9)
    plt.annotate(f"rₚ = {rp/AU:.2f} AU", xy=(rp*0.5, -5e6), color="red", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {save_path}")


def plot_energy_conservation(save_path="energy_conservation.png"):
    """绘制 N-体能量守恒图"""
    from nbody_integrator import propagate
    from constants import M_SUN, M_EARTH

    # 简单 Sun-Earth 二体
    r = R1
    v = np.sqrt(KS / r)

    positions = np.array([[0, 0, 0], [r, 0, 0]])
    velocities = np.array([[0, 0, 0], [0, v, 0]])
    masses = np.array([M_SUN, M_EARTH])

    dt = 3600
    n_steps = 365 * 24  # 1 年

    history = propagate(positions, velocities, masses, dt, n_steps)

    energies = history["energies"]
    E0 = energies[0]
    drifts = np.abs(energies - E0) / np.abs(E0)
    times = history["times"] / 86400  # 转天

    plt.figure(figsize=(10, 5))
    plt.plot(times, drifts, linewidth=1.5, color="blue")
    plt.xlabel("Time (days)")
    plt.ylabel("Relative Energy Drift")
    plt.title("Energy Conservation (Velocity-Verlet, dt=3600s)")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {save_path}")


def plot_horizons_residuals(save_path="horizons_residuals.png"):
    """绘制 Horizons 对比残差"""
    from compare_horizons import compare_with_horizons

    results = compare_with_horizons(n_days=90, verbose=False)

    days = results["days"]
    earth_res = results["earth_residuals"]
    moon_res = results["moon_residuals"]

    plt.figure(figsize=(10, 5))
    plt.plot(days, earth_res, "b-", linewidth=1.5, label="Earth")
    plt.plot(days, moon_res, "r-", linewidth=1.5, label="Moon")
    plt.axhline(y=6000, color="gray", linestyle="--", label="6000 km threshold")
    plt.xlabel("Day")
    plt.ylabel("Position Residual (km)")
    plt.title("N-body vs JPL Horizons Residual (first 90 days)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {save_path}")


def plot_all():
    """生成所有图"""
    output_dir = os.path.dirname(os.path.abspath(__file__))

    plot_transfer_orbit(rp_au=0.2, save_path=os.path.join(output_dir, "transfer_orbit.png"))
    plot_energy_conservation(save_path=os.path.join(output_dir, "energy_conservation.png"))
    plot_horizons_residuals(save_path=os.path.join(output_dir, "horizons_residuals.png"))


if __name__ == "__main__":
    plot_all()
