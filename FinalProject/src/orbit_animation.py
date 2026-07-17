#!/usr/bin/env python3
"""
orbit_animation.py — O5: 生成 30-60 秒轨道动画 MP4
包含关键事件 zoom-in（发射、月球借力、近日点、返回）
"""

import os
import sys
import numpy as np

# 确保在非交互环境下使用 Agg 后端
if not os.environ.get("DISPLAY"):
    import matplotlib
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from constants import AU, R1, KS, VE, V2
from patched_conic import solve


def generate_animation(filename=None, duration=45, fps=30):
    """
    生成轨道动画。

    参数:
        filename: 输出 MP4 文件路径（默认 figures/orbit_animation.mp4）
        duration: 动画时长（秒）
        fps: 帧率
    """
    if filename is None:
        filename = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "figures", "orbit_animation.mp4"
        )

    rp_au = 0.2
    rp = rp_au * AU
    result = solve(rp)
    a = result["a"]
    e = result["e"]

    # 椭圆轨道参数
    theta = np.linspace(0, 2 * np.pi, 1000)
    r = a * (1 - e**2) / (1 + e * np.cos(theta))
    x_orbit = r * np.cos(theta)
    y_orbit = r * np.sin(theta)

    # 地球轨道
    t_earth = np.linspace(0, 2 * np.pi, 500)
    x_earth = R1 * np.cos(t_earth)
    y_earth = R1 * np.sin(t_earth)

    # 关键事件点
    x_depart = -R1  # 远日点（出发/返回）
    x_peri = rp     # 近日点

    # 月球借力点（近似，在地球轨道附近）
    x_moon = -R1 * 0.95
    y_moon = R1 * 0.31

    # 设置画布
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(-1.3 * R1, 1.3 * R1)
    ax.set_ylim(-1.3 * R1, 1.3 * R1)
    ax.set_aspect("equal")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title("Rocket Orbit: Earth → Moon Flyby → Sun → Earth")

    # 静态元素
    ax.plot([0], [0], "o", color="orange", markersize=20, label="Sun")
    ax.plot(x_earth, y_earth, "--", color="gray", linewidth=0.8, alpha=0.5, label="Earth Orbit")
    orbit_line, = ax.plot([], [], "b-", linewidth=2, label="Transfer Orbit")

    # 动态元素
    rocket_dot, = ax.plot([], [], "ro", markersize=8, label="Rocket")
    trail_line, = ax.plot([], [], "r-", linewidth=1, alpha=0.5)

    # 事件标记（初始隐藏）
    moon_marker, = ax.plot([], [], "g^", markersize=12, label="Moon Flyby")
    peri_marker, = ax.plot([], [], "m*", markersize=15, label="Perihelion")

    # 标注
    ax.text(0.05 * R1, -0.15 * R1, "Sun", fontsize=10, color="orange")
    ax.text(-R1, 0.1 * R1, "Departure", fontsize=9, color="green")
    ax.text(rp, -0.15 * R1, "Perihelion", fontsize=9, color="purple")

    ax.legend(loc="upper right", fontsize=8)

    # 动画数据
    n_frames = duration * fps
    trail_len = 50  # 尾迹长度

    # 火箭在轨道上的位置序列
    # 从远日点出发，经过近日点，回到远日点
    theta_rocket = np.linspace(np.pi, -np.pi, n_frames)
    r_rocket = a * (1 - e**2) / (1 + e * np.cos(theta_rocket))
    x_rocket = r_rocket * np.cos(theta_rocket)
    y_rocket = r_rocket * np.sin(theta_rocket)

    def update(frame):
        # 更新轨道（逐渐显示）
        idx = min(frame + 1, len(x_orbit))
        orbit_line.set_data(x_orbit[:idx], y_orbit[:idx])

        # 更新火箭位置
        if frame < len(x_rocket):
            rocket_dot.set_data([x_rocket[frame]], [y_rocket[frame]])

            # 尾迹
            start = max(0, frame - trail_len)
            trail_line.set_data(x_rocket[start:frame + 1], y_rocket[start:frame + 1])

        # 关键事件标记
        # 月球借力（约 1/8 处）
        moon_frame = int(n_frames * 0.12)
        if frame > moon_frame:
            moon_marker.set_data([x_moon], [y_moon])

        # 近日点（约 1/2 处）
        peri_frame = int(n_frames * 0.5)
        if frame > peri_frame:
            peri_marker.set_data([x_peri], [y_peri])

        return orbit_line, rocket_dot, trail_line, moon_marker, peri_marker

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=True, repeat=False)

    # 保存动画
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    # 先尝试 ffmpeg
    try:
        anim.save(filename, writer="ffmpeg", fps=fps, dpi=100)
        print(f"  Saved: {filename}")
    except (RuntimeError, ImportError):
        # ffmpeg 不可用时用 Pillow 生成 GIF
        try:
            gif_path = filename.replace(".mp4", ".gif")
            anim.save(gif_path, writer="pillow", fps=15)
            print(f"  Saved: {gif_path}")
        except (RuntimeError, ImportError):
            print("  Warning: Cannot generate animation (no ffmpeg or pillow)")


if __name__ == "__main__":
    generate_animation()
