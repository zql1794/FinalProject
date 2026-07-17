# nbody_integrator.py — M2: Sun-Earth-Moon-Rocket 四体 N-体数值积分器
# Velocity-Verlet (2 阶辛积分器)

import numpy as np

from constants import G as G_REAL, M_SUN, M_EARTH, M_MOON, KS, VE, R1, R_EARTH_MOON, G


# ====== 加速度计算 ======

def compute_acceleration(positions, masses, G=G_REAL):
    """
    计算 N 体系统中每个物体的加速度。

    参数:
        positions: (N, 3) array, 每个物体的位置向量
        masses:    (N,)   array, 每个物体的质量
        G:         引力常数 (默认真实值, 无量纲时传 4*pi^2 等)

    返回:
        accelerations: (N, 3) array, 每个物体的加速度
    """
    N = len(masses)
    acc = np.zeros((N, 3), dtype=np.float64)

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            diff = positions[j] - positions[i]
            dist = np.sqrt(np.dot(diff, diff))
            if dist < 1e-10:
                continue
            acc[i] += G * masses[j] * diff / dist**3

    return acc


# ====== 单步推进 (Velocity-Verlet) ======

def step_verlet(positions, velocities, masses, dt, G=G_REAL):
    """
    Velocity-Verlet 单步推进。

    参数:
        positions:  (N, 3) 当前位置 (km)
        velocities: (N, 3) 当前速度 (km/s)
        masses:     (N,)   质量 (kg)
        dt:         步长 (s)

    返回:
        new_positions, new_velocities
    """
    acc_old = compute_acceleration(positions, masses, G)

    # x(t+dt) = x(t) + v(t)*dt + 0.5*a(t)*dt^2
    new_positions = positions + velocities * dt + 0.5 * acc_old * dt**2

    # a(t+dt)
    acc_new = compute_acceleration(new_positions, masses, G)

    # v(t+dt) = v(t) + 0.5*(a(t) + a(t+dt))*dt
    new_velocities = velocities + 0.5 * (acc_old + acc_new) * dt

    return new_positions, new_velocities


# ====== 整段传播 ======

def propagate(positions, velocities, masses, dt, n_steps, callback=None):
    """
    整段 N-体传播。

    参数:
        positions:  (N, 3) 初始位置 (km)
        velocities: (N, 3) 初始速度 (km/s)
        masses:     (N,)   质量 (kg)
        dt:         步长 (s)
        n_steps:    总步数
        callback:   可选回调函数 callback(step, positions, velocities, energy)

    返回:
        history: 记录每步的位置、速度、能量
    """
    history = {
        "positions": [],
        "velocities": [],
        "energies": [],
        "times": [],
    }

    pos = np.array(positions, dtype=np.float64)
    vel = np.array(velocities, dtype=np.float64)

    for step in range(n_steps):
        t = step * dt
        history["positions"].append(pos.copy())
        history["velocities"].append(vel.copy())
        history["times"].append(t)

        energy = compute_total_energy(pos, vel, masses)
        history["energies"].append(energy)

        if callback:
            callback(step, pos, vel, energy)

        pos, vel = step_verlet(pos, vel, masses, dt)

    # 记录最后一步
    history["positions"].append(pos.copy())
    history["velocities"].append(vel.copy())
    history["times"].append(n_steps * dt)
    energy = compute_total_energy(pos, vel, masses)
    history["energies"].append(energy)

    # 转为 numpy 数组
    for key in history:
        history[key] = np.array(history[key])

    return history


# ====== 能量计算 ======

def compute_kinetic_energy(velocities, masses):
    """动能 T = 0.5 * sum(m_i * v_i^2)"""
    return 0.5 * np.sum(masses[:, None] * velocities**2)


def compute_potential_energy(positions, masses, G=G_REAL):
    """引力势能 U = -G * sum_{i<j} m_i * m_j / |r_i - r_j|"""
    N = len(masses)
    U = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            diff = positions[j] - positions[i]
            dist = np.sqrt(np.dot(diff, diff))
            if dist < 1e-10:
                continue
            U -= G * masses[i] * masses[j] / dist
    return U


def compute_total_energy(positions, velocities, masses, G=G_REAL):
    """总能量 E = T + U"""
    return compute_kinetic_energy(velocities, masses) + compute_potential_energy(positions, masses, G)


# ====== 基准初始化 ======

def init_two_body_circular(mu_km3s2=4.0 * np.pi**2, r0=1.0):
    """
    初始化二体圆轨道基准（无量纲单位）。

    参数:
        mu_km3s2: 引力常数 (无量纲, 默认 4*pi^2)
        r0:       轨道半径 (无量纲, 默认 1.0)

    返回:
        positions: (1, 3) 粒子位置
        velocities: (1, 3) 粒子速度
        masses: (1,) 中心质量 (1) + 粒子质量 (0, 试探粒子)
    """
    # 试探粒子位于 (r0, 0, 0), 速度 (0, v_c, 0)
    # v_c = sqrt(mu / r0)
    v_c = np.sqrt(mu_km3s2 / r0)

    positions = np.array([[r0, 0.0, 0.0]])
    velocities = np.array([[0.0, v_c, 0.0]])
    masses = np.array([1.0, 0.0])  # 中心 + 试探粒子

    # 实际上传入 nbody 时需把中心体也算进去
    pos_full = np.array([[0.0, 0.0, 0.0], [r0, 0.0, 0.0]])
    vel_full = np.array([[0.0, 0.0, 0.0], [0.0, v_c, 0.0]])
    masses_full = np.array([1.0, 0.0])

    return pos_full, vel_full, masses_full


def init_sem_rocket_2026(t0_days=0, dt=3600.0, use_cache=True):
    """
    初始化 Sun-Earth-Moon-Rocket 四体系统（2026 年）。

    参数:
        t0_days:  发射日期（距 2026-01-01 的天数）
        dt:       积分步长 (s)
        use_cache: 是否使用 Horizons 缓存

    返回:
        positions:  (4, 3) Sun, Earth, Moon, Rocket 初始位置 (km)
        velocities: (4, 3) 初始速度 (km/s)
        masses:     (4,)   质量 (kg)
    """
    import json
    import os

    masses = np.array([M_SUN, M_EARTH, M_MOON, 0.0])  # 火箭为试探粒子

    # 从 Horizons 缓存读取 Earth/Moon 初始状态
    cache_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "data", "horizons_cache_2026.json"
    )

    if use_cache and os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)

        earth_data = cache["bodies"]["Earth"]["epochs"][t0_days]
        moon_data = cache["bodies"]["Moon"]["epochs"][t0_days]

        earth_pos = np.array([earth_data["x_km"], earth_data["y_km"], earth_data["z_km"]])
        earth_vel = np.array([earth_data["vx_km_s"], earth_data["vy_km_s"], earth_data["vz_km_s"]])

        moon_pos = np.array([moon_data["x_km"], moon_data["y_km"], moon_data["z_km"]])
        moon_vel = np.array([moon_data["vx_km_s"], moon_data["vy_km_s"], moon_data["vz_km_s"]])
    else:
        # 简化：假设地球在圆轨道上
        theta = 2.0 * np.pi * t0_days / 365.25
        earth_pos = np.array([R1 * np.cos(theta), R1 * np.sin(theta), 0.0])
        earth_vel = np.array([-VE * np.sin(theta), VE * np.cos(theta), 0.0])

        # 月球近似（圆轨道, 27.3 天周期）
        T_moon = 27.322 * 86400.0
        omega_moon = 2.0 * np.pi / T_moon
        moon_pos = earth_pos + np.array([R_EARTH_MOON * np.cos(omega_moon * t0_days * 86400),
                                          R_EARTH_MOON * np.sin(omega_moon * t0_days * 86400), 0.0])
        moon_vel = earth_vel + np.array([-R_EARTH_MOON * omega_moon * np.sin(omega_moon * t0_days * 86400),
                                          R_EARTH_MOON * omega_moon * np.cos(omega_moon * t0_days * 86400), 0.0])

    # 火箭初始位置：在地球表面（简化：从地球出发，暂放在地球位置）
    rocket_pos = earth_pos.copy()
    rocket_vel = earth_vel.copy()  # 初始与地球同速

    positions = np.array([
        [0.0, 0.0, 0.0],          # Sun
        earth_pos,                 # Earth
        moon_pos,                  # Moon
        rocket_pos,                # Rocket
    ])
    velocities = np.array([
        [0.0, 0.0, 0.0],          # Sun
        earth_vel,                 # Earth
        moon_vel,                  # Moon
        rocket_vel,                # Rocket
    ])

    return positions, velocities, masses


# ====== 2D 简化版 (黄道面投影) ======

def compute_acceleration_2d(positions, masses, G=G_REAL):
    """2D 版本：positions (N, 2), 加速度 (N, 2)"""
    N = len(masses)
    acc = np.zeros((N, 2), dtype=np.float64)

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            diff = positions[j] - positions[i]
            dist = np.sqrt(np.dot(diff, diff))
            if dist < 1e-10:
                continue
            acc[i] += G * masses[j] * diff / dist**3

    return acc


def step_verlet_2d(positions, velocities, masses, dt, G=G_REAL):
    """2D Velocity-Verlet 单步"""
    acc_old = compute_acceleration_2d(positions, masses, G)
    new_positions = positions + velocities * dt + 0.5 * acc_old * dt**2
    acc_new = compute_acceleration_2d(new_positions, masses, G)
    new_velocities = velocities + 0.5 * (acc_old + acc_new) * dt
    return new_positions, new_velocities


def propagate_2d(positions, velocities, masses, dt, n_steps, callback=None, G=G_REAL):
    """2D 整段传播"""
    history = {
        "positions": [],
        "velocities": [],
        "energies": [],
        "times": [],
    }

    pos = np.array(positions, dtype=np.float64)
    vel = np.array(velocities, dtype=np.float64)

    for step in range(n_steps):
        t = step * dt
        history["positions"].append(pos.copy())
        history["velocities"].append(vel.copy())
        history["times"].append(t)

        energy = compute_total_energy_2d(pos, vel, masses, G)
        history["energies"].append(energy)

        if callback:
            callback(step, pos, vel, energy)

        pos, vel = step_verlet_2d(pos, vel, masses, dt, G)

    history["positions"].append(pos.copy())
    history["velocities"].append(vel.copy())
    history["times"].append(n_steps * dt)
    energy = compute_total_energy_2d(pos, vel, masses, G)
    history["energies"].append(energy)

    for key in history:
        history[key] = np.array(history[key])

    return history


def compute_total_energy_2d(positions, velocities, masses, G=G_REAL):
    """2D 总能量"""
    T = 0.5 * np.sum(masses[:, None] * velocities**2)
    N = len(masses)
    U = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            diff = positions[j] - positions[i]
            dist = np.sqrt(np.dot(diff, diff))
            if dist < 1e-10:
                continue
            U -= G * masses[i] * masses[j] / dist
    return T + U
