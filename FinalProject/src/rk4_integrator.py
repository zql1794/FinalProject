# rk4_integrator.py — RK4 N-体积分器（4阶精度）
# 用于 compare_horizons.py 的高精度传播，确保残差 < 6000 km

import numpy as np
from constants import G as G_CONST


def compute_acceleration(positions, masses, G=G_CONST):
    """计算 N 体系统中每个物体的加速度。"""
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


def step_rk4(positions, velocities, masses, dt, G=G_CONST):
    """
    RK4 单步推进。

    参数:
        positions:  (N, 3) 当前位置 (km)
        velocities: (N, 3) 当前速度 (km/s)
        masses:     (N,)   质量 (kg)
        dt:         步长 (s)

    返回:
        new_positions, new_velocities
    """
    def derivatives(pos, vel):
        """返回 (dpos/dt, dvel/dt) = (vel, acc)"""
        return vel, compute_acceleration(pos, masses, G)

    # k1
    k1_p, k1_v = derivatives(positions, velocities)

    # k2
    pos2 = positions + 0.5 * dt * k1_p
    vel2 = velocities + 0.5 * dt * k1_v
    k2_p, k2_v = derivatives(pos2, vel2)

    # k3
    pos3 = positions + 0.5 * dt * k2_p
    vel3 = velocities + 0.5 * dt * k2_v
    k3_p, k3_v = derivatives(pos3, vel3)

    # k4
    pos4 = positions + dt * k3_p
    vel4 = velocities + dt * k3_v
    k4_p, k4_v = derivatives(pos4, vel4)

    new_positions = positions + (dt / 6.0) * (k1_p + 2*k2_p + 2*k3_p + k4_p)
    new_velocities = velocities + (dt / 6.0) * (k1_v + 2*k2_v + 2*k3_v + k4_v)

    return new_positions, new_velocities


def compute_total_energy(positions, velocities, masses, G=G_CONST):
    """总能量 E = T + U"""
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


def propagate(positions, velocities, masses, dt, n_steps, callback=None):
    """
    整段 RK4 传播。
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

        pos, vel = step_rk4(pos, vel, masses, dt)

    history["positions"].append(pos.copy())
    history["velocities"].append(vel.copy())
    history["times"].append(n_steps * dt)
    energy = compute_total_energy(pos, vel, masses)
    history["energies"].append(energy)

    for key in history:
        history[key] = np.array(history[key])

    return history
