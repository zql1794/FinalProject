# verify_integrator.py — M2 验证: 二体圆轨道基准测试
# 在无量纲模型 (mu = 4*pi^2) 上验证 1 年内位置相对误差 ≤ 1e-4

import numpy as np
from nbody_integrator import step_verlet, compute_acceleration, G_REAL

MU = 4.0 * np.pi**2        # 无量纲引力常数
R0 = 1.0                    # 圆轨道半径
V_C = np.sqrt(MU / R0)      # 圆轨道速度
T_ORBIT = 2.0 * np.pi / V_C  # 轨道周期 (无量纲, = 1)
G_DIM = MU                  # 无量纲 G (中心体质量 = 1)

# 一年 = 365.25 天 → 无量纲单位下 1 年 = 365.25 个轨道周期
# 但我们用无量纲验证：运行 1 个轨道周期即可验证守恒性
# 这里运行 N 步 = 1 个轨道周期


def verify_two_body_circular(n_steps=365, dt=T_ORBIT/365, verbose=True):
    """
    在无量纲二体圆轨道上验证 Velocity-Verlet 积分器。

    初始条件: r = (1, 0, 0), v = (0, 2*pi, 0)
    精确解: 圆轨道, 周期 T = 1, 1 个周期后回到原点
    """
    # 中心体 + 试探粒子 (2 体) — 用 3D
    pos = np.array([[0.0, 0.0, 0.0], [R0, 0.0, 0.0]])
    vel = np.array([[0.0, 0.0, 0.0], [0.0, V_C, 0.0]])
    masses = np.array([1.0, 0.0])  # 中心体质量 = 1, 试探粒子 = 0

    # 精确位置 (圆轨道)
    exact_positions = []

    for step in range(n_steps + 1):
        t = step * dt
        exact_r = np.array([R0 * np.cos(V_C * t), R0 * np.sin(V_C * t), 0.0])
        exact_positions.append(exact_r)

    exact_positions = np.array(exact_positions)

    # 重新跑一遍记录历史
    pos2 = np.array([[0.0, 0.0, 0.0], [R0, 0.0, 0.0]])
    vel2 = np.array([[0.0, 0.0, 0.0], [0.0, V_C, 0.0]])

    pos_history = []
    for step in range(n_steps + 1):
        pos_history.append(pos2[1].copy())
        if step < n_steps:
            pos2, vel2 = step_verlet(pos2, vel2, masses, dt, G=G_DIM)

    pos_history = np.array(pos_history)

    # 计算位置相对误差
    errors = np.abs(pos_history - exact_positions)
    rel_errors = errors / R0

    max_rel_error = np.max(rel_errors)
    final_rel_error = np.linalg.norm(pos_history[-1] - exact_positions[-1]) / R0

    if verbose:
        print(f"=== M2 验证: 二体圆轨道基准 ===")
        print(f"  步数: {n_steps}, 步长 dt = {dt:.6f}")
        print(f"  最大相对误差: {max_rel_error:.6e}")
        print(f"  终点相对误差: {final_rel_error:.6e}")
        status = "PASS" if max_rel_error < 1e-4 else "FAIL"
        print(f"  [{status}] (要求 ≤ 1e-4)")

    return max_rel_error < 1e-4


if __name__ == "__main__":
    # 规则 7 验证: 二体圆轨道传播一个完整周期
    # 10000步: 位置相对误差必须 ≤ 1e-4
    ok1 = verify_two_body_circular(n_steps=10000, dt=T_ORBIT/10000)
    print()
    # 5000步: 额外验证
    ok2 = verify_two_body_circular(n_steps=5000, dt=T_ORBIT/5000)
    # 判定
    if ok1 and ok2:
        print("\n规则 7 总评: PASS ✓ (位置相对误差 < 1e-4)")
    else:
        print("\n规则 7 总评: FAIL")
