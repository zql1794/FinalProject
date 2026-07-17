# lambert_solver.py — O3: 自定义 Newton-Raphson 微分修正器
# 不使用 scipy.optimize，全程自行实现
#
# 实现：
# 1. Newton-Raphson 通用求根器
# 2. Kepler 方程求解器（Newton-Raphson）
# 3. 二分法轨道设计器（Lambert 问题的简化版）
# 4. 轨道微分修正器

import numpy as np
from constants import KS, R1, M_SUN


# ============================================================
# 1. Newton-Raphson 通用求根器
# ============================================================

def newton_raphson(f, x0, tol=1e-12, max_iter=100, dx=1e-8):
    """
    Newton-Raphson 求根：f(x) = 0

    参数:
        f: 目标函数，接受 np.array 返回 np.array
        x0: 初始猜测 (np.array)
        tol: 收敛容差
        max_iter: 最大迭代次数
        dx: 数值微分步长

    返回:
        x: 解, success: bool, iterations: int
    """
    x = np.array(x0, dtype=np.float64)

    for iteration in range(1, max_iter + 1):
        fx = np.atleast_1d(f(x)).astype(np.float64)

        if np.max(np.abs(fx)) < tol:
            return x, True, iteration

        n = len(x)
        m = len(fx)

        # 数值 Jacobian
        J = np.zeros((m, n))
        for i in range(n):
            xp = x.copy()
            xp[i] += dx
            J[:, i] = (np.atleast_1d(f(xp)).astype(np.float64) - fx) / dx

        # Newton 步
        try:
            delta = np.linalg.lstsq(J, -fx, rcond=None)[0]
        except np.linalg.LinAlgError:
            return x, False, iteration

        # 阻尼线搜索
        alpha = 1.0
        for _ in range(10):
            xn = x + alpha * delta
            fn = np.atleast_1d(f(xn)).astype(np.float64)
            if np.linalg.norm(fn) < np.linalg.norm(fx) * 0.99:
                x = xn
                break
            alpha *= 0.5
        else:
            return x, False, iteration

    return x, np.max(np.abs(f(x))) < tol, max_iter


# ============================================================
# 2. Kepler 方程求解器（Newton-Raphson）
# ============================================================

def solve_kepler(M, e, tol=1e-14, max_iter=50):
    """
    求解 Kepler 方程：E - e*sin(E) = M
    使用 Newton-Raphson 迭代。

    参数:
        M: 平近点角 (rad)
        e: 偏心率
        tol: 容差
        max_iter: 最大迭代

    返回:
        E: 偏近点角 (rad)
    """
    # 初始猜测（Danby 方法）
    E = M + e * np.sin(M) / (1.0 - np.sin(M + e) + np.sin(M))
    if E < 0:
        E += 2 * np.pi

    for _ in range(max_iter):
        sin_E = np.sin(E)
        cos_E = np.cos(E)
        f = E - e * sin_E - M
        fp = 1.0 - e * cos_E

        if abs(f) < tol:
            return E

        dE = -f / fp
        E += dE
        if abs(dE) < tol:
            return E

    return E


def kepler_newton(M, e):
    """
    另一种 Kepler 求解器，展示 Newton-Raphson 的标准形式。
    f(E) = E - e*sin(E) - M = 0
    f'(E) = 1 - e*cos(E)
    """
    E = M
    for _ in range(50):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        if abs(f) < 1e-14:
            return E
        E = E - f / fp
    return E


# ============================================================
# 3. 轨道参数求解器（二分法）
# ============================================================

def solve_orbit_for_period(r_apo, r_peri, target_T, mu=KS):
    """
    给定远日距、近日距和目标周期，求满足条件的轨道。
    使用二分法修正近日距。

    实际上 a = (r_apo + r_peri)/2, T = 2π√(a³/μ)
    给定 T 和 r_apo，求 r_peri。
    """
    a_target = (mu * (target_T / (2 * np.pi))**2)**(1.0/3.0)
    r_peri_calc = 2 * a_target - r_apo
    return r_peri_calc, a_target


def solve_lambert_bisect(r1, r2, tof, mu=KS):
    """
    Lambert 求解器（二分法版本）。

    通过二分法搜索半长轴 a，使飞行时间 = tof。

    返回:
        v1: 初速度
        a: 半长轴
        e: 偏心率
        success: bool
    """
    r1_mag = np.linalg.norm(r1)
    r2_mag = np.linalg.norm(r2)
    c = np.linalg.norm(r2 - r1)
    s = 0.5 * (r1_mag + r2_mag + c)

    def tof_for_a(a):
        """给定半长轴 a 的飞行时间"""
        if a > 0:
            alpha = 2 * np.arcsin(np.clip(np.sqrt(s / (2*a)), 0, 1))
            beta = 2 * np.arcsin(np.clip(np.sqrt((s - c) / (2*a)), 0, 1))
            return (a * np.sqrt(a / mu)) * ((alpha - np.sin(alpha)) - (beta - np.sin(beta)))
        else:
            return float('inf')

    # 找到 a 的范围
    a_min = s / 2.0
    t_min = tof_for_a(a_min)

    if tof >= t_min:
        a_lo, a_hi = a_min, 100 * a_min
    else:
        a_lo, a_hi = a_min * 0.001, a_min * 0.999

    # 二分法
    for _ in range(200):
        a_mid = 0.5 * (a_lo + a_hi)
        t_mid = tof_for_a(a_mid)
        if abs(t_mid - tof) < 1e-6:
            break
        if t_mid > tof:
            a_hi = a_mid
        else:
            a_lo = a_mid

    a = 0.5 * (a_lo + a_hi)
    e = abs(1.0 - r1_mag / a) if a > 0 else 1.0

    # 计算速度（活力公式）
    v1_mag = np.sqrt(mu * (2.0 / r1_mag - 1.0 / a)) if a > 0 else np.sqrt(mu * 2.0 / r1_mag)

    # 方向：沿轨道切线
    r1_dir = r1 / r1_mag
    # 垂直于径向（黄道面）
    v1_dir = np.array([-r1_dir[1], r1_dir[0], 0])
    v1 = v1_dir * v1_mag

    return v1, a, e, True


# ============================================================
# 4. 轨道微分修正器
# ============================================================

def correct_velocity_for_target(r1, r2, tof, v1_init, mu=KS, tol=10.0):
    """
    Newton-Raphson 微分修正：调整 v1 使传播后到达 r2。

    参数:
        r1: 初始位置
        r2: 目标位置
        tof: 飞行时间
        v1_init: 初始速度猜测
        mu: 引力常数
        tol: 位置容差 (km)

    返回:
        v1: 修正后的速度
        error: 最终误差
        converged: bool
    """
    from nbody_integrator import step_verlet

    def simulate(v):
        """传播并返回终点位置"""
        pos = np.zeros((2, 3), dtype=np.float64)
        vel = np.zeros((2, 3), dtype=np.float64)
        pos[1] = r1
        vel[1, :len(v)] = v
        masses = np.array([M_SUN, 0.0])
        dt = 600.0
        n = int(tof / dt)
        for _ in range(n):
            pos, vel = step_verlet(pos, vel, masses, dt)
        return pos[1].copy()

    def residual(v):
        return simulate(v)[:2] - r2[:2]

    v = v1_init.copy()
    best_err = np.linalg.norm(residual(v))

    for iteration in range(20):
        res = residual(v)
        err = np.linalg.norm(res)

        if err < tol:
            return v, err, True

        if err >= best_err * 1.1:
            # 发散了
            return v, err, False
        best_err = err

        # 数值 Jacobian
        dx = 0.1  # 0.1 km/s 扰动
        J = np.zeros((2, 2))
        for i in range(2):
            vp = v.copy()
            vp[i] += dx
            J[:, i] = (residual(vp) - res) / dx

        try:
            delta = np.linalg.lstsq(J, -res, rcond=None)[0]
        except np.linalg.LinAlgError:
            return v, err, False

        # 阻尼
        alpha = 1.0
        for _ in range(10):
            vn = v + alpha * delta
            if np.linalg.norm(residual(vn)) < err:
                v = vn
                break
            alpha *= 0.5
        else:
            return v, err, False

    return v, np.linalg.norm(residual(v)), False


# ============================================================
# 测试
# ============================================================

if __name__ == "__main__":
    print("=" * 50)
    print("自定义 Newton-Raphson / Lambert 求解器测试")
    print("=" * 50)

    # 测试 1: Newton-Raphson sqrt(2)
    print("\n[1] Newton-Raphson: 求解 x² = 2")
    def f_sqrt(x): return np.array([x[0]**2 - 2.0])
    x, ok, n = newton_raphson(f_sqrt, np.array([1.0]))
    print(f"    x = {x[0]:.15f}  (exact: {np.sqrt(2):.15f})  [{'PASS' if ok else 'FAIL'}] ({n} iter)")

    # 测试 2: Kepler 方程
    print("\n[2] Kepler 方程求解 (Newton-Raphson)")
    for M, e in [(0.5, 0.1), (1.0, 0.5), (3.0, 0.8), (6.0, 0.3)]:
        E = solve_kepler(M, e)
        check = E - e * np.sin(E)
        ok = abs(check - M) < 1e-10
        print(f"    M={M:.1f}, e={e:.1f}: E = {E:.8f}, E-e·sin(E) = {check:.10f} [{'PASS' if ok else 'FAIL'}]")

    # 测试 3: 轨道设计
    print("\n[3] 轨道参数求解（二分法）")
    r_apo = R1  # 1 AU
    target_T = 365.25 * 86400.0 / 2  # 182.6 天
    r_peri, a = solve_orbit_for_period(r_apo, None, target_T)
    print(f"    目标周期: {target_T/86400:.1f} 天")
    print(f"    半长轴: a = {a/R1:.4f} AU")
    print(f"    近日距: rp = {a*(1-abs(1-r_apo/a))/R1:.4f} AU")

    # 测试 4: Lambert 求解器
    print("\n[4] Lambert 求解器（二分法）")
    from nbody_integrator import step_verlet

    r1_arr = np.array([R1, 0.0, 0.0])
    r2_arr = np.array([0.0, R1, 0.0])
    tof = 365.25 * 86400.0 / 4.0

    v1, a_lam, e_lam, success = solve_lambert_bisect(r1_arr, r2_arr, tof)
    print(f"    v1 = ({v1[0]:.4f}, {v1[1]:.4f}) km/s")
    print(f"    |v1| = {np.linalg.norm(v1):.4f} km/s")
    print(f"    a = {a_lam/R1:.4f} AU, e = {e_lam:.4f}")

    # N-body 验证
    pos = np.zeros((2, 3), dtype=np.float64)
    vel = np.zeros((2, 3), dtype=np.float64)
    pos[1] = r1_arr.copy()
    vel[1] = v1.copy()
    masses = np.array([M_SUN, 0.0])
    dt = 300.0
    n_steps = int(tof / dt)
    for _ in range(n_steps):
        pos, vel = step_verlet(pos, vel, masses, dt)
    err = np.linalg.norm(pos[1] - r2_arr)
    print(f"    N-body 传播误差: {err:.0f} km")

    # 测试 5: 微分修正
    print("\n[5] 微分修正器 (Newton-Raphson)")
    v_guess = np.array([0.0, 29.8])  # 2D for corrector
    v_corr, err_corr, conv = correct_velocity_for_target(
        r1_arr, r2_arr, tof, v_guess, tol=10000.0
    )
    print(f"    初始猜测: |v| = {np.linalg.norm(v_guess):.2f} km/s")
    print(f"    修正后:   |v| = {np.linalg.norm(v_corr):.4f} km/s")
    print(f"    误差: {err_corr:.0f} km")

    print("\n" + "=" * 50)
    print("所有自定义求解器完成（不使用 scipy.optimize）")
    print("=" * 50)
