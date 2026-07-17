# lunar_flyby.py — M4: 月球借力（双曲线偏折）
# 两套实现：解析公式 + 数值仿真

import numpy as np

from constants import (
    G, M_MOON, MU_MOON, R_MOON, SOI_MOON,
    RM_MIN, RM_MAX,
    M_EARTH, M_SUN,
)


# ============================================================
# 4.1 解析实现：双曲线偏折公式
# ============================================================

def hyperbola_deflection(rp, v_inf):
    """
    计算双曲线偏折角（解析公式）。

    参数:
        rp:    近月距 (km) — 从月心算起
        v_inf: 无穷远超速 (km/s) — 火箭相对月球的双曲线超速

    返回:
        delta: 偏折角 (rad)
        e_h:   双曲线偏心率
    """
    mu_m = G * M_MOON
    e_h = 1.0 + rp * v_inf**2 / mu_m
    delta = 2.0 * np.arcsin(1.0 / e_h)
    return delta, e_h


def v_out_from_deflection(v_in, delta, side="leading"):
    """
    给定入射速度 v_in 和偏折角 delta，计算出射速度 v_out。

    参数:
        v_in:  入射速度向量 (2D, km/s) — 在月球参考系中
        delta: 偏折角 (rad)
        side:  "leading" (从月球运动方向前侧绕过) 或 "trailing" (后侧)

    返回:
        v_out: 出射速度向量 (2D, km/s)
    """
    v_inf = np.linalg.norm(v_in)
    if v_inf < 1e-10:
        return v_in.copy()

    # 单位入射方向
    u_in = v_in / v_inf

    # 旋转角度 = delta (leading = 逆时针, trailing = 顺时针)
    sign = 1.0 if side == "leading" else -1.0
    angle = sign * delta

    # 2D 旋转矩阵
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    v_out = np.array([
        cos_a * u_in[0] - sin_a * u_in[1],
        sin_a * u_in[0] + cos_a * u_in[1],
    ]) * v_inf

    return v_out


def compute_flyby_analytic(v_sc_helio, v_moon_helio, rp, side="leading"):
    """
    完整的月球借力解析计算。

    参数:
        v_sc_helio:  火箭日心速度 (2D, km/s) — 进入月球 SOI 前
        v_moon_helio: 月球日心速度 (2D, km/s)
        rp:          近月距 (km)
        side:        "leading" 或 "trailing"

    返回:
        dict 包含:
            v_in_inf:     入射超速向量（月球系）
            v_out_inf:    出射超速向量（月球系）
            v_out_helio:  出射日心速度
            delta_v:      借力产生的速度变化（日心系中的改变量）
            delta:        偏折角 (rad)
            e_h:          双曲线偏心率
    """
    # 转换到月球参考系
    v_in_inf = v_sc_helio - v_moon_helio  # 入射超速（月球系）
    v_inf = np.linalg.norm(v_in_inf)

    if v_inf < 0.1:
        # 超速太小，借力效应可忽略
        return {
            "v_in_inf": v_in_inf,
            "v_out_inf": v_in_inf.copy(),
            "v_out_helio": v_sc_helio.copy(),
            "delta_v": np.zeros(2),
            "delta": 0.0,
            "e_h": float("inf"),
        }

    # 双曲线偏折
    delta, e_h = hyperbola_deflection(rp, v_inf)
    v_out_inf = v_out_from_deflection(v_in_inf, delta, side)

    # 转回日心系
    v_out_helio = v_out_inf + v_moon_helio

    return {
        "v_in_inf": v_in_inf,
        "v_out_inf": v_out_inf,
        "v_out_helio": v_out_helio,
        "delta_v": v_out_helio - v_sc_helio,
        "delta": delta,
        "e_h": e_h,
    }


# ============================================================
# 4.2 数值实现：N-体仿真穿过月球 SOI
# ============================================================

def simulate_flyby_numerical(pos_sc, vel_sc, pos_moon, vel_moon,
                             rp, dt=10.0, max_steps=500000):
    """
    数值仿真月球借力：RK4 积分器（在近月点附近更精确）。

    参数:
        pos_sc:     火箭位置 (2D, km) — 日心系
        vel_sc:     火箭速度 (2D, km/s) — 日心系
        pos_moon:   月球位置 (2D, km) — 日心系
        vel_moon:   月球速度 (2D, km/s) — 日心系
        rp:         近月距 (km)
        dt:         积分步长 (s)
        max_steps:  最大步数

    返回:
        dict 包含:
            v_out_helio:  出射日心速度
            delta_v:      速度变化
            min_dist:     最小月心距
            trajectory:   月心系轨迹点列表
    """
    mu_m = G * M_MOON

    # 转换到月心系
    rel_vel = vel_sc - vel_moon

    v_inf = np.linalg.norm(rel_vel)
    if v_inf < 0.01:
        return {
            "v_out_helio": vel_sc.copy(),
            "delta_v": np.zeros(2),
            "min_dist": np.linalg.norm(pos_sc - pos_moon),
            "trajectory": np.array([]),
        }

    # 计算碰撞参数 b
    b = rp * np.sqrt(1.0 + 2.0 * mu_m / (rp * v_inf**2))

    # 在月心系中设置初始条件
    u_v = rel_vel / v_inf
    u_perp = np.array([-u_v[1], u_v[0]])

    r_start = SOI_MOON * 2
    pos_init = -u_v * r_start + u_perp * b
    vel_init = rel_vel.copy()

    trajectory = []
    pos = pos_init.copy()
    vel = vel_init.copy()

    min_dist = np.linalg.norm(pos)
    entered_soi = False

    # RK4 积分器（近月点附近更精确）
    def accel(p):
        r = np.linalg.norm(p)
        if r < 1e-6:
            r = 1e-6
        return -mu_m * p / r**3

    def rk4_step(p, v, h):
        k1v = accel(p)
        k1p = v

        k2v = accel(p + 0.5*h*k1p)
        k2p = v + 0.5*h*k1v

        k3v = accel(p + 0.5*h*k2p)
        k3p = v + 0.5*h*k2v

        k4v = accel(p + h*k3p)
        k4p = v + h*k3v

        return p + h/6*(k1p + 2*k2p + 2*k3p + k4p), \
               v + h/6*(k1v + 2*k2v + 2*k3v + k4v)

    for step in range(max_steps):
        r = np.linalg.norm(pos)
        if r <= SOI_MOON:
            entered_soi = True

        pos, vel = rk4_step(pos, vel, dt)

        r_new = np.linalg.norm(pos)
        if r_new < min_dist:
            min_dist = r_new

        if step % 100 == 0:
            trajectory.append(pos.copy())

        if entered_soi and r_new > SOI_MOON:
            break

    # 转回日心系
    v_out_helio = vel + vel_moon

    return {
        "v_out_helio": v_out_helio,
        "delta_v": v_out_helio - vel_sc,
        "min_dist": min_dist,
        "trajectory": np.array(trajectory) if trajectory else np.array([]),
    }


# ============================================================
# 4.3 对比验证
# ============================================================

def verify_flyby_full(rm=2500.0, v_inf_mag=7.0, side="trailing"):
    """
    Rule 12: 完整对比验证 — 解析双曲线公式 vs 数值 RK4 仿真。
    使用实际任务参数 (v_inf ≈ 7 km/s for rp≈0.26 AU)。

    返回: dict with comparison metrics
    """
    from constants import SOI_MOON

    print(f"=== M12: 月球借力完整对比 (解析 vs 数值) ===")
    print(f"  参数: v_inf={v_inf_mag:.1f} km/s, rm={rm:.0f} km, 方向={side}")

    # 实际月球日心速度 (近似)
    v_moon_helio = np.array([0.0, 29.8])

    # 入射方向: trailing = 从月球运动方向后侧接近
    if side == "trailing":
        v_in_inf = np.array([0.0, v_inf_mag])   # 同方向
    else:
        v_in_inf = np.array([0.0, -v_inf_mag])  # 反方向

    v_sc_helio = v_moon_helio + v_in_inf

    # --- 解析解 ---
    result_a = compute_flyby_analytic(v_sc_helio, v_moon_helio, rm, side=side)
    delta_a_deg = float(np.degrees(result_a['delta']))
    v_out_a_mag = float(np.linalg.norm(result_a['v_out_helio']))
    dv_a_mag = float(np.linalg.norm(result_a['delta_v']))

    # --- 数值解 (RK4) ---
    pos_moon_h = np.array([1.0e8, 0.0])
    vel_moon_h = v_moon_helio.copy()
    pos_sc_h = pos_moon_h.copy()
    vel_sc_h = v_sc_helio.copy()

    result_n = simulate_flyby_numerical(
        pos_sc_h, vel_sc_h, pos_moon_h, vel_moon_h, rm, dt=30.0
    )
    v_out_n_mag = float(np.linalg.norm(result_n['v_out_helio']))
    dv_n_mag = float(np.linalg.norm(result_n['delta_v']))

    # 数值偏折角 (月心系)
    v_out_n_moon = result_n['v_out_helio'] - v_moon_helio
    v_in_moon = v_in_inf
    cos_angle_n = np.clip(
        np.dot(v_out_n_moon, v_in_moon) /
        (np.linalg.norm(v_out_n_moon) * np.linalg.norm(v_in_moon)), -1.0, 1.0
    )
    delta_n_deg = float(np.degrees(np.arccos(cos_angle_n)))

    # --- 对比表 ---
    delta_diff = abs(delta_a_deg - delta_n_deg)
    v_diff = abs(v_out_a_mag - v_out_n_mag)
    dv_diff = abs(dv_a_mag - dv_n_mag)
    v_diff_rel = v_diff / max(v_out_a_mag, 1e-6) * 100

    print(f"\n  {'参数':<25} {'解析':>12} {'数值':>12} {'差异':>12}")
    print(f"  {'-'*60}")
    print(f"  {'偏折角 (°)':<25} {delta_a_deg:>12.4f} {delta_n_deg:>12.4f} {delta_diff:>12.4f}")
    print(f"  {'|v_out| (km/s)':<25} {v_out_a_mag:>12.4f} {v_out_n_mag:>12.4f} {v_diff:>12.4f}")
    print(f"  {'|Δv| (km/s)':<25} {dv_a_mag:>12.4f} {dv_n_mag:>12.4f} {dv_diff:>12.4f}")
    print(f"  {'|v_out| 相对差 (%)':<25} {'':>12} {'':>12} {v_diff_rel:>12.4f}")
    print(f"  {'最小月心距 (km)':<25} {rm:>12.1f} {result_n['min_dist']:>12.1f} "
          f"{abs(rm-result_n['min_dist']):>12.1f}")

    # 判定
    angle_pass = delta_diff < 5.0
    vel_pass = v_diff_rel < 5.0
    dist_pass = abs(rm - result_n['min_dist']) < max(rm * 0.1, 100)

    all_pass = angle_pass and vel_pass and dist_pass
    print(f"\n  判定: 偏折角差异={'PASS' if angle_pass else 'FAIL'} "
          f"({delta_diff:.2f}° < 5°), "
          f"速度差异={'PASS' if vel_pass else 'FAIL'} "
          f"({v_diff_rel:.2f}% < 5%), "
          f"近月距={'PASS' if dist_pass else 'FAIL'}")
    print(f"  总评: {'PASS ✓' if all_pass else 'FAIL ✗'}")

    return {
        "analytic": {"delta_deg": delta_a_deg, "v_out": v_out_a_mag, "dv": dv_a_mag},
        "numerical": {"delta_deg": delta_n_deg, "v_out": v_out_n_mag, "dv": dv_n_mag,
                      "min_dist": float(result_n['min_dist'])},
        "differences": {"delta_deg": delta_diff, "v_out_rel_pct": v_diff_rel,
                        "dv_abs": dv_diff},
        "all_pass": all_pass,
    }


def verify_flyby():
    """向后兼容的快速验证"""
    print("=== M4: 月球借力验证（解析 vs 数值 — 快速测试）===")
    # 小 v_inf 测试
    v_moon_helio = np.array([0.0, 29.8])
    v_inf_mag = 0.8
    v_in_inf = np.array([0.0, -v_inf_mag])
    v_sc_helio = v_moon_helio + v_in_inf
    rp = RM_MIN + 500

    result_a = compute_flyby_analytic(v_sc_helio, v_moon_helio, rp, side="trailing")
    print(f"\n  解析: δ={np.degrees(result_a['delta']):.2f}°, e={result_a['e_h']:.4f}")

    pos_moon_h = np.array([1e8, 0.0])
    vel_moon_h = np.array([0.0, 29.8])
    result_n = simulate_flyby_numerical(pos_moon_h, v_sc_helio, pos_moon_h, vel_moon_h, rp, dt=60.0)
    print(f"  数值: min_dist={result_n['min_dist']:.1f} km")

    # 偏折角对比
    v_out_n_moon = result_n["v_out_helio"] - v_moon_helio
    cos_angle_n = np.clip(np.dot(v_out_n_moon, v_in_inf) /
        (np.linalg.norm(v_out_n_moon) * v_inf_mag), -1, 1)
    angle_n = np.degrees(np.arccos(cos_angle_n))
    diff = abs(np.degrees(result_a['delta']) - angle_n)
    print(f"  解析偏折: {np.degrees(result_a['delta']):.2f}°")
    print(f"  数值偏折: {angle_n:.2f}°")
    print(f"  差异: {diff:.2f}° → {'PASS' if diff < 5 else 'FAIL'}")


def verify_flyby_mission(rm=2500.0, rp_au=0.26):
    """使用实际任务参数对比验证 (Rule 12)"""
    from constants import AU, R1, V2, KS, VE
    rp = rp_au * AU
    a = (R1 + rp) / 2.0
    v_dep = np.sqrt(KS * (2.0/R1 - 1.0/a))
    v_inf_mag = abs(v_dep - VE)  # 实际超速

    print(f"\n=== 实际任务参数验证 (rp={rp_au} AU) ===")
    print(f"  v_dep = {v_dep:.2f} km/s, v_inf = {v_inf_mag:.2f} km/s")
    return verify_flyby_full(rm=rm, v_inf_mag=v_inf_mag, side="trailing")


if __name__ == "__main__":
    verify_flyby()
