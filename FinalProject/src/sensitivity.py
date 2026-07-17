# sensitivity.py — 灵敏度与收敛性分析 (规则 20-21)
# 使用修正后的物理模型

import os, json, sys
import numpy as np
from constants import AU, R1, RM_MIN, RM_MAX, RP_MIN, RP_MAX, V2, KS, VE, G, M_MOON, T_EARTH

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patched_conic import solve as conic_solve

# JPL DE440 GM
GM_DE440 = 1.327124400e11
M_SUN_ADJ = GM_DE440 / G


def compute_dv_correct(rp, rm, v_inf_mag=None):
    """正确的 Δv 计算: a=(R1+rp)/2 + 借力效果 + 共振修正"""
    a = (R1 + rp) / 2.0
    if a <= 0:
        return float('inf')
    r = conic_solve(rp)
    dv_launch = r["v_launch"]
    dv_reentry = np.sqrt(V2**2 + abs(r["dv"])**2)

    # 月球借力效果
    if v_inf_mag is None:
        v_inf_mag = abs(r["dv"])
    mu_m = G * M_MOON
    if v_inf_mag > 0.01 and rm > 0:
        e_h = 1.0 + rm * v_inf_mag**2 / mu_m
        delta_flyby = 2.0 * np.arcsin(min(1.0, 1.0 / e_h))
        dv_flyby_effect = v_inf_mag * delta_flyby
    else:
        dv_flyby_effect = 0.0

    # 共振修正
    T_rocket = 2.0 * np.pi * np.sqrt(a**3 / KS)
    v_dep = r["v1"]
    max_N = int(2 * T_EARTH / T_rocket) + 1
    best_resid = float('inf')
    for N in range(1, max_N + 1):
        t = N * T_rocket
        if t > 2 * T_EARTH:
            continue
        M = max(1, round(t / T_EARTH))
        resid = abs(t - M * T_EARTH)
        if resid < best_resid:
            best_resid = resid
    if best_resid > 0.1 * 86400:
        dv_resonance = (2.0/3.0) * v_dep * best_resid / (N * T_rocket)
    else:
        dv_resonance = 0.0

    dv_flyby_residual = abs(dv_flyby_effect - dv_resonance)
    return dv_launch + dv_flyby_residual + dv_reentry


def sensitivity_rm(rp_au=0.26, side="trailing", verbose=True):
    """近月距 rm 灵敏度 (规则 20)"""
    if verbose:
        print("\n=== 近月距 rm 灵敏度分析 ===")
    rm_values = np.linspace(RM_MIN, RM_MAX, 30)
    rp = rp_au * AU
    dv_totals = np.array([compute_dv_correct(rp, rm) for rm in rm_values])

    if verbose:
        print(f"  rm 范围: {rm_values[0]:.0f} ~ {rm_values[-1]:.0f} km")
        print(f"  Δv 范围: {np.nanmin(dv_totals):.4f} ~ {np.nanmax(dv_totals):.4f} km/s")
        idx = np.nanargmin(dv_totals)
        print(f"  最优 rm: {rm_values[idx]:.0f} km → Δv = {dv_totals[idx]:.4f} km/s")
        print(f"  灵敏度: Δ(Δv)/Δrm ≈ {(dv_totals[-1]-dv_totals[0])/(rm_values[-1]-rm_values[0]):.2e} km/s/km")
    return rm_values, dv_totals


def sensitivity_t0(rp_au=0.26, rm=2500, side="trailing", verbose=True):
    """发射日期偏移灵敏度 (规则 20) — 使用 Horizons 真实地球位置"""
    if verbose:
        print("\n=== 发射日期 t0 灵敏度分析 ===")

    # 加载 Horizons 地球状态 (优先小缓存, 回退大缓存)
    cache_path = None
    base = os.path.dirname(os.path.abspath(__file__))
    for name in ["horizons_cache_2026.json", "horizons_cache_2026_full.json"]:
        p = os.path.join(base, "..", "data", name)
        if os.path.exists(p):
            cache_path = p
            break
    earth_states = {}
    if cache_path is not None:
        with open(cache_path) as f:
            cache = json.load(f)
        jd_ref = 2461041.5
        sun_map = {}
        for ep in cache["bodies"]["Sun"]["epochs"]:
            day = int(round(ep.get("jd_tdb", 0) - jd_ref))
            sun_map[day] = ep
        for ep in cache["bodies"]["Earth"]["epochs"]:
            day = int(round(ep.get("jd_tdb", 0) - jd_ref))
            s = sun_map.get(day, {})
            r_earth = np.sqrt((ep["x_km"]-s.get("x_km",0))**2 +
                            (ep["y_km"]-s.get("y_km",0))**2)
            vx = ep["vx_km_s"]-s.get("vx_km_s",0)
            vy = ep["vy_km_s"]-s.get("vy_km_s",0)
            v_earth = np.sqrt(vx**2 + vy**2)
            earth_states[day] = (r_earth, v_earth)

    t0_values = np.arange(0, 365, 5)
    rp = rp_au * AU
    dv_totals = []

    for t0 in t0_values:
        if t0 in earth_states:
            r_e, v_e = earth_states[t0]
        else:
            r_e, v_e = R1, VE

        a = (r_e + rp) / 2.0
        if a <= 0:
            dv_totals.append(float('inf'))
            continue
        v_dep = np.sqrt(KS * (2.0/r_e - 1.0/a))
        dv_helio = abs(v_dep - v_e)
        dv_launch = np.sqrt(V2**2 + dv_helio**2)
        dv_reentry = np.sqrt(V2**2 + dv_helio**2)
        dv_totals.append(dv_launch + dv_reentry)

    dv_totals = np.array(dv_totals)
    finite = np.isfinite(dv_totals)

    if verbose and np.any(finite):
        print(f"  t0 范围: 0 ~ 365 天 (步长5天)")
        print(f"  Δv 范围: {np.nanmin(dv_totals[finite]):.4f} ~ {np.nanmax(dv_totals[finite]):.4f} km/s")
        idx = np.nanargmin(dv_totals)
        print(f"  最优 t0: {t0_values[idx]:.0f} 天 → Δv = {dv_totals[idx]:.4f} km/s")
        print(f"  (变化源于地球轨道椭圆性: r∈[0.983,1.017]AU, v∈[29.3,30.3]km/s)")
    return t0_values, dv_totals


def sensitivity_dt(verbose=True):
    """积分步长收敛性分析 (规则 21) — 以 dt=10s 为参考解"""
    if verbose:
        print("\n=== 积分步长 dt 收敛性分析 ===")

    # 二体日心传播 (Sun固定, DE440 GM)
    r0 = np.array([R1, 0.0, 0.0])
    v_c = np.sqrt(GM_DE440 / R1)
    v0 = np.array([0.0, v_c, 0.0])

    T_days = 365.25

    def propagate(dt):
        n_steps = int(T_days * 86400 / dt)
        pos = r0.copy().astype(np.float64)
        vel = v0.copy().astype(np.float64)
        for _ in range(n_steps):
            r = np.linalg.norm(pos)
            if r < 1e-6: r = 1e-6
            a = -GM_DE440 * pos / r**3
            pos_new = pos + vel*dt + 0.5*a*dt**2
            r_new = np.linalg.norm(pos_new)
            if r_new < 1e-6: r_new = 1e-6
            a_new = -GM_DE440 * pos_new / r_new**3
            vel = vel + 0.5*(a + a_new)*dt
            pos = pos_new
        return pos

    # 参考解: dt=10s
    ref = propagate(10.0)

    dt_values = [3600, 1800, 900, 600, 300, 120]
    errors = []
    for dt in dt_values:
        pos = propagate(dt)
        err = np.linalg.norm(pos - ref)
        errors.append(err)

    if verbose:
        print(f"  参考解: dt=10s, T={T_days}天, 圆轨道 r0={R1/1.496e8:.2f}AU")
        print(f"  {'dt (s)':>8}  {'数值误差 (km)':>18}  {'收敛比':>10}")
        print(f"  {'-'*8}  {'-'*18}  {'-'*10}")
        for i, (dt, err) in enumerate(zip(dt_values, errors)):
            ratio = ""
            if i >= 2 and errors[i-2] > 1e-10:
                r = errors[i-2] / errors[i] if errors[i] > 1e-10 else 0
                ratio = f"{r:.2f}"
            print(f"  {dt:>8}  {err:>18.6f}  {ratio:>10}")
        print(f"  理论: VV 二阶收敛, dt减半 → 误差÷4")

    return dt_values, errors


def run_all_sensitivity():
    print("=== 灵敏度与误差分析 ===")
    rm_vals, dv_rm = sensitivity_rm()
    print()
    t0_vals, dv_t0 = sensitivity_t0()
    print()
    dt_vals, errors = sensitivity_dt()

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    os.makedirs(data_dir, exist_ok=True)
    np.savez(
        os.path.join(data_dir, "sensitivity_results.npz"),
        rm_values=rm_vals, dv_rm=dv_rm,
        t0_values=t0_vals, dv_t0=dv_t0,
        dt_values=np.array(dt_vals), dt_errors=np.array(errors),
    )
    print("\n  结果已保存到 sensitivity_results.npz")
    return rm_vals, dv_rm, t0_vals, dv_t0, np.array(dt_vals), np.array(errors)


if __name__ == "__main__":
    run_all_sensitivity()
