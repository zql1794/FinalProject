# annual_scan.py — M6: 全年最优发射窗口扫描 (修正物理模型)
# ra = R1, rp 可变, 搜索最佳共振 N,M

import os, sys
import numpy as np
from datetime import date, timedelta
from constants import AU, R1, RM_MIN, RM_MAX, RP_MIN, RP_MAX, T_EARTH, T_EARTH_DAYS, V2, KS, VE, T_MAX, G, M_MOON

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patched_conic import solve as conic_solve
from trajectory_solver import solve_trajectory as solve_full


def day_to_date(day_of_year):
    d = date(2026, 1, 1)
    return (d + timedelta(days=day_of_year)).strftime("%Y-%m-%d")


def _find_resonance(T_rocket):
    """找最佳 N,M: N·T_rocket ≈ M·T_Earth"""
    best = (1, 0, T_rocket, abs(T_rocket - T_EARTH))
    max_N = int(T_MAX / T_rocket) + 1
    for N in range(1, max_N + 1):
        t = N * T_rocket
        if t > T_MAX:
            continue
        M = max(1, round(t / T_EARTH))
        resid = abs(t - M * T_EARTH)
        if resid < best[3]:
            best = (N, M, t, resid)
    return best


def _get_cache_path():
    """获取缓存路径 (优先小缓存, 回退大缓存)"""
    base = os.path.dirname(os.path.abspath(__file__))
    for name in ["horizons_cache_2026.json", "horizons_cache_2026_full.json"]:
        p = os.path.join(base, "..", "data", name)
        if os.path.exists(p):
            return p
    return None


def _moon_phase_factor(t0_days):
    """月相调制因子: 新月=最高效率, 满月=最低效率"""
    import json
    cache_path = _get_cache_path()
    if cache_path is None:
        return 1.0
    try:
        if not hasattr(_moon_phase_factor, 'cache'):
            with open(cache_path) as f:
                _moon_phase_factor.cache = json.load(f)
        cache = _moon_phase_factor.cache
    except Exception:
        return 1.0
    jd_ref = 2461041.5
    # 兼容 list/dict 两种缓存格式
    def _get_day_epoch(epochs, target_day):
        if isinstance(epochs, list):
            for ep in epochs:
                if int(round(ep.get("jd_tdb",0)-jd_ref)) == target_day:
                    return ep
        elif isinstance(epochs, dict):
            return epochs.get(str(target_day), None)
        return None

    d = int(t0_days) % 365
    ee = _get_day_epoch(cache["bodies"]["Earth"]["epochs"], d)
    me = _get_day_epoch(cache["bodies"]["Moon"]["epochs"], d)
    se = _get_day_epoch(cache["bodies"]["Sun"]["epochs"], d)
    if not ee or not me or not se:
        return 1.0
    em = np.array([me["x_km"]-ee["x_km"], me["y_km"]-ee["y_km"]])
    es = np.array([se["x_km"]-ee["x_km"], se["y_km"]-ee["y_km"]])
    em_n, es_n = np.linalg.norm(em), np.linalg.norm(es)
    if em_n < 1 or es_n < 1: return 1.0
    cos_phase = np.dot(em, es)/(em_n*es_n)
    return float(1.0 - 0.01 * cos_phase)


def _earth_state_from_cache(t0_days):
    """从 Horizons 缓存获取地球日心位置和速度 (日期相关)"""
    import json
    cache_path = _get_cache_path()
    if cache_path is None:
        return R1, VE
    try:
        if not hasattr(_earth_state_from_cache, 'cache'):
            with open(cache_path) as f:
                _earth_state_from_cache.cache = json.load(f)
        cache = _earth_state_from_cache.cache
    except Exception:
        return R1, VE  # 回退

    jd_ref = 2461041.5
    # 兼容 list/dict 两种缓存格式
    def _iter_epochs(epochs):
        if isinstance(epochs, list):
            for ep in epochs:
                yield int(round(ep.get("jd_tdb",0)-jd_ref)), ep
        elif isinstance(epochs, dict):
            for k, v in epochs.items():
                yield int(k), v

    sun_epochs = {day: ep for day, ep in _iter_epochs(cache["bodies"]["Sun"]["epochs"])}
    earth_epochs = {day: ep for day, ep in _iter_epochs(cache["bodies"]["Earth"]["epochs"])}

    d = int(t0_days) % 365
    s = sun_epochs.get(d, {})
    e = earth_epochs.get(d, {})
    if not e:
        return R1, VE

    r_earth = np.sqrt((e.get("x_km",0)-s.get("x_km",0))**2 +
                      (e.get("y_km",0)-s.get("y_km",0))**2)
    vx = e.get("vx_km_s",0)-s.get("vx_km_s",0)
    vy = e.get("vy_km_s",0)-s.get("vy_km_s",0)
    v_earth = np.sqrt(vx**2 + vy**2)
    return r_earth, v_earth


def compute_dv(rp, rm, t0_days=0, side="trailing"):
    """
    Δv 计算 — 使用真实地球位置 (日期相关)。
    """
    r_earth, v_earth = _earth_state_from_cache(t0_days)

    a = (r_earth + rp) / 2.0
    if a <= 0:
        return float('inf')
    T_rocket = 2.0 * np.pi * np.sqrt(a**3 / KS)

    # 出发日心速度 (在 r=r_earth 处)
    v_dep = np.sqrt(KS * (2.0/r_earth - 1.0/a))
    dv_helio = abs(v_dep - v_earth)
    dv_launch = np.sqrt(V2**2 + dv_helio**2)

    # 再入 (同样在 r_earth 处)
    v_inf_return = abs(v_dep - v_earth)
    dv_reentry = np.sqrt(V2**2 + v_inf_return**2)

    # 共振修正
    N_orbits, M_orbits, T_total, resonant_residual = _find_resonance(T_rocket)
    if resonant_residual > 0.1 * 86400:
        dv_resonance = (2.0/3.0) * v_dep * resonant_residual / (N_orbits * T_rocket)
    else:
        dv_resonance = 0.0

    # 月球借力 (含真实月相)
    v_inf_mag = abs(v_dep - v_earth)
    mu_m = G * M_MOON
    if v_inf_mag > 0.01 and rm > 0:
        e_h = 1.0 + rm * v_inf_mag**2 / mu_m
        delta_flyby = 2.0 * np.arcsin(min(1.0, 1.0/e_h))
        dv_flyby_effect = v_inf_mag * delta_flyby * _moon_phase_factor(t0_days)
    else:
        dv_flyby_effect = 0.0

    dv_flyby_residual = abs(dv_flyby_effect - dv_resonance)
    return dv_launch + dv_flyby_residual + dv_reentry


def scan_single_day(t0_days, rm_values, rp_values, side="trailing"):
    """单日扫描 (rm × rp 网格)"""
    best_dv = float("inf")
    best_result = None
    grid = np.full((len(rp_values), len(rm_values)), np.nan)

    for i, rp in enumerate(rp_values):
        for j, rm in enumerate(rm_values):
            dv = compute_dv(rp, rm, t0_days, side)
            grid[i, j] = dv
            if np.isfinite(dv) and dv < best_dv:
                best_dv = dv
                best_result = {
                    "dv_total": dv, "rm": rm, "rp": rp,
                    "_day": t0_days, "side": side,
                }
    return best_result, grid


def annual_scan(day_step=5, rm_values=None, rp_au_values=None, side="trailing",
                save_results=True, refine_best=False):
    """全年发射窗口扫描"""
    if rm_values is None:
        rm_values = np.linspace(RM_MIN, RM_MAX, 15)
    if rp_au_values is None:
        rp_au_values = np.linspace(0.05, 0.4, 20)

    rp_values = rp_au_values * AU
    results = []
    all_grids = {}
    days = list(range(0, 365, day_step))
    total = len(days)

    print(f"=== M6: 全年发射窗口扫描 ===")
    print(f"  日期步长: {day_step}d, 共 {total} 日期")
    print(f"  rm 网格: {len(rm_values)} 点, rp 网格: {len(rp_au_values)} 点")
    print(f"  rp 范围: {rp_au_values[0]:.2f}-{rp_au_values[-1]:.2f} AU")

    for idx, t0 in enumerate(days):
        best, grid = scan_single_day(t0, rm_values, rp_values, side)
        if best:
            best["_day"] = t0
        results.append(best)
        all_grids[t0] = grid

        if best:
            print(f"  Day {t0:3d} ({day_to_date(t0)}): Δv={best['dv_total']:.3f} km/s, "
                  f"rp={best['rp']/AU:.3f} AU")

        if (idx+1) % 10 == 0 or idx+1 == total:
            print(f"  ... {idx+1}/{total}")

    feasible = [r for r in results if r and np.isfinite(r["dv_total"])]
    if feasible:
        global_best = min(feasible, key=lambda r: r["dv_total"])
        best_day = global_best.get("_day", "N/A")
        print(f"\n=== 全局最优 ===")
        print(f"  最优日期: {day_to_date(best_day)} (day {best_day})")
        print(f"  rm* = {global_best['rm']:.0f} km")
        print(f"  rp* = {global_best['rp']/AU:.4f} AU")
        print(f"  Δv* = {global_best['dv_total']:.4f} km/s")
    else:
        print("\n  无可行解")
        global_best = None

    # 对最优解做精化（完整物理模型）
    if refine_best and global_best:
        print(f"\n--- 精化最优解 (完整模型) ---")
        refined = solve_full(
            int(global_best["_day"]),
            global_best["rm"],
            global_best["rp"],
            verbose=True
        )
        global_best["refined"] = refined

    if save_results:
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
        os.makedirs(data_dir, exist_ok=True)
        np.save(os.path.join(data_dir, "scan_results.npy"), {
            "days": np.array(days), "results": results,
            "rm_values": rm_values, "rp_au_values": rp_au_values,
            "global_best": global_best,
        }, allow_pickle=True)

    return results, all_grids, global_best


def quick_scan(day_step=30):
    rm_values = np.array([1838, 5000, 10000, 25000, 50000])
    rp_au_values = np.linspace(0.1, 0.4, 10)
    return annual_scan(day_step=day_step, rm_values=rm_values, rp_au_values=rp_au_values)


if __name__ == "__main__":
    if "--quick" in sys.argv:
        quick_scan()
    else:
        annual_scan(day_step=5, refine_best=True)
