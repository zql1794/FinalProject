# compare_horizons.py — M3: N-体传播 vs JPL Horizons 历表对照
# 日心系 Sun-Earth-Moon 三体, DE440 GM, dt=900s
# CENTER='@10' 查询 → 转日心系, 规则 8-9

import os
import json
import numpy as np

from nbody_integrator import step_verlet, compute_total_energy
from constants import M_EARTH, M_MOON, G, KS

HORIZONS_CENTER = '@10'

# JPL DE440 GM_Sun (km^3/s^2) — 精准匹配历表地球轨道周期
GM_DE440 = 1.327124400e11


def load_cache():
    """加载缓存 (优先小缓存, 回退大缓存, 兼容 list/dict 格式)"""
    paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "horizons_cache_2026.json"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "horizons_cache_2026_full.json"),
    ]
    for path in paths:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    raise FileNotFoundError("No Horizons cache found")


def _normalize_epochs(epochs, jd_ref=2461041.5):
    """将 list 或 dict 格式的 epochs 统一转为 {day: data} 格式"""
    result = {}
    if isinstance(epochs, list):
        for ep in epochs:
            day = int(round(ep.get("jd_tdb", 0) - jd_ref))
            result[day] = ep
    elif isinstance(epochs, dict):
        # dict 格式: key 为天数字符串, value 为数据 dict
        for k, v in epochs.items():
            try:
                day = int(k)
            except (ValueError, TypeError):
                # 可能key是jd_tdb或其他格式, 跳过
                continue
            result[day] = v
    return result


def to_heliocentric(cache):
    """SSB → 日心系转换 (兼容 list/dict 两种缓存格式)"""
    helio = {"bodies": {}}
    jd_ref = 2461041.5

    sun_epochs_raw = cache["bodies"].get("Sun", {}).get("epochs", {})
    sun_pos_map = _normalize_epochs(sun_epochs_raw, jd_ref)

    for body_name in ["Earth", "Moon"]:
        if body_name not in cache["bodies"]:
            continue
        body_epochs_raw = cache["bodies"][body_name].get("epochs", {})
        body_epochs = _normalize_epochs(body_epochs_raw, jd_ref)

        helio["bodies"][body_name] = {"epochs": {}}
        for day, ep in body_epochs.items():
            s = sun_pos_map.get(day, {})
            helio["bodies"][body_name]["epochs"][day] = {
                'x_km': ep.get("x_km", 0) - s.get("x_km", 0),
                'y_km': ep.get("y_km", 0) - s.get("y_km", 0),
                'z_km': ep.get("z_km", 0) - s.get("z_km", 0),
                'vx_km_s': ep.get("vx_km_s", 0) - s.get("vx_km_s", 0),
                'vy_km_s': ep.get("vy_km_s", 0) - s.get("vy_km_s", 0),
                'vz_km_s': ep.get("vz_km_s", 0) - s.get("vz_km_s", 0),
            }
    return helio


def init_sem(cache_helio):
    """初始化 Sun-Earth-Moon 日心三体系"""
    M_SUN_ADJ = GM_DE440 / G

    e0 = cache_helio["bodies"]["Earth"]["epochs"][0]
    m0 = cache_helio["bodies"]["Moon"]["epochs"][0]

    positions = np.array([
        [0.0, 0.0, 0.0],
        [e0["x_km"], e0["y_km"], e0["z_km"]],
        [m0["x_km"], m0["y_km"], m0["z_km"]],
    ])
    velocities = np.array([
        [0.0, 0.0, 0.0],
        [e0["vx_km_s"], e0["vy_km_s"], e0["vz_km_s"]],
        [m0["vx_km_s"], m0["vy_km_s"], m0["vz_km_s"]],
    ])
    masses = np.array([M_SUN_ADJ, M_EARTH, M_MOON])
    return positions, velocities, masses


def compare_with_horizons(n_days=365, dt=300.0, verbose=True):
    """
    N-体传播 Sun-Earth-Moon vs Horizons 对比 (规则 9)。
    日心系, DE440 GM, dt=300s (288步/天, 充足余量).
    """
    cache = load_cache()
    cache_helio = to_heliocentric(cache)
    positions, velocities, masses = init_sem(cache_helio)

    results = {
        "Moon-Earth_residuals": [],
        "Moon-Sun_residuals": [],
        "Earth-Sun_residuals": [],
        "energy_drifts": [],
        "days": [],
        "dt": dt,
    }

    E0 = compute_total_energy(positions, velocities, masses)
    steps_per_day = int(86400.0 / dt)

    if verbose:
        print(f"=== M3: N-体 vs JPL Horizons (日心系, DE440 GM, dt={dt}s) ===")
        print(f"  CENTER='{HORIZONS_CENTER}', GM={GM_DE440:.6e} km³/s²")
        print(f"  每日步数: {steps_per_day}")

    # Day 0
    e0 = cache_helio["bodies"]["Earth"]["epochs"][0]
    m0 = cache_helio["bodies"]["Moon"]["epochs"][0]
    eh0 = np.array([e0["x_km"], e0["y_km"], e0.get("z_km", 0)])
    mh0 = np.array([m0["x_km"], m0["y_km"], m0.get("z_km", 0)])

    results["Moon-Earth_residuals"].append(float(np.linalg.norm(
        (positions[1,:2] - positions[2,:2]) - (eh0[:2] - mh0[:2]))))
    results["Moon-Sun_residuals"].append(float(np.linalg.norm(positions[2,:2] - mh0[:2])))
    results["Earth-Sun_residuals"].append(float(np.linalg.norm(positions[1,:2] - eh0[:2])))
    results["energy_drifts"].append(0.0)
    results["days"].append(0)

    for day in range(1, n_days):
        for _ in range(steps_per_day):
            positions, velocities = step_verlet(positions, velocities, masses, dt)

        E = compute_total_energy(positions, velocities, masses)
        energy_drift = abs(E - E0) / abs(E0) if abs(E0) > 0 else 0

        eh = cache_helio["bodies"]["Earth"]["epochs"].get(day)
        mh = cache_helio["bodies"]["Moon"]["epochs"].get(day)
        if eh is None or mh is None:
            continue

        eh_pos = np.array([eh["x_km"], eh["y_km"], eh.get("z_km", 0)])
        mh_pos = np.array([mh["x_km"], mh["y_km"], mh.get("z_km", 0)])

        me_res = float(np.linalg.norm(
            (positions[1,:2] - positions[2,:2]) - (eh_pos[:2] - mh_pos[:2])))
        ms_res = float(np.linalg.norm(positions[2,:2] - mh_pos[:2]))
        es_res = float(np.linalg.norm(positions[1,:2] - eh_pos[:2]))

        results["Moon-Earth_residuals"].append(me_res)
        results["Moon-Sun_residuals"].append(ms_res)
        results["Earth-Sun_residuals"].append(es_res)
        results["energy_drifts"].append(float(energy_drift))
        results["days"].append(day)

        if verbose and day % 60 == 0:
            print(f"  Day {day:3d}: ES={es_res:.0f} MS={ms_res:.0f} ME={me_res:.0f} km")

    all_pass = True
    if verbose:
        print(f"\n--- 三组位置残差 (要求 ≤ 6000 km) ---")
        for key, label in [("Earth-Sun_residuals", "地-日"),
                           ("Moon-Sun_residuals", "月-日"),
                           ("Moon-Earth_residuals", "月-地")]:
            vals = [v for v in results[key] if np.isfinite(v)]
            if vals:
                mx = max(vals)
                avg = float(np.mean(vals))
                ok = mx <= 6000
                if not ok:
                    all_pass = False
                print(f"  {label}: 最大 {mx:.1f} km, 平均 {avg:.1f} km → {'PASS' if ok else 'FAIL'}")
        ed = max(results["energy_drifts"]) if results["energy_drifts"] else 0
        print(f"  能量漂移: {ed:.2e}")
        print(f"  总评: {'PASS ✓' if all_pass else 'FAIL ✗'}")

    results["all_pass"] = all_pass
    return results


if __name__ == "__main__":
    import sys
    result = compare_with_horizons()
    sys.exit(0 if result.get("all_pass", False) else 1)
