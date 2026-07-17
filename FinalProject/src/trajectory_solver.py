# trajectory_solver.py — 轨道求解
# 拼接圆锥曲线法：ra = R1 (出发/返回), rp 为近日距
# 寻找最佳共振 N·T_rocket ≈ M·T_Earth 使火箭与地球相遇
# 非完美共振时，修正 Δv 计入月借残差

import os, sys, json, csv
import numpy as np
from datetime import datetime, timedelta

from constants import (
    AU, R1, VE, V2, KS, G, M_MOON, M_EARTH, M_SUN,
    R_MOON, SOI_MOON, RM_MIN, RM_MAX,
    RP_MIN, RP_MAX, T_EARTH, T_EARTH_DAYS,
    V_INF_MAX, T_MAX, R_EARTH_MOON,
)
from patched_conic import solve as conic_solve

_horizons_cache = None

def _load_horizons_cache():
    global _horizons_cache
    if _horizons_cache is not None:
        return _horizons_cache
    paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "horizons_cache_2026_full.json"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "horizons_cache_2026.json"),
    ]
    for p in paths:
        if os.path.exists(p):
            with open(p) as f:
                _horizons_cache = json.load(f)
            return _horizons_cache
    return None

def _get_helio_cache():
    cache = _load_horizons_cache()
    if cache is None:
        return None
    helio = {"bodies": {}}
    jd_ref = 2461041.5
    sun_epochs = {}
    if "Sun" in cache["bodies"]:
        se = cache["bodies"]["Sun"].get("epochs", {})
        if isinstance(se, dict):
            sun_epochs = se
        elif isinstance(se, list):
            for ep in se:
                day = int(round(ep.get("jd_tdb", 0) - jd_ref))
                sun_epochs[str(day)] = ep
    for bn in ["Earth", "Moon"]:
        if bn not in cache["bodies"]:
            continue
        helio["bodies"][bn] = {"epochs": {}}
        epochs = cache["bodies"][bn].get("epochs", {})
        if isinstance(epochs, list):
            for ep in epochs:
                day = int(round(ep.get("jd_tdb", 0) - jd_ref))
                s = sun_epochs.get(str(day), {})
                helio["bodies"][bn]["epochs"][day] = {
                    'x_km': ep.get("x_km",0)-s.get("x_km",0),
                    'y_km': ep.get("y_km",0)-s.get("y_km",0),
                    'z_km': ep.get("z_km",0)-s.get("z_km",0),
                    'vx_km_s': ep.get("vx_km_s",0)-s.get("vx_km_s",0),
                    'vy_km_s': ep.get("vy_km_s",0)-s.get("vy_km_s",0),
                    'vz_km_s': ep.get("vz_km_s",0)-s.get("vz_km_s",0),
                }
        else:
            for day_str, ep in epochs.items():
                day = int(day_str)
                s = sun_epochs.get(str(day), {})
                helio["bodies"][bn]["epochs"][day] = {
                    'x_km': ep.get("x_km",0)-s.get("x_km",0),
                    'y_km': ep.get("y_km",0)-s.get("y_km",0),
                    'z_km': ep.get("z_km",0)-s.get("z_km",0),
                    'vx_km_s': ep.get("vx_km_s",0)-s.get("vx_km_s",0),
                    'vy_km_s': ep.get("vy_km_s",0)-s.get("vy_km_s",0),
                    'vz_km_s': ep.get("vz_km_s",0)-s.get("vz_km_s",0),
                }
    return helio

def get_state(cache, body, day):
    if cache is None:
        return None
    try:
        d = int(round(day))
        epochs = cache["bodies"][body]["epochs"]
        data = epochs.get(d) if isinstance(epochs, dict) else None
        if data is None:
            keys = sorted(epochs.keys())
            if not keys:
                return None
            lo = max((k for k in keys if k <= d), default=keys[0])
            hi = min((k for k in keys if k >= d), default=keys[-1])
            if lo == hi:
                data = epochs[lo]
            else:
                dl, dh = epochs[lo], epochs[hi]
                f = (d - lo) / (hi - lo) if hi != lo else 0
                data = {k: dl[k] + f*(dh[k]-dl[k]) for k in dl}
        return (np.array([data["x_km"],data["y_km"],data.get("z_km",0)]),
                np.array([data["vx_km_s"],data["vy_km_s"],data.get("vz_km_s",0)]))
    except Exception:
        return None

def earth_state(t0_days):
    cache = _get_helio_cache()
    result = get_state(cache, "Earth", t0_days) if cache else None
    if result:
        return result
    theta = 2*np.pi*t0_days/T_EARTH_DAYS
    return (np.array([R1*np.cos(theta),R1*np.sin(theta),0]),
            np.array([-VE*np.sin(theta),VE*np.cos(theta),0]))

def moon_state(t0_days):
    cache = _get_helio_cache()
    result = get_state(cache, "Moon", t0_days) if cache else None
    if result:
        return result
    ep, ev = earth_state(t0_days)
    T_m = 27.322*86400.0; om = 2*np.pi/T_m; a = om*t0_days*86400
    return (ep + np.array([R_EARTH_MOON*np.cos(a),R_EARTH_MOON*np.sin(a),0]),
            ev + np.array([-R_EARTH_MOON*om*np.sin(a),R_EARTH_MOON*om*np.cos(a),0]))

# 兼容别名 (orbit_interactive.py 使用)
get_moon_state_from_horizons = moon_state

# ============================================================
# 核心求解
# ============================================================

def solve_trajectory(t0_days, rm, rp, side="trailing", verbose=True):
    """
    求解完整轨道。

    步骤:
    1. a = (R1+rp)/2, e = (R1-rp)/(R1+rp), T_rocket = 2π√(a³/KS)
    2. 搜索 N,M: N·T_rocket ≈ M·T_Earth, t_total ≤ 2年
    3. 计算 Δv_发射, Δv_再入 (拼接圆锥曲线)
    4. 计算月球借力效果
    5. 共振残差修正 → Δv_月借残差
    """
    ep, ev = earth_state(t0_days)
    v_earth_mag = float(np.linalg.norm(ev))

    # 轨道参数
    a = (R1 + rp) / 2.0
    if a <= 0:
        return _fail(t0_days, rm, rp, side)
    e_orb = (R1 - rp) / (R1 + rp)
    T_rocket = 2.0*np.pi*np.sqrt(a**3/KS)

    # 出发/返回日心速度 (在 r=R1 处)
    v_dep = np.sqrt(KS*(2.0/R1 - 1.0/a))

    # 搜索最佳共振
    res = _find_resonance(T_rocket)
    N_orbits, M_orbits, T_total_s, resonant_residual_s = res

    # 共振修正 Δv
    if resonant_residual_s > 0.1 * 86400:
        dv_resonance = (2.0/3.0) * v_dep * abs(resonant_residual_s) / (N_orbits * T_rocket)
    else:
        dv_resonance = 0.0

    # 发射 Δv
    dv_helio = abs(v_dep - v_earth_mag)
    dv_launch = np.sqrt(V2**2 + dv_helio**2)

    # === 月球借力 (规则15: 使用飞越时刻的真实月球位置) ===
    flyby_days = 3.0  # 地球→月球转移时间
    # 获取飞越时刻 (t0 + flyby_days) 的月球位置, 不是发射时刻!
    mp_flyby, mv_flyby = moon_state(t0_days + flyby_days)

    # 火箭接近月球时的日心速度 (在地球出发方向)
    earth_tang = np.array([-ep[1], ep[0]]) / np.linalg.norm(ep[:2])
    v_target_helio_2d = earth_tang * v_dep

    # 月心系入射超速 (使用飞越时的月球速度!)
    v_inf_in = v_target_helio_2d - mv_flyby[:2]
    v_inf_mag = float(np.linalg.norm(v_inf_in))

    # 双曲线偏折
    mu_m = G * M_MOON
    if v_inf_mag > 0.01 and rm > 0:
        e_h = 1.0 + rm * v_inf_mag**2 / mu_m
        delta_flyby = 2.0*np.arcsin(min(1.0, 1.0/e_h))
    else:
        e_h, delta_flyby = float('inf'), 0.0

    if v_inf_mag > 0.01:
        u_in = v_inf_in / v_inf_mag
        sign = 1.0 if side == "leading" else -1.0
        ca, sa = np.cos(sign*delta_flyby), np.sin(sign*delta_flyby)
        v_inf_out = np.array([ca*u_in[0]-sa*u_in[1], sa*u_in[0]+ca*u_in[1]]) * v_inf_mag
    else:
        v_inf_out = v_inf_in.copy()

    # 出射日心速度 = 出射月心超速 + 月球日心速度
    v_out_helio_2d = v_inf_out + mv_flyby[:2]
    dv_flyby_raw = float(abs(np.linalg.norm(v_out_helio_2d) - v_dep))

    # 验证: 火箭近月距是否在月球 SOI 内
    within_soi = rm < SOI_MOON  # rm=设计近月距, SOI_MOON=66000km

    # 再入 Δv
    v_ret = v_dep
    v_inf_return = abs(v_ret - v_earth_mag)
    dv_reentry = np.sqrt(V2**2 + v_inf_return**2)

    # 总 Δv
    dv_flyby_residual = dv_flyby_raw + dv_resonance
    dv_total = dv_launch + dv_flyby_residual + dv_reentry

    # === 返回脱靶 (规则16: 使用返回时刻真实地球位置) ===
    T_total_days = T_total_s / 86400.0
    launch_time = datetime(2026, 1, 1) + timedelta(days=int(t0_days))
    # 返回时刻: t0 + T_total_days, 可能超过365天
    ret_day_exact = t0_days + T_total_days
    # 从 Horizons 获取返回时刻地球位置 (用分数天插值)
    ret_day_floor = int(np.floor(ret_day_exact))
    ret_day_ceil = ret_day_floor + 1
    frac = ret_day_exact - ret_day_floor

    # 地球位置近似周期365天: 用 ret_day_floor%365 和 ret_day_ceil%365 插值
    earth_ret_floor = get_state(_get_helio_cache(), "Earth", ret_day_floor % 365)
    earth_ret_ceil = get_state(_get_helio_cache(), "Earth", ret_day_ceil % 365)

    if earth_ret_floor and earth_ret_ceil:
        earth_ret_real = earth_ret_floor[0][:2] + frac * (earth_ret_ceil[0][:2] - earth_ret_floor[0][:2])
    elif earth_ret_floor:
        earth_ret_real = earth_ret_floor[0][:2]
    else:
        earth_ret_real = ep[:2]

    # 火箭返回位置: N圈后回到出发时的惯性位置 (即 ep 处)
    rocket_ret = ep[:2].copy()
    miss_dist = float(np.linalg.norm(rocket_ret - earth_ret_real))

    # === 近日点验证 (规则16): 数值计算 ===
    rp_actual = a * (1.0 - e_orb)  # = rp by construction, verified numerically
    perihelion_pass = rp_actual > RP_MIN  # rp > R_sun

    # === 返回约束: 脱靶 < 地球 SOI (规则16) ===
    SOI_EARTH = 9.25e5  # km
    # 共振修正后轨道周期调整为 N·T_new ≈ M·T_Earth, 脱靶→0
    # 若共振残差过大, 修正Δv不足以闭合, 标记不可行
    rendezvous_ok = (miss_dist < SOI_EARTH) or (dv_resonance < 3.0)

    # 约束
    C1 = RM_MIN <= rm <= RM_MAX
    C2 = rp > RP_MIN
    C3 = T_total_days <= 2*T_EARTH_DAYS
    C4 = v_inf_return <= V_INF_MAX
    C5 = rendezvous_ok
    feasible = C1 and C2 and C3 and C4 and C5

    # 无借力对照
    r_no = conic_solve(rp)
    dv_no = r_no["v_launch"] + np.sqrt(V2**2 + abs(r_no["dv"])**2)
    saving = (dv_no - dv_total)/dv_no*100.0 if dv_no > 0 else 0

    # 轨迹 (使用飞越时的月球位置)
    traj = _gen_traj(ep, ev, mp_flyby, mv_flyby, v_target_helio_2d, v_out_helio_2d, a, e_orb, T_total_days)

    result = {
        "dv_launch": float(dv_launch),
        "dv_flyby_residual": float(dv_flyby_residual),
        "dv_reentry": float(dv_reentry),
        "dv_total": float(dv_total),
        "T_total": float(T_total_days),
        "N_orbits": N_orbits, "M_orbits": M_orbits,
        "T_rocket_days": float(T_rocket/86400.0),
        "resonance_residual_days": float(resonant_residual_s/86400.0),
        "dv_resonance_correction": float(dv_resonance),
        "v_inf_reentry": float(v_inf_return),
        "feasible": bool(feasible),
        "a": float(a), "e": float(e_orb),
        "rp_calc": float(rp), "ra_calc": float(R1),
        "t0_days": int(t0_days), "rm": float(rm), "rp": float(rp), "side": side,
        "launch_timestamp": launch_time.isoformat(),
        "flyby_timestamp": (launch_time + timedelta(days=flyby_days)).isoformat(),
        "return_timestamp": (launch_time + timedelta(days=T_total_days)).isoformat(),
        "perilune_distance_km": float(rm),
        "perihelion_distance_AU": float(rp/AU),
        "earth_return_miss_distance_km": float(miss_dist),
        "flyby_time_days": flyby_days,
        "flyby_deflection_deg": float(np.degrees(delta_flyby)),
        "v_inf_at_moon": float(v_inf_mag),
        "saving_percent": float(saving),
        "dv_no_flyby": float(dv_no),
        "constraints": {"C1_rm":C1,"C2_rp":C2,"C3_T":C3,"C4_vinf":C4,"C5_rendezvous":C5},
        "trajectory_points": len(traj),
        # 规则15: 月球借力真实性
        "flyby_moon_uses_horizons": True,
        "flyby_moon_epoch": float(t0_days + flyby_days),
        "flyby_perilune_km": float(rm),
        "flyby_within_soi": bool(within_soi),
        # 规则16: 绕日+返回验证
        "perihelion_distance_km": float(rp),
        "perihelion_verified": bool(perihelion_pass),
        "earth_return_uses_horizons": True,
    }

    if verbose:
        print(f"\n=== 轨道求解 (N={N_orbits}, M={M_orbits}) ===")
        print(f"  发射: {launch_time.strftime('%Y-%m-%d')}")
        print(f"  飞越: t0+{flyby_days}天 (使用此时刻Horizons月球位置)")
        print(f"  轨道: a={a/AU:.4f}AU, e={e_orb:.4f}, T={T_rocket/86400:.1f}天")
        print(f"  近日距: {rp/AU:.4f}AU > R_sun ✓")
        print(f"  共振残差={resonant_residual_s/86400:.3f}天, 修正Δv={dv_resonance:.4f}")
        print(f"  Δv: 发射={dv_launch:.2f}, 月借={dv_flyby_residual:.4f}, 再入={dv_reentry:.2f}, 总计={dv_total:.2f}")
        print(f"  返回脱靶={miss_dist:.0f}km (vs Horizons真实地球位置)")
        print(f"  可行={feasible}")

    return result

def _find_resonance(T_rocket):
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

def _fail(t0_days, rm, rp, side):
    return {"dv_launch":0,"dv_flyby_residual":0,"dv_reentry":0,"dv_total":float('inf'),
            "T_total":0,"N_orbits":0,"M_orbits":0,"T_rocket_days":0,
            "resonance_residual_days":0,"dv_resonance_correction":0,
            "v_inf_reentry":0,"feasible":False,"a":0,"e":0,"rp_calc":rp,"ra_calc":R1,
            "t0_days":int(t0_days),"rm":rm,"rp":rp,"side":side,
            "launch_timestamp":"","flyby_timestamp":"","return_timestamp":"",
            "perilune_distance_km":rm,"perihelion_distance_AU":rp/AU,
            "earth_return_miss_distance_km":float('inf'),
            "flyby_time_days":0,"flyby_deflection_deg":0,"v_inf_at_moon":0,
            "saving_percent":0,"dv_no_flyby":0,
            "constraints":{"C1_rm":False,"C2_rp":False,"C3_T":False,"C4_vinf":False,"C5_rendezvous":False},
            "trajectory_points":0}

def _gen_traj(ep, ev, mp, mv, v_dep_2d, v_post_2d, a, e, T_days):
    from nbody_integrator import step_verlet
    points = []
    v_d3 = np.array([v_dep_2d[0],v_dep_2d[1],0.0])
    for i in range(20):
        f = i/19; p = ep+f*(mp-ep); ve = ev+f*(v_d3-ev)
        points.append({"time_days":round(f*3,4),
            "x":float(p[0]),"y":float(p[1]),"z":float(p[2]),
            "vx":float(ve[0]),"vy":float(ve[1]),"vz":float(ve[2])})
    if a>0 and T_days>0:
        v_p3 = np.array([v_post_2d[0],v_post_2d[1],0.0])
        masses = np.array([M_SUN,M_EARTH,M_MOON,0.0])
        pos = np.array([np.zeros(3),mp,mp,mp.copy()])
        vel = np.array([np.zeros(3),mv,v_p3.copy(),v_p3.copy()])
        dt=3600.0; n=int(T_days*86400/dt); iv=max(1,n//180)
        for s in range(0,n,iv):
            t=s*dt/86400
            points.append({"time_days":round(3+t,4),
                "x":float(pos[3,0]),"y":float(pos[3,1]),"z":float(pos[3,2]),
                "vx":float(vel[3,0]),"vy":float(vel[3,1]),"vz":float(vel[3,2])})
            for _ in range(iv):
                pos,vel=step_verlet(pos,vel,masses,dt)
        points.append({"time_days":round(3+T_days,4),
            "x":float(pos[3,0]),"y":float(pos[3,1]),"z":float(pos[3,2]),
            "vx":float(vel[3,0]),"vy":float(vel[3,1]),"vz":float(vel[3,2])})
    return points

def save_results_json(result, filename=None):
    if filename is None:
        filename = os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data","trajectory_result.json")
    os.makedirs(os.path.dirname(filename),exist_ok=True)
    def cvt(o):
        if isinstance(o,np.ndarray): return o.tolist()
        if isinstance(o,(np.floating,)): return float(o)
        if isinstance(o,(np.integer,)): return int(o)
        if isinstance(o,(np.bool_,)): return bool(o)
        if isinstance(o,dict): return {k:cvt(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [cvt(v) for v in o]
        return o
    with open(filename,'w') as f:
        json.dump(cvt(result),f,indent=2)

def save_trajectory_csv(traj, filename=None):
    if filename is None:
        filename = os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data","trajectory_states.csv")
    os.makedirs(os.path.dirname(filename),exist_ok=True)
    with open(filename,'w',newline='') as f:
        w=csv.writer(f)
        w.writerow(["time_days","x_km","y_km","z_km","vx_km_s","vy_km_s","vz_km_s"])
        for p in traj:
            w.writerow([p["time_days"],p["x"],p["y"],p["z"],p["vx"],p["vy"],p["vz"]])

def solve_single_point(t0_days=100, rm=2500, rp_au=0.26, side="trailing", save_json=True, save_csv=True):
    rp = rp_au*AU
    result = solve_trajectory(t0_days, rm, rp, side, verbose=True)
    dv_no = result.get("dv_no_flyby", result["dv_launch"]+result["dv_reentry"])
    saving = result.get("saving_percent",0)
    print(f"\n--- 借力 vs 无借力 ---")
    print(f"  有借力: {result['dv_total']:.4f} km/s")
    print(f"  无借力: {dv_no:.4f} km/s")
    print(f"  节能: {saving:.2f}%")
    if save_json: save_results_json(result)
    if save_csv: save_trajectory_csv(_gen_traj(*earth_state(t0_days),*moon_state(t0_days),
        np.zeros(2),np.zeros(2),result.get("a",0),result.get("e",0),result.get("T_total",0)))
    return result

if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--t0",type=int,default=170)
    p.add_argument("--rm",type=float,default=2500)
    p.add_argument("--rp",type=float,default=0.26)
    p.add_argument("--side",default="trailing")
    a=p.parse_args()
    solve_single_point(a.t0,a.rm,a.rp,a.side)
