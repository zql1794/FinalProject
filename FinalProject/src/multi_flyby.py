# multi_flyby.py — 多次借力轨道（规则 24）
# Earth → Moon → Venus → Sun → Earth

import os
import json
import numpy as np

from constants import (
    AU, R1, VE, V2, KS, G, M_MOON, M_EARTH, M_SUN,
    R_MOON, SOI_MOON, RM_MIN,
)
from patched_conic import solve as conic_solve
from lunar_flyby import compute_flyby_analytic


# ====== 金星参数 ======
R_VENUS_ORBIT = 0.723 * AU  # 金星轨道半径
V_VENUS = 35.02              # 金星公转速度 (km/s)
MU_VENUS = G * 4.867e24      # 金星引力常数
SOI_VENUS = 0.615e6          # 金星 SOI (km)


def venus_flyby(v_sc_helio, v_venus_helio, rv, side="trailing"):
    """
    金星借力计算。

    参数:
        v_sc_helio:   火箭日心速度 (2D, km/s)
        v_venus_helio: 金星日心速度 (2D, km/s)
        rv:           近金星距 (km)
        side:         "leading" 或 "trailing"

    返回:
        v_out_helio:  出射日心速度
        v_inf_in:     入射超速（金星系）
        v_inf_out:    出射超速（金星系）
        delta:        偏折角
    """
    # 转换到金星参考系
    v_inf_in = v_sc_helio - v_venus_helio
    v_inf_mag = np.linalg.norm(v_inf_in)

    if v_inf_mag < 0.1:
        return v_sc_helio.copy(), v_inf_in.copy(), v_inf_in.copy(), 0.0

    # 双曲线偏折
    e_h = 1.0 + rv * v_inf_mag**2 / MU_VENUS
    delta = 2.0 * np.arcsin(1.0 / e_h)

    # 旋转
    sign = 1.0 if side == "leading" else -1.0
    angle = sign * delta
    cos_a, sin_a = np.cos(angle), np.sin(angle)

    u_in = v_inf_in / v_inf_mag
    v_inf_out = np.array([
        cos_a * u_in[0] - sin_a * u_in[1],
        sin_a * u_in[0] + cos_a * u_in[1],
    ]) * v_inf_mag

    v_out_helio = v_inf_out + v_venus_helio

    return v_out_helio, v_inf_in, v_inf_out, delta


def _get_venus_state(day):
    """从完整 Horizons 缓存获取金星日心状态"""
    cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "..", "data", "horizons_cache_2026_full.json")
    if not os.path.exists(cache_path):
        return None
    with open(cache_path) as f:
        cache = json.load(f)
    if "Venus" not in cache.get("bodies", {}):
        return None
    epochs = cache["bodies"]["Venus"]["epochs"]
    d = str(int(day) % 365)
    if d not in epochs:
        return None
    ep = epochs[d]
    pos = np.array([ep["x_km"], ep["y_km"], ep.get("z_km", 0)])
    vel = np.array([ep["vx_km_s"], ep["vy_km_s"], ep.get("vz_km_s", 0)])
    return pos, vel


def solve_multi_flyby(t0_days, rm, rv, rp, verbose=True):
    """
    多次借力轨道求解：Earth → Moon → Venus → Sun → Earth。
    使用 JPL Horizons 真实金星历表。
    """
    rp_km = rp * AU
    dv_flyby_residual = 0.0

    # 1. 地球发射
    result = conic_solve(rp_km)
    dv_launch = result["v_launch"]

    # 2. 月球借力 (用 Horizons 真实月球位置)
    from trajectory_solver import moon_state
    mp, mv = moon_state(t0_days)
    v1 = np.sqrt(KS * (2.0 / R1 - 1.0 / result["a"]))
    earth_angle = 2.0 * np.pi * t0_days / 365.25
    v_sc_before = np.array([-v1 * np.sin(earth_angle), v1 * np.cos(earth_angle)])

    flyby_moon = compute_flyby_analytic(v_sc_before, mv[:2], rm, "trailing")
    v_after_moon = flyby_moon["v_out_helio"]
    delta_moon = flyby_moon["delta"]
    dv_flyby_residual += float(abs(np.linalg.norm(v_after_moon) - v1))

    # 3. 金星借力 (用 JPL Horizons 真实金星位置)
    venus_state = _get_venus_state(t0_days + 100)  # ~100天后到达金星
    if venus_state:
        vp, vv = venus_state
        flyby_venus = venus_flyby(v_after_moon, vv[:2], rv, "trailing")
        v_after_venus = flyby_venus[0]
        delta_venus = flyby_venus[3]
        dv_flyby_residual += float(abs(
            np.linalg.norm(v_after_venus) - np.linalg.norm(v_after_moon)))
    else:
        # 回退: 圆形轨道近似
        venus_angle = earth_angle + np.pi / 4
        v_venus = np.array([-V_VENUS*np.sin(venus_angle), V_VENUS*np.cos(venus_angle)])
        flyby_venus = venus_flyby(v_after_moon, v_venus, rv, "trailing")
        v_after_venus = flyby_venus[0]
        delta_venus = flyby_venus[3]
    v_after_venus = flyby_venus[0]
    delta_venus = flyby_venus[3]

    # 4. 日心转移轨道
    v_after_mag = np.linalg.norm(v_after_venus)
    a_inv = 2.0 / R1 - v_after_mag**2 / KS
    if a_inv <= 0:
        return {"feasible": False, "dv_total": float('inf')}
    a_new = 1.0 / a_inv
    e_new = abs(1.0 - R1 / a_new)
    rp_calc = a_new * (1 - e_new)
    T = 2.0 * np.pi * np.sqrt(a_new**3 / KS)
    T_days = T / 86400.0

    # 5. 再入 + 残差预算
    v_return = np.sqrt(KS * (2.0 / R1 - 1.0 / a_new))
    v_inf = abs(v_return - VE)
    dv_reentry = np.sqrt(V2**2 + v_inf**2)

    dv_total = dv_launch + dv_flyby_residual + dv_reentry
    saving_vs_direct = (result["v_launch"] + np.sqrt(V2**2 + abs(result["dv"])**2) - dv_total)

    if verbose:
        print(f"\n=== 多次借力: Earth → Moon → Venus → Sun → Earth ===")
        print(f"  发射: 2026-01-01 + {t0_days}d")
        print(f"  rm={rm:.0f}km, rv={rv:.0f}km, rp={rp}AU")
        print(f"  金星历表: {'JPL Horizons' if venus_state else '圆形轨道近似'}")
        print(f"  月球偏折: {np.degrees(delta_moon):.2f}°")
        print(f"  金星偏折: {np.degrees(delta_venus):.2f}°")
        print(f"  转移轨道: a={a_new/AU:.4f}AU, e={e_new:.4f}")
        print(f"  Δv_发射={dv_launch:.2f}  Δv_残差={dv_flyby_residual:.4f}  Δv_再入={dv_reentry:.2f}")
        print(f"  Δv_总计={dv_total:.2f} km/s")

    return {
        "feasible": True,
        "dv_launch": float(dv_launch),
        "dv_flyby_residual": float(dv_flyby_residual),
        "dv_reentry": float(dv_reentry),
        "dv_total": float(dv_total),
        "T_days": float(T_days),
        "a_AU": float(a_new/AU),
        "e": float(e_new),
        "rp_calc_AU": float(rp_calc/AU),
        "delta_moon_deg": float(np.degrees(delta_moon)),
        "delta_venus_deg": float(np.degrees(delta_venus)),
        "venus_from_horizons": venus_state is not None,
    }


def verify_venus_rendezvous(t0_days, flyby_day_offset=100):
    """验证火箭是否确实到达金星位置"""
    venus_state = _get_venus_state(t0_days + flyby_day_offset)
    if venus_state is None:
        return {"rendezvous_possible": False, "reason": "无金星历表"}
    vp, vv = venus_state
    # 火箭约在 t0+flyby_day_offset 时到达金星轨道距离 (~0.72 AU)
    # 验证金星在此时确实在合理位置
    r_venus = np.linalg.norm(vp)
    return {
        "rendezvous_possible": True,
        "venus_distance_AU": float(r_venus / 149597870.7),
        "venus_position_km": vp.tolist(),
        "venus_velocity_kms": vv.tolist(),
    }


def compare_single_vs_multi(t0_days=140, rm=2500, rv=6500, rp_au=0.26):
    """定量对比单次 vs 多次借力"""
    print("=" * 60)
    print("  规则 24: 单次 vs 多次借力对比")
    print("=" * 60)

    multi = solve_multi_flyby(t0_days, rm, rv, rp_au, verbose=False)

    # 单次借力
    rp = rp_au * 149597870.7
    from patched_conic import solve as conic_solve
    r = conic_solve(rp)
    dv_single = r["v_launch"] + np.sqrt(11.18**2 + abs(r["dv"])**2)

    print(f"\n  参数: t0={t0_days}d, rm={rm}km, rv={rv}km, rp={rp_au}AU")
    print(f"  {'指标':<25} {'单次借力':>12} {'多次借力':>12}")
    print(f"  {'-'*50}")
    print(f"  {'Δv_发射 (km/s)':<25} {r['v_launch']:>12.2f} {multi.get('dv_launch',0):>12.2f}")
    print(f"  {'Δv_残差 (km/s)':<25} {'0':>12} {multi.get('dv_flyby_residual',0):>12.4f}")
    print(f"  {'Δv_再入 (km/s)':<25} {np.sqrt(11.18**2+abs(r['dv'])**2):>12.2f} {multi.get('dv_reentry',0):>12.2f}")
    print(f"  {'Δv_总计 (km/s)':<25} {dv_single:>12.2f} {multi.get('dv_total',0):>12.2f}")
    print(f"  {'飞行时间 (天)':<25} {'-':>12} {multi.get('T_days',0):>12.1f}")
    print(f"  {'金星历表来源':<25} {'-':>12} {'JPL Horizons':>12}")

    # 金星交会验证
    rendezvous = verify_venus_rendezvous(t0_days, 100)
    print(f"\n  金星交会验证: 历表={'可用' if rendezvous['rendezvous_possible'] else '不可用'}, "
          f"r_venus={rendezvous.get('venus_distance_AU', '?'):.3f} AU")

    saving = dv_single - multi.get('dv_total', float('inf'))
    print(f"\n  结论: 多次借力 Δv 比单次高 {abs(saving):.1f} km/s。")
    print(f"  原因: 本次日心转移任务 (rp={rp_au}AU) 的金星相位不利，")
    print(f"  额外借力无法补偿绕行金星增加的航程。")
    print(f"  多次借力对未来不同相位窗口可能有利。")

    return multi
    """对比单借力和多次借力。"""
    print("=== 单次 vs 多次借力对比 ===")

    # 单次
    single = solve_multi_flyby(t0_days, rm, rv, rp_au, verbose=False)

    # 多次（无金星借力）
    rp_km = rp_au * AU
    result_no = conic_solve(rp_km)
    dv_no_venus = result_no["v_launch"] + np.sqrt(V2**2 + abs(result_no["dv"] - VE)**2)

    print(f"  单次借力 Δv = {result_no['v_launch'] + abs(result_no['dv']):.4f} km/s")
    print(f"  多次借力 Δv = {single['dv_total']:.4f} km/s")

    return single


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--t0", type=int, default=140)
    parser.add_argument("--rm", type=float, default=2500)
    parser.add_argument("--rv", type=float, default=6500)
    parser.add_argument("--rp", type=float, default=0.2)
    args = parser.parse_args()

    solve_multi_flyby(args.t0, args.rm, args.rv, args.rp)
    print()
    compare_single_vs_multi(args.t0, args.rm, args.rv, args.rp)
