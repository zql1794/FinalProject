#!/usr/bin/env python3
"""
main.py — 火箭绕过太阳返回地球的轨道求解
基于钱学森《星际航行概论》第5-6章拼接圆锥曲线法

统一入口：整合 M1-M8 所有模块
"""

import os

# 确保 matplotlib 使用非交互后端
if not os.environ.get("DISPLAY"):
    import matplotlib
    matplotlib.use("Agg")

from patched_conic import solve as conic_solve, verify as verify_patched_conic
from constants import AU


def menu():
    print("=" * 55)
    print("  火箭绕过太阳返回地球的轨道求解")
    print("  基于钱学森《星际航行概论》（2008年版）")
    print("=" * 55)
    print()
    print("  [必做项]")
    print("  1. M1: 拼接圆锥曲线求解（输入 rp，输出轨道根数）")
    print("  2. M1: 拼接圆锥曲线验证（与 rp=0.2 AU 算例对比）")
    print("  3. M2: N-体积分器验证（二体圆轨道基准）")
    print("  4. M3: JPL Horizons 历表对照")
    print()
    print("  [选做加分项]")
    print("  5. M4: 月球借力验证（解析 vs 数值）")
    print("  6. M5: 单点轨道求解（完整轨道 + 三段 Δv）")
    print("  7. M6: 全年发射窗口扫描（365 天）")
    print("  8. M7: 灵敏度与误差分析")
    print("  9. M8: 生成全部可视化图（7 张）")
    print()
    print("  0. 退出")
    print()


def run_m1_solve():
    print("\n--- M1: 拼接圆锥曲线求解 ---")
    try:
        rp_au = float(input("  请输入近日点距离 (AU) [默认 0.2]: ") or "0.2")
    except ValueError:
        rp_au = 0.2

    rp = rp_au * AU
    r = conic_solve(rp)

    print(f"\n  近日点距离 rp = {rp:.2f} km ({rp_au} AU)")
    print(f"  半长轴       a = {r['a']/AU:.4f} AU")
    print(f"  偏心率       e = {r['e']:.6f}")
    print(f"  半通径       p = {r['p']/AU:.4f} AU")
    print(f"  日心速度     v1 = {r['v1']:.4f} km/s")
    print(f"  速度增量    Δv = {r['dv']:.4f} km/s")
    print(f"  地面发射速度  = {r['v_launch']:.4f} km/s")
    print(f"  轨道周期     T = {r['T']/86400:.2f} 天")
    print(f"  飞行时间   Δt = {r['dt']/86400:.2f} 天")


def run_m1_verify():
    print()
    verify_patched_conic()


def run_m2_verify():
    from verify_integrator import verify_two_body_circular
    print()
    verify_two_body_circular(n_steps=5000, dt=1.0/5000)


def run_m3_compare():
    from compare_horizons import compare_with_horizons
    print()
    compare_with_horizons()


def run_m4_flyby():
    from lunar_flyby import verify_flyby
    print()
    verify_flyby()


def run_m5_trajectory():
    from trajectory_solver import solve_single_point
    print()
    try:
        t0 = int(input("  发射日期（距 2026-01-01 天数）[默认 100]: ") or "100")
        rm = float(input("  近月距 rm (km) [默认 2500]: ") or "2500")
        rp_au = float(input("  近日距 rp (AU) [默认 0.2]: ") or "0.2")
    except ValueError:
        t0, rm, rp_au = 100, 2500, 0.2

    solve_single_point(t0_days=t0, rm=rm, rp_au=rp_au)


def run_m6_scan():
    from annual_scan import annual_scan
    print()
    choice = input("  快速扫描（每 30 天）? [y/N]: ").strip().lower()
    if choice == "y":
        from annual_scan import quick_scan
        quick_scan()
    else:
        annual_scan(day_step=5)


def run_m7_sensitivity():
    from sensitivity import run_all_sensitivity
    print()
    run_all_sensitivity()


def run_m8_plots():
    from plot_all import plot_all
    print()
    plot_all()


def main():
    while True:
        menu()
        try:
            choice = input("  请选择 (0-9): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  退出。")
            break

        actions = {
            "1": run_m1_solve,
            "2": run_m1_verify,
            "3": run_m2_verify,
            "4": run_m3_compare,
            "5": run_m4_flyby,
            "6": run_m5_trajectory,
            "7": run_m6_scan,
            "8": run_m7_sensitivity,
            "9": run_m8_plots,
            "0": lambda: print("  退出。"),
        }

        if choice == "0":
            print("  退出。")
            break

        action = actions.get(choice)
        if action:
            action()
        else:
            print("  无效选择。")

        if choice != "0":
            try:
                input("\n  按 Enter 继续...")
            except (EOFError, KeyboardInterrupt):
                break
            print()


if __name__ == "__main__":
    main()
