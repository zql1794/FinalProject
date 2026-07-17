# patched_conic.py — M1: 拼接圆锥曲线法 (参考钱学森《星际航行概论》第5-6章)
# 输入近日距 rp、地球轨道半径 r1、日心引力常数 Ks
# 输出椭圆轨道根数与速度增量

import math

from constants import R1, KS, V2


def solve(rp, r1=None, Ks=None):
    """
    步骤一至步骤六：从近日距 rp 计算椭圆轨道根数和速度增量。

    参数:
        rp : 近日点距离 (km)
        r1 : 地球轨道半径 (km)，默认取 constants.R1
        Ks : 太阳引力常数 (km^3/s^2)，默认取 constants.KS

    返回:
        dict 包含 a, e, p, v1, dv, v_launch, T, dt
    """
    if r1 is None:
        r1 = R1
    if Ks is None:
        Ks = KS

    # 步骤三：轨道参数 (式 a, e, p)
    a = (r1 + rp) / 2.0                              # 半长轴
    e = (r1 - rp) / (r1 + rp)                         # 偏心率
    p = 2.0 * r1 * rp / (r1 + rp)                     # 半通径

    # 步骤四：出发日心速度与速度增量 (式 v1, deltaV)
    v1 = math.sqrt(Ks * (2.0 / r1 - 1.0 / a))        # 出发时日心速度
    ve = math.sqrt(Ks / r1)                           # 地球公转速度
    dv = v1 - ve                                      # 日心速度增量 (负值=减速)

    # 步骤五：地面发射速度 (式 v_launch)
    v_launch = math.sqrt(V2**2 + abs(dv)**2)

    # 步骤六：轨道周期与飞行时间
    T = 2.0 * math.pi * math.sqrt(a**3 / Ks)          # 轨道周期 (s)
    dt = T / 2.0                                      # 单程飞行时间 (半周期, s)

    return {
        "a": a,
        "e": e,
        "p": p,
        "v1": v1,
        "dv": dv,
        "v_launch": v_launch,
        "T": T,
        "dt": dt,
    }


def verify(rp_au=0.2, tol=1e-3):
    """
    验证：与钱学森书中 rp = 0.2 AU 算例对比，偏差 ≤ 0.1%。

    参考值 (来自 report.tex):
        v_launch = 16.84 km/s, v1 = 17.21 km/s,
        dv = -12.59 km/s, a = 0.6 AU, e = 0.6667
    """
    from constants import AU

    rp = rp_au * AU
    result = solve(rp)

    # 参考值
    ref = {
        "v_launch": 16.84,
        "v1": 17.21,
        "dv": -12.59,
        "a": 0.6 * AU,
        "e": 0.6667,
    }

    print(f"=== 拼接圆锥曲线验证 (rp = {rp_au} AU) ===")
    all_pass = True
    for key, ref_val in ref.items():
        calc_val = result[key]
        rel_err = abs(calc_val - ref_val) / abs(ref_val)
        status = "PASS" if rel_err < tol else "FAIL"
        if rel_err >= tol:
            all_pass = False
        print(f"  {key:12s}: 计算 = {calc_val:12.4f},  参考 = {ref_val:12.4f},  相对误差 = {rel_err:8.2e}  [{status}]")

    print()
    if all_pass:
        print("所有验证项通过 (偏差 ≤ 0.1%)")
    else:
        print("部分验证项未通过")

    return all_pass


if __name__ == "__main__":
    verify()
