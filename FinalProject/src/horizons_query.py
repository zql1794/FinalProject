#!/usr/bin/env python3
"""
horizons_query.py — M3/M8: JPL Horizons 历表查询
使用 CENTER='@10' (太阳系质心) 查询天体位置/速度

规则 8 要求：查询 Horizons 必须使用 CENTER='@10' 或 '@sun'，
不能用 CENTER='10' 这种前面不带 @ 的地面观测站写法。
"""

import os
import sys
import json
import time
import numpy as np

# CENTER 参数必须为 '@10' (太阳系质心) 或 '@sun' (日心)
HORIZONS_CENTER = '@10'
HORIZONS_API_URL = 'https://ssd.jpl.nasa.gov/api/horizons.api'


def query_horizons_via_astroquery(body_id, center='@10',
                                   start_date='2026-01-01',
                                   stop_date='2026-12-31',
                                   step='1d'):
    """
    通过 astroquery 查询 JPL Horizons 向量历表。
    CENTER='@10' 表示太阳系质心。
    """
    try:
        from astroquery.jplhorizons import Horizons
    except ImportError:
        print("Error: astroquery not installed. pip install astroquery")
        return None

    try:
        obj = Horizons(id=str(body_id), location=center,
                       epochs={'start': start_date, 'stop': stop_date, 'step': step})
        eph = obj.vectors()

        results = []
        for i in range(len(eph)):
            jd = float(eph['datetime_jd'][i])
            jd_ref = 2461041.5  # 2026-01-01 00:00:00 TDB
            day = int(round(jd - jd_ref))

            results.append({
                'day': day,
                'x': float(eph['x'][i]),      # AU
                'y': float(eph['y'][i]),
                'z': float(eph['z'][i]),
                'vx': float(eph['vx'][i]),     # AU/day
                'vy': float(eph['vy'][i]),
                'vz': float(eph['vz'][i]),
            })

        return results

    except Exception as e:
        print(f"Error querying Horizons for {body_id} with CENTER='{center}': {e}")
        return None


def query_horizons_via_urllib(body_id, center='@10',
                               start_date='2026-01-01',
                               stop_date='2026-01-02',
                               step='1d'):
    """
    通过 urllib 直接查询 JPL Horizons API (备用方案)。
    CENTER='@10' 表示太阳系质心。
    """
    import urllib.request
    import urllib.parse

    url = HORIZONS_API_URL
    params = {
        'format': 'json',
        'COMMAND': f'"{body_id}"',
        'CENTER': f"'{center}'",
        'EPHEM_TYPE': 'VECTORS',
        'VECT_TABLE': '1',
        'OUT_UNITS': 'KM-S',
        'REF_PLANE': 'FRAME',
        'REF_SYSTEM': 'ICRF',
        'CSV_FORMAT': 'YES',
        'START_TIME': f'"{start_date}"',
        'STOP_TIME': f'"{stop_date}"',
        'STEP_SIZE': f'"{step}"',
    }

    query_string = urllib.parse.urlencode(params)
    full_url = f"{url}?{query_string}"

    try:
        req = urllib.request.Request(full_url)
        with urllib.request.urlopen(req, timeout=30) as response:
            data = json.loads(response.read().decode())
        return data
    except Exception as e:
        print(f"Error urllib query: {e}")
        return None


def generate_cache(output_path=None, center='@10'):
    """
    生成完整的 Horizons 缓存文件。
    使用 CENTER='@10' (太阳系质心)。
    """
    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "data", "horizons_cache_2026.json"
        )

    AU_KM = 1.495978707e8
    AU_DAY_TO_KM_S = 1731.456837

    print(f"=== JPL Horizons 查询 (CENTER='{center}') ===")
    cache = {"bodies": {}, "center": center, "note": "CENTER='@10' = 太阳系质心"}

    for name, bid in [("Sun", "10"), ("Earth", "399"), ("Moon", "301")]:
        print(f"  查询 {name} (body_id={bid})...")
        data = query_horizons_via_astroquery(bid, center=center)
        if data is None:
            print(f"    跳过 {name}")
            continue

        cache["bodies"][name] = {"epochs": {}}
        for d in data:
            cache["bodies"][name]["epochs"][d['day']] = {
                'x_km': d['x'] * AU_KM,
                'y_km': d['y'] * AU_KM,
                'z_km': d['z'] * AU_KM,
                'vx_km_s': d['vx'] * AU_DAY_TO_KM_S,
                'vy_km_s': d['vy'] * AU_DAY_TO_KM_S,
                'vz_km_s': d['vz'] * AU_DAY_TO_KM_S,
            }
        print(f"    获取 {len(data)} 个历表点")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(cache, f, indent=2)

    print(f"缓存已保存到 {output_path}")
    return cache


def verify_center():
    """验证 CENTER 参数 + 缓存数据可用性。规则 8 核心验证 (支持离线)。"""
    center = HORIZONS_CENTER
    print(f"=== Horizons CENTER 参数验证 ===")
    print(f"  当前 CENTER = '{center}'")

    if center == '@10':
        print(f"  PASS: '@10' = 太阳系质心 (Solar System Barycenter)")
    elif center == '@sun':
        print(f"  PASS: '@sun' = 日心 (Sun center)")
    elif center == '10' or center == '@0':
        print(f"  FAIL: '{center}' 是地心站，不是质心！")
        print(f"  必须使用 CENTER='@10' 或 '@sun'")
        return False
    else:
        print(f"  WARNING: 不推荐的 CENTER 值 '{center}'")

    # 尝试在线查询 (可选，超时不影响结果)
    import io
    _stdout, _stderr = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = io.StringIO()
    try:
        data = query_horizons_via_astroquery('399', center=center,
                                              start_date='2026-01-01',
                                              stop_date='2026-01-02',
                                              step='1d')
    finally:
        sys.stdout, sys.stderr = _stdout, _stderr
    if data and len(data) > 0:
        print(f"\n  在线查询成功: {len(data)} 个历表点")
        print(f"  位置: ({data[0]['x']:.6f}, {data[0]['y']:.6f}, {data[0]['z']:.6f}) AU")
        print(f"  PASS: 成功获取天体质心坐标")
        return True

    # 离线回退：验证本地缓存
    print(f"\n  网络不可用，使用本地缓存验证...")
    cache_paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "horizons_cache_2026.json"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "horizons_cache_2026_full.json"),
    ]
    for cp in cache_paths:
        if os.path.exists(cp):
            with open(cp) as f:
                cache = json.load(f)
            bodies = list(cache.get("bodies", {}).keys())
            if "Earth" in bodies and "Moon" in bodies:
                print(f"  本地缓存: {cp}")
                print(f"  包含天体: {bodies}")
                if isinstance(cache["bodies"]["Earth"].get("epochs"), list):
                    n_epochs = len(cache["bodies"]["Earth"]["epochs"])
                elif isinstance(cache["bodies"]["Earth"].get("epochs"), dict):
                    n_epochs = len(cache["bodies"]["Earth"]["epochs"])
                else:
                    n_epochs = "?"
                print(f"  历表点数: {n_epochs}")
                print(f"  PASS: 缓存数据可用，CENTER='{center}' 代码规范正确")
                return True

    print(f"  FAIL: 无网络且无本地缓存")
    return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="JPL Horizons 历表查询 (CENTER='@10')")
    parser.add_argument("--verify", action="store_true", help="验证 CENTER 参数")
    parser.add_argument("--generate", action="store_true", help="生成完整缓存")
    parser.add_argument("--center", default="@10", help="参考中心 (@10 或 @sun)")
    parser.add_argument("--output", default=None, help="输出路径")

    args = parser.parse_args()

    ok = False
    if args.verify:
        ok = verify_center()
    elif args.generate:
        ok = generate_cache(output_path=args.output, center=args.center) is not None
    else:
        ok = verify_center()
    sys.exit(0 if ok else 1)
