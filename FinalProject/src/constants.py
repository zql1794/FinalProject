# constants.py — 物理常数与任务参数
# 单位: km, s

import numpy as np

# ====== 基本常数 ======

# 1 AU (km)
AU = 1.4957e8

# 地球轨道半径 (km) — 近似圆轨道
R1 = AU

# 地球绕太阳公转速度 (km/s)
VE = 29.80

# 地球表面第二宇宙速度 (km/s)
V2 = 11.18

# ====== 天体物理参数 ======

# 太阳半径 (km)
R_SUN = 6.96e5

# 月球半径 (km)
R_MOON = 1737.4

# 引力常数 G (km^3 / kg / s^2)
G = 6.67430e-20

# 太阳质量 (kg)
M_SUN = 1.989e30

# 地球质量 (kg)
M_EARTH = 5.972e24

# 月球质量 (kg)
M_MOON = 7.342e22

# 木星质量 (kg)
M_JUPITER = 1.898e27

# ====== 地球公转 ======

# 地球公转周期 (天)
T_EARTH_DAYS = 365.25

# 地球公转周期 (s)
T_EARTH = T_EARTH_DAYS * 86400.0

# 地球公转角速度 (rad/s)
OMEGA_EARTH = 2.0 * np.pi / T_EARTH

# 太阳引力常数 Ks (km^3/s^2)
# 校准：使 R1 处圆轨道周期恰好 = 365.25 天（与 JPL 历表一致）
KS = 4.0 * np.pi**2 * R1**3 / T_EARTH**2

# 月球引力常数 (km^3/s^2)
MU_MOON = G * M_MOON

# 地月平均距离 (km)
R_EARTH_MOON = 3.844e5

# 月球 SOI 半径 (km)
SOI_MOON = 6.6e4

# 木星质量 (kg)
M_JUPITER = 1.898e27

# ====== 任务约束 ======

# 最小近月距 (km) = R_MOON + 100
RM_MIN = R_MOON + 100.0

# 最大近月距 (km)
RM_MAX = 50000.0

# 近日距下限 (km)
RP_MIN = R_SUN

# 近日距上限 (km) = 0.4 * R1
RP_MAX = 0.4 * R1

# 最大飞行时间 (s) = 2 年
T_MAX = 2.0 * T_EARTH

# 最大再入速度 (km/s)
V_INF_MAX = 15.0
