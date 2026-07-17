import os
import numpy as np

# If no X display, use non-interactive Agg backend before importing pyplot
if not os.environ.get("DISPLAY"):
    import matplotlib
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

from constants import *

# 太阳引力常数
MU = VE**2 * R1

# 初始位置（远日点）
x = -R1
y = 0.0

# 初始速度（竖直向下）
vx = 0.0
vy = -17.21

dt = 3600      # 一小时
N = 5000

xs = []
ys = []

for i in range(N):

    r = np.sqrt(x*x+y*y)

    ax = -MU*x/r**3
    ay = -MU*y/r**3

    vx += ax*dt
    vy += ay*dt

    x += vx*dt
    y += vy*dt

    xs.append(x)
    ys.append(y)

plt.figure(figsize=(8,8))
plt.plot(xs,ys)
plt.scatter([0],[0],s=200)

plt.axis("equal")
import os

if os.environ.get("DISPLAY"):
    plt.show()
else:
    out = '/tmp/simulate_plot.png'
    plt.savefig(out)
    print(f"Saved plot to {out}")