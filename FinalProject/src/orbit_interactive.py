#!/usr/bin/env python3
"""
orbit_interactive.py — 规则 25: 实时交互演示
Tkinter GUI，可调发射日期、近月距、近日距、绕飞方向，动态展示轨道变化。
"""

import os
import sys
import numpy as np

# 设置 matplotlib 后端
import matplotlib
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

try:
    import tkinter as tk
    from tkinter import ttk
    from tkinter import messagebox
except ImportError:
    import Tkinter as tk
    import ttk
    import tkMessageBox as messagebox

from constants import AU, R1, KS, VE, V2, RM_MIN, RP_MIN
from patched_conic import solve as conic_solve
from trajectory_solver import solve_trajectory, get_moon_state_from_horizons


class OrbitDemoApp:
    """轨道交互演示主窗口。"""

    def __init__(self, root):
        self.root = root
        self.root.title("火箭轨道交互演示 — 地球→月球借力→太阳→地球")
        self.root.geometry("1100x750")

        # 默认参数
        self.t0 = tk.IntVar(value=140)
        self.rm = tk.DoubleVar(value=2500.0)
        self.rp = tk.DoubleVar(value=0.2)
        self.side = tk.StringVar(value="trailing")

        # 布局
        self._setup_control_panel()
        self._setup_plot()
        self._update_plot()

    def _setup_control_panel(self):
        """控制面板 (左侧)。"""
        frame = ttk.LabelFrame(self.root, text="参数调节", padding=10)
        frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)

        # 发射日期
        ttk.Label(frame, text="发射日期 t₀ (天):").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.t0_scale = ttk.Scale(frame, from_=0, to=364, variable=self.t0,
                                   orient=tk.HORIZONTAL, length=200,
                                   command=lambda v: self._update_plot())
        self.t0_scale.grid(row=0, column=1, padx=5, pady=5)
        self.t0_label = ttk.Label(frame, text="140", width=5)
        self.t0_label.grid(row=0, column=2, pady=5)
        self.t0_scale.bind('<ButtonRelease-1>', lambda e: self._update_plot())

        # 近月距
        ttk.Label(frame, text="近月距 rm (km):").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.rm_scale = ttk.Scale(frame, from_=1838, to=50000, variable=self.rm,
                                   orient=tk.HORIZONTAL, length=200,
                                   command=lambda v: self._update_plot())
        self.rm_scale.grid(row=1, column=1, padx=5, pady=5)
        self.rm_label = ttk.Label(frame, text="2500", width=7)
        self.rm_label.grid(row=1, column=2, pady=5)

        # 近日距
        ttk.Label(frame, text="近日距 rp (AU):").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.rp_scale = ttk.Scale(frame, from_=0.05, to=0.4, variable=self.rp,
                                   orient=tk.HORIZONTAL, length=200,
                                   command=lambda v: self._update_plot())
        self.rp_scale.grid(row=2, column=1, padx=5, pady=5)
        self.rp_label = ttk.Label(frame, text="0.20", width=5)
        self.rp_label.grid(row=2, column=2, pady=5)

        # 绕飞方向
        ttk.Label(frame, text="绕飞方向:").grid(row=3, column=0, sticky=tk.W, pady=5)
        side_frame = ttk.Frame(frame)
        side_frame.grid(row=3, column=1, columnspan=2, pady=5)
        ttk.Radiobutton(side_frame, text="Leading (前侧)", variable=self.side,
                        value="leading", command=self._update_plot).pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(side_frame, text="Trailing (后侧)", variable=self.side,
                        value="trailing", command=self._update_plot).pack(side=tk.LEFT, padx=5)

        # 分隔线
        ttk.Separator(frame, orient=tk.HORIZONTAL).grid(row=4, column=0, columnspan=3, sticky=tk.EW, pady=10)

        # 结果显示
        result_frame = ttk.LabelFrame(frame, text="计算结果", padding=5)
        result_frame.grid(row=5, column=0, columnspan=3, sticky=tk.EW, pady=5)

        self.result_labels = {}
        for i, key in enumerate(["Δv_发射", "Δv_月借", "Δv_再入", "Δv_总计", "飞行时间", "节能比例"]):
            ttk.Label(result_frame, text=f"{key}:").grid(row=i, column=0, sticky=tk.W, pady=2)
            lbl = ttk.Label(result_frame, text="—", width=12, foreground="blue")
            lbl.grid(row=i, column=1, sticky=tk.E, pady=2)
            self.result_labels[key] = lbl

        # 更新按钮
        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=6, column=0, columnspan=3, pady=10)
        ttk.Button(btn_frame, text="重新计算", command=self._update_plot).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="重置默认", command=self._reset_defaults).pack(side=tk.LEFT, padx=5)

    def _setup_plot(self):
        """轨道图 (右侧)。"""
        plot_frame = ttk.Frame(self.root)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()

    def _update_plot(self):
        """更新轨道图和结果显示。"""
        t0 = int(self.t0.get())
        rm = float(self.rm.get())
        rp_au = float(self.rp.get())
        side = self.side.get()

        # 更新标签
        self.t0_label.config(text=str(t0))
        self.rm_label.config(text=f"{rm:.0f}")
        self.rp_label.config(text=f"{rp_au:.2f}")

        # 计算轨道
        rp = rp_au * AU
        result = solve_trajectory(t0, rm, rp, side, verbose=False)

        # 更新结果标签
        if np.isfinite(result["dv_launch"]):
            self.result_labels["Δv_发射"].config(text=f"{result['dv_launch']:.2f} km/s")
            self.result_labels["Δv_月借"].config(text=f"{result['dv_flyby_residual']:.4f} km/s")
            self.result_labels["Δv_再入"].config(text=f"{result['dv_reentry']:.2f} km/s")
            self.result_labels["Δv_总计"].config(text=f"{result['dv_total']:.2f} km/s")
            self.result_labels["飞行时间"].config(text=f"{result['T_total']:.1f} 天")

            # 节能比例
            result_no = conic_solve(rp)
            dv_no = result_no["v_launch"] + abs(result_no["dv"])
            saving = (dv_no - result["dv_total"]) / dv_no * 100.0 if dv_no > 0 else 0
            self.result_labels["节能比例"].config(text=f"{saving:.1f}%")
        else:
            for lbl in self.result_labels.values():
                lbl.config(text="不可行")

        # 绘制轨道
        self._draw_orbit(result, rp_au)
        self.canvas.draw()

    def _draw_orbit(self, result, rp_au):
        """绘制轨道图。"""
        self.ax.clear()

        if not result.get("feasible", False):
            self.ax.text(0.5, 0.5, "当前参数不可行", transform=self.ax.transAxes,
                        ha='center', va='center', fontsize=16, color='red')
            self.ax.set_xlim(-1.5*R1, 1.5*R1)
            self.ax.set_ylim(-1.5*R1, 1.5*R1)
            return

        a = result["a"]
        e = result["e"]

        # 转移轨道
        theta = np.linspace(0, 2*np.pi, 500)
        r = a * (1 - e**2) / (1 + e * np.cos(theta))
        x = r * np.cos(theta)
        y = r * np.sin(theta)

        # 地球轨道
        t_e = np.linspace(0, 2*np.pi, 200)
        xe = R1 * np.cos(t_e)
        ye = R1 * np.sin(t_e)

        self.ax.plot(xe, ye, '--', color='gray', linewidth=0.8, alpha=0.5, label='Earth Orbit')
        self.ax.plot(x, y, 'b-', linewidth=1.5, label=f'Transfer (rp={rp_au} AU)')
        self.ax.scatter([0], [0], s=200, c='orange', zorder=5, label='Sun')
        self.ax.scatter([-R1], [0], s=60, c='green', zorder=5, label='Departure')
        self.ax.scatter([a*(1-e)], [0], s=60, c='red', zorder=5, label='Perihelion')

        # 标注
        self.ax.text(0.05*R1, -0.12*R1, 'Sun', fontsize=10, color='orange')
        self.ax.text(-R1, 0.08*R1, 'Earth', fontsize=9, color='green')

        self.ax.set_xlim(-1.3*R1, 1.3*R1)
        self.ax.set_ylim(-1.3*R1, 1.3*R1)
        self.ax.set_aspect('equal')
        self.ax.set_xlabel('x (km)')
        self.ax.set_ylabel('y (km)')
        self.ax.set_title(f'Rocket Orbit: Earth → Moon Flyby → Sun → Earth\n'
                         f't₀={int(self.t0.get())}d, rm={int(self.rm.get())}km, side={self.side.get()}')
        self.ax.legend(loc='upper right', fontsize=8)
        self.ax.grid(True, alpha=0.3)

    def _reset_defaults(self):
        """重置默认参数。"""
        self.t0.set(140)
        self.rm.set(2500.0)
        self.rp.set(0.2)
        self.side.set("trailing")
        self._update_plot()


def main():
    root = tk.Tk()
    app = OrbitDemoApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
