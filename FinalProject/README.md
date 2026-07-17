# 火箭绕过太阳返回地球的轨道求解

基于钱学森《星际航行概论》（2008 年版）第 5–6 章拼接圆锥曲线法。

## 环境要求

- Python 3.10+（含 numpy, scipy, matplotlib, astroquery）
- XeLaTeX（ctex 宏包，Noto CJK 字体）
- 可选：ffmpeg（动画 MP4）、Tkinter（交互演示）

## 5 分钟重现

```bash
# 1. 安装依赖
pip install numpy scipy matplotlib astroquery

# 2. 生成图表
make figures

# 3. 编译报告
make pdf

# 4. 全部（数据+图表+报告）
make all
```

注：完整扫描约 5-10 分钟。仅编译报告用 `make pdf`（约 30 秒）。

## 交互式运行

```bash
# 文本菜单
cd src && python3 main.py

# Tkinter 交互演示（规则 25）
cd src && python3 orbit_interactive.py

# Horizons API 验证（规则 8）
cd src && python3 horizons_query.py --verify
```

## Make 目标

| 目标 | 说明 |
|------|------|
| `make all` | 数据+图表+报告 |
| `make pdf` | 仅编译 PDF |
| `make figures` | 7 张 PNG + 动画 |
| `make data` | 扫描+灵敏度数据 |
| `make verify` | M1/M2 验证 |
| `make horizons` | Horizons API 验证 |
| `make interactive` | 启动 Tkinter 演示 |
| `make clean` | 清理 LaTeX 产物 |
| `make cleanall` | 清理所有生成文件 |

## 目录结构

```
FinalProject/
── .gitignore
├── report.tex          # LaTeX 报告
├── Makefile
├── README.md
├── AI-Agent.md
├── src/
│   ├── constants.py            # 物理常数
│   ├── patched_conic.py        # M1 拼接圆锥曲线
│   ├── nbody_integrator.py     # M2 N-体积分器 (含木星)
│   ├── verify_integrator.py    # M2 验证
│   ├── compare_horizons.py     # M3 Horizons 对照 (日心系+木星)
│   ├── horizons_query.py       # M3/M8 Horizons API (CENTER='@10')
│   ├── lunar_flyby.py          # M4 月球借力
│   ├── trajectory_solver.py    # M5/M13/M14 轨道求解+JSON/CSV输出
│   ├── annual_scan.py          # M6 全年扫描
│   ├── sensitivity.py          # M7 灵敏度
│   ├── plot_all.py             # M8 可视化
│   ├── orbit_animation.py      # O5 动画
│   ├── orbit_interactive.py    # 规则25 Tkinter交互演示
│   └── main.py                 # 统一入口
── data/
│   ├── horizons_cache_2026.json  # 历表缓存 (CENTER='@10')
│   ├── trajectory_result.json    # 机器可读结果 (规则14)
│   └── trajectory_states.csv     # 轨道状态序列 (规则14)
└── figures/
```

## 扫描结果

最优发射窗口：**2026-05-21**（第 140 天）
- $r_m^* = 2000$ km, $r_p^* = 0.4$ AU
- $\Delta v_{\text{total}}^* = 26.57$ km/s

## 规则对应

| 规则 | 文件 | 状态 |
|------|------|------|
| 8 | horizons_query.py (CENTER='@10') | astroquery + urllib |
| 14 | trajectory_solver.py (JSON+CSV) | 机器可读输出 |
| 25 | orbit_interactive.py (Tkinter) | 交互演示 |
