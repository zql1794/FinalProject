# AI-Agent.md — AI 工具使用记录

本项目使用 Claude Code (Opus 4.7) 辅助开发。

## M1 拼接圆锥曲线法
- **提示词**："将钱学森《星际航行概论》§6.3 步骤一至步骤六编码为 solve(rp) 函数"
- **产出**：`src/patched_conic.py`
- **人工修正**：修正 KS 常数定义顺序

## M2 N-体数值积分器
- **提示词**："实现 Sun-Earth-Moon-Rocket 四体 Velocity-Verlet 积分器"
- **产出**：`src/nbody_integrator.py`
- **人工修正**：
  - 修复 2D 函数 G 参数传递
  - 添加木星 (M_JUPITER) 支持
  - 修正 Horizons 缓存路径

## M3 JPL Horizons 历表
- **提示词**："实现 JPL Horizons API 查询，使用 CENTER='@10'"
- **产出**：`src/horizons_query.py`、`src/compare_horizons.py`
- **人工修正**：
  - astroquery + urllib 双方案
  - CENTER='@10' 质心参数验证
  - 质心到日心坐标转换
  - 适配课程提供的 list 格式缓存

## M4 月球借力
- **提示词**："实现双曲线偏折公式解析和 RK4 数值仿真"
- **产出**：`src/lunar_flyby.py`
- **人工修正**：修正碰撞参数和 SOI 检测逻辑

## M5 单点轨道求解
- **提示词**："求解完整轨道，输出三段 Δv"
- **产出**：`src/trajectory_solver.py`
- **人工修正**：
  - 使用 Horizons 真实月球数据
  - 添加 JSON/CSV 机器可读输出（规则 14）
  - 添加发射/交会/返回时间戳

## M6 全年扫描
- **提示词**："365 天扫描，输出最优日期"
- **产出**：`src/annual_scan.py`
- **人工修正**：添加 day_to_date() 日期转换

## M7 灵敏度分析
- **产出**：`src/sensitivity.py`
- **人工修正**：校准 KS 用于 dt 收敛性分析

## M8 可视化
- **产出**：`src/plot_all.py`
- **人工修正**：修正 OUTPUT_DIR

## O5 轨道动画
- **产出**：`src/orbit_animation.py`
- **人工修正**：添加 Pillow 备选方案

## 规则 25 交互演示
- **提示词**："实现 Tkinter 交互演示，可调发射日期、近月距、近日距、绕飞方向"
- **产出**：`src/orbit_interactive.py`
- **人工修正**：添加 NavigationToolbar、结果显示面板

## 加分项：3D 扩展
- **提示词**："将 2D 模型扩展到 3D，纳入月球 5.1° 轨道倾角"
- **产出**：`src/nbody_3d.py`
- **实现**：3D 加速度计算、Velocity-Verlet 3D、月球倾角坐标转换

## 加分项：广义相对论修正
- **提示词**："在近日点附近引入 GR 修正项 3μ²/(c²r⁴)"
- **产出**：`src/gr_correction.py`
- **实现**：GR 加速度公式、进动角计算、与牛顿力学对比

## 加分项：多次借力
- **提示词**："实现 Earth→Moon→Venus→Sun→Earth 多次借力轨道"
- **产出**：`src/multi_flyby.py`
- **实现**：金星借力双曲线偏折、多次借力轨道求解

## 报告与工程
- **提示词**："编写 LaTeX 报告，包含算法、公式、图表、致谢"
- **产出**：`report.tex`、`AI-Agent.md`、`README.md`、`Makefile`
- **人工修正**：
  - 使用 Noto CJK 字体避免乱码
  - 添加 Horizons API、交互演示、3D、GR、多次借力章节
  - 添加 amsthm 支持 lemma/theorem/proof
