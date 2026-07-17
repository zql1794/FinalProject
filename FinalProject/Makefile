# Makefile — FinalProject
# 火箭绕过太阳返回地球的轨道求解

PYTHON   ?= python3
SRCDIR   = src
DATADIR  = data
FIGDIR   = figures
REPORT   = report.pdf

.PHONY: all clean cleanall pdf figures data verify horizons interactive

all: data figures $(REPORT)

data:
	@echo "=== 生成中间数据 ==="
	@cd $(SRCDIR) && $(PYTHON) annual_scan.py --quick
	@cd $(SRCDIR) && $(PYTHON) sensitivity.py

figures:
	@echo "=== 生成所有图表 ==="
	@cd $(SRCDIR) && $(PYTHON) plot_all.py
	@echo "=== 生成轨道动画 ==="
	@cd $(SRCDIR) && $(PYTHON) orbit_animation.py 2>/dev/null || echo "(跳过动画：无 ffmpeg/pillow)"

$(REPORT): report.tex figures
	@echo "=== 编译报告 ==="
	@cd /home/mathlab/FinalProject && xelatex -interaction=nonstopmode report.tex > /dev/null 2>&1; true
	@cd /home/mathlab/FinalProject && xelatex -interaction=nonstopmode report.tex > /dev/null 2>&1

pdf: $(REPORT)

verify:
	@echo "=== 运行验证测试 ==="
	@cd $(SRCDIR) && $(PYTHON) patched_conic.py
	@cd $(SRCDIR) && $(PYTHON) verify_integrator.py

horizons:
	@echo "=== JPL Horizons 查询验证 ==="
	@cd $(SRCDIR) && $(PYTHON) horizons_query.py --verify

interactive:
	@echo "=== 启动交互演示 ==="
	@cd $(SRCDIR) && $(PYTHON) orbit_interactive.py

clean:
	@echo "=== 清理 LaTeX 构建产物 ==="
	@rm -f report.aux report.log report.out report.fdb_latexmk report.fls report.xdv report.pdf report.toc
	@rm -f texput.log

cleanall: clean
	@echo "=== 清理所有生成文件 ==="
	@rm -f $(FIGDIR)/*.png $(FIGDIR)/*.mp4 $(FIGDIR)/*.gif
	@rm -f $(DATADIR)/scan_results.npy $(DATADIR)/sensitivity_results.npz $(DATADIR)/trajectory_result.json $(DATADIR)/trajectory_states.csv
	@rm -rf src/__pycache__/
	@rm -f $(SRCDIR)/*.pyc
