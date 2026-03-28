"""
可视化选项卡 (Visualization Tab)
地质灾害监测预警系统 - 桌面应用程序

功能:
- 时序数据可视化
- 空间插值可视化
- 风险热力图
- 预测结果图表
"""

import numpy as np
import pandas as pd
from datetime import datetime

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QFormLayout, QComboBox, QTabWidget, QFrame,
    QMessageBox, QSplitter, QFileDialog
)
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage

# 尝试导入matplotlib
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.pyplot as plt


class VisualizationTab(QWidget):
    """可视化选项卡"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.prediction_results = None
        
        # 设置matplotlib中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        self.init_ui()
        
    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # 标题
        title_label = QLabel("📈 数据可视化")
        title_label.setObjectName("sectionTitle")
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c3e50;")
        layout.addWidget(title_label)
        
        # 创建子选项卡
        self.viz_tabs = QTabWidget()
        
        # 时序可视化
        self.time_series_tab = self.create_time_series_tab()
        self.viz_tabs.addTab(self.time_series_tab, "📊 时序图")
        
        # 空间可视化
        self.spatial_tab = self.create_spatial_tab()
        self.viz_tabs.addTab(self.spatial_tab, "🗺️ 空间分布")
        
        # 风险热力图
        self.risk_tab = self.create_risk_tab()
        self.viz_tabs.addTab(self.risk_tab, "🔥 风险热力图")
        
        # 预测结果
        self.prediction_viz_tab = self.create_prediction_viz_tab()
        self.viz_tabs.addTab(self.prediction_viz_tab, "🔮 预测结果")
        
        layout.addWidget(self.viz_tabs)
        
        # 控制按钮
        button_layout = QHBoxLayout()
        
        self.refresh_btn = QPushButton("🔄 刷新图表")
        self.refresh_btn.clicked.connect(self.refresh_all_plots)
        button_layout.addWidget(self.refresh_btn)
        
        self.save_btn = QPushButton("💾 保存图表")
        self.save_btn.clicked.connect(self.save_current_plot)
        button_layout.addWidget(self.save_btn)
        
        button_layout.addStretch()
        
        layout.addLayout(button_layout)
        
    def create_time_series_tab(self):
        """创建时序图选项卡"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # 控制面板
        control_frame = QFrame()
        control_frame.setMaximumHeight(80)
        control_layout = QHBoxLayout(control_frame)
        
        control_layout.addWidget(QLabel("选择变量:"))
        self.time_var_combo = QComboBox()
        self.time_var_combo.addItems(["位移", "速度", "降雨量", "地下水位", "倾角"])
        control_layout.addWidget(self.time_var_combo)
        
        control_layout.addWidget(QLabel("时间范围:"))
        self.time_range_combo = QComboBox()
        self.time_range_combo.addItems(["最近24小时", "最近7天", "最近30天", "全部"])
        control_layout.addWidget(self.time_range_combo)
        
        self.plot_time_btn = QPushButton("绘制")
        self.plot_time_btn.clicked.connect(self.plot_time_series)
        control_layout.addWidget(self.plot_time_btn)
        
        control_layout.addStretch()
        layout.addWidget(control_frame)
        
        # Matplotlib画布
        self.time_figure = Figure(figsize=(10, 6), dpi=100)
        self.time_canvas = FigureCanvas(self.time_figure)
        self.time_toolbar = NavigationToolbar(self.time_canvas, self)
        
        layout.addWidget(self.time_toolbar)
        layout.addWidget(self.time_canvas)
        
        return tab
        
    def create_spatial_tab(self):
        """创建空间分布选项卡"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # 控制面板
        control_frame = QFrame()
        control_frame.setMaximumHeight(80)
        control_layout = QHBoxLayout(control_frame)
        
        control_layout.addWidget(QLabel("插值方法:"))
        self.interp_combo = QComboBox()
        self.interp_combo.addItems(["协克里金", "普通克里金", "反距离加权", "径向基函数"])
        control_layout.addWidget(self.interp_combo)
        
        control_layout.addWidget(QLabel("显示变量:"))
        self.spatial_var_combo = QComboBox()
        self.spatial_var_combo.addItems(["位移", "速度", "风险等级"])
        control_layout.addWidget(self.spatial_var_combo)
        
        self.plot_spatial_btn = QPushButton("绘制")
        self.plot_spatial_btn.clicked.connect(self.plot_spatial_distribution)
        control_layout.addWidget(self.plot_spatial_btn)
        
        control_layout.addStretch()
        layout.addWidget(control_frame)
        
        # Matplotlib画布
        self.spatial_figure = Figure(figsize=(10, 6), dpi=100)
        self.spatial_canvas = FigureCanvas(self.spatial_figure)
        self.spatial_toolbar = NavigationToolbar(self.spatial_canvas, self)
        
        layout.addWidget(self.spatial_toolbar)
        layout.addWidget(self.spatial_canvas)
        
        return tab
        
    def create_risk_tab(self):
        """创建风险热力图选项卡"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # 控制面板
        control_frame = QFrame()
        control_frame.setMaximumHeight(80)
        control_layout = QHBoxLayout(control_frame)
        
        control_layout.addWidget(QLabel("风险类型:"))
        self.risk_type_combo = QComboBox()
        self.risk_type_combo.addItems(["综合风险", "位移风险", "速度风险", "降雨风险"])
        control_layout.addWidget(self.risk_type_combo)
        
        control_layout.addWidget(QLabel("时间:"))
        self.risk_time_combo = QComboBox()
        self.risk_time_combo.addItems(["当前", "预测+6h", "预测+12h", "预测+24h"])
        control_layout.addWidget(self.risk_time_combo)
        
        self.plot_risk_btn = QPushButton("绘制")
        self.plot_risk_btn.clicked.connect(self.plot_risk_heatmap)
        control_layout.addWidget(self.plot_risk_btn)
        
        control_layout.addStretch()
        layout.addWidget(control_frame)
        
        # Matplotlib画布
        self.risk_figure = Figure(figsize=(10, 6), dpi=100)
        self.risk_canvas = FigureCanvas(self.risk_figure)
        self.risk_toolbar = NavigationToolbar(self.risk_canvas, self)
        
        layout.addWidget(self.risk_toolbar)
        layout.addWidget(self.risk_canvas)
        
        return tab
        
    def create_prediction_viz_tab(self):
        """创建预测结果可视化选项卡"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # 控制面板
        control_frame = QFrame()
        control_frame.setMaximumHeight(80)
        control_layout = QHBoxLayout(control_frame)
        
        control_layout.addWidget(QLabel("显示内容:"))
        self.pred_viz_combo = QComboBox()
        self.pred_viz_combo.addItems(["预测曲线", "置信区间", "模型对比", "不确定性"])
        control_layout.addWidget(self.pred_viz_combo)
        
        self.plot_pred_btn = QPushButton("绘制")
        self.plot_pred_btn.clicked.connect(self.plot_prediction_results)
        control_layout.addWidget(self.plot_pred_btn)
        
        control_layout.addStretch()
        layout.addWidget(control_frame)
        
        # Matplotlib画布
        self.pred_figure = Figure(figsize=(10, 6), dpi=100)
        self.pred_canvas = FigureCanvas(self.pred_figure)
        self.pred_toolbar = NavigationToolbar(self.pred_canvas, self)
        
        layout.addWidget(self.pred_toolbar)
        layout.addWidget(self.pred_canvas)
        
        return tab
        
    def set_prediction_results(self, results):
        """设置预测结果"""
        self.prediction_results = results
        self.plot_prediction_results()
        
    def plot_time_series(self):
        """绘制时序图"""
        self.time_figure.clear()
        ax = self.time_figure.add_subplot(111)
        
        # 生成示例数据
        np.random.seed(42)
        time_points = np.arange(100)
        
        var_name = self.time_var_combo.currentText()
        if var_name == "位移":
            data = 10 + 0.5 * time_points + 5 * np.sin(2 * np.pi * time_points / 24) + np.random.normal(0, 1, 100)
            ylabel = "位移 (mm)"
        elif var_name == "速度":
            data = 0.5 + 0.01 * time_points + 0.3 * np.sin(2 * np.pi * time_points / 24) + np.random.normal(0, 0.1, 100)
            ylabel = "速度 (mm/day)"
        elif var_name == "降雨量":
            data = np.random.exponential(5, 100)
            ylabel = "降雨量 (mm)"
        else:
            data = np.random.normal(50, 10, 100)
            ylabel = "数值"
            
        ax.plot(time_points, data, 'b-', linewidth=1.5, label=var_name)
        ax.fill_between(time_points, data, alpha=0.3)
        
        # 添加趋势线
        z = np.polyfit(time_points, data, 1)
        p = np.poly1d(z)
        ax.plot(time_points, p(time_points), 'r--', linewidth=2, label='趋势线')
        
        ax.set_xlabel('时间 (小时)')
        ax.set_ylabel(ylabel)
        ax.set_title(f'{var_name} 时序变化图')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self.time_canvas.draw()
        
    def plot_spatial_distribution(self):
        """绘制空间分布图"""
        self.spatial_figure.clear()
        ax = self.spatial_figure.add_subplot(111)
        
        # 生成示例网格数据
        np.random.seed(42)
        x = np.linspace(0, 200, 50)
        y = np.linspace(0, 100, 50)
        X, Y = np.meshgrid(x, y)
        
        # 模拟空间分布 (边坡位移模式)
        Z = 10 + 0.1 * X + 5 * np.sin(0.05 * Y) + 3 * np.random.randn(50, 50)
        
        # 绘制等高线
        contour = ax.contourf(X, Y, Z, levels=20, cmap='viridis')
        self.spatial_figure.colorbar(contour, ax=ax, label='位移 (mm)')
        
        # 添加监测点
        n_points = 15
        px = np.random.uniform(0, 200, n_points)
        py = np.random.uniform(0, 100, n_points)
        ax.scatter(px, py, c='red', s=50, marker='o', edgecolors='white', linewidths=1, label='监测点')
        
        ax.set_xlabel('X 坐标 (m)')
        ax.set_ylabel('Y 坐标 (m)')
        ax.set_title('空间位移分布图 (协克里金插值)')
        ax.legend()
        
        self.spatial_canvas.draw()
        
    def plot_risk_heatmap(self):
        """绘制风险热力图"""
        self.risk_figure.clear()
        ax = self.risk_figure.add_subplot(111)
        
        # 生成示例风险数据
        np.random.seed(42)
        x = np.linspace(0, 200, 40)
        y = np.linspace(0, 100, 40)
        X, Y = np.meshgrid(x, y)
        
        # 模拟风险分布
        risk = 20 + 0.2 * X + 10 * np.sin(0.05 * Y) + 5 * np.random.randn(40, 40)
        risk = np.clip(risk, 0, 100)
        
        # 使用自定义颜色映射
        from matplotlib.colors import ListedColormap
        colors = ['#27ae60', '#f39c12', '#e67e22', '#e74c3c']
        n_bins = 100
        cmap = ListedColormap(colors)
        
        # 绘制热力图
        im = ax.imshow(risk, extent=[0, 200, 0, 100], origin='lower', cmap='RdYlGn_r', aspect='auto')
        self.risk_figure.colorbar(im, ax=ax, label='风险值')
        
        # 添加风险等级分界线
        ax.contour(X, Y, risk, levels=[10, 30, 50], colors='white', linewidths=1, linestyles='--')
        
        # 添加图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#27ae60', label='安全 (<10)'),
            Patch(facecolor='#f39c12', label='注意 (10-30)'),
            Patch(facecolor='#e67e22', label='警告 (30-50)'),
            Patch(facecolor='#e74c3c', label='危险 (>50)')
        ]
        ax.legend(handles=legend_elements, loc='upper right')
        
        ax.set_xlabel('X 坐标 (m)')
        ax.set_ylabel('Y 坐标 (m)')
        ax.set_title('地质灾害风险热力图')
        
        self.risk_canvas.draw()
        
    def plot_prediction_results(self):
        """绘制预测结果图"""
        self.pred_figure.clear()
        
        viz_type = self.pred_viz_combo.currentText()
        
        if viz_type == "预测曲线":
            self._plot_prediction_curve()
        elif viz_type == "置信区间":
            self._plot_confidence_interval()
        elif viz_type == "模型对比":
            self._plot_model_comparison()
        else:
            self._plot_uncertainty()
            
    def _plot_prediction_curve(self):
        """绘制预测曲线"""
        ax = self.pred_figure.add_subplot(111)
        
        if self.prediction_results:
            values = self.prediction_results.get('values', [])
            timestamps = range(len(values))
            ax.plot(timestamps, values, 'b-', linewidth=2, marker='o', markersize=4, label='预测值')
        else:
            # 示例数据
            np.random.seed(42)
            time_points = np.arange(24)
            predictions = 20 + 0.5 * time_points + np.random.normal(0, 2, 24)
            ax.plot(time_points, predictions, 'b-', linewidth=2, marker='o', markersize=4, label='预测值')
            
        ax.set_xlabel('预测步数 (小时)')
        ax.set_ylabel('预测值')
        ax.set_title('时序预测结果')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self.pred_canvas.draw()
        
    def _plot_confidence_interval(self):
        """绘制置信区间"""
        ax = self.pred_figure.add_subplot(111)
        
        if self.prediction_results:
            values = self.prediction_results.get('values', [])
            lower = self.prediction_results.get('lower_bounds', [])
            upper = self.prediction_results.get('upper_bounds', [])
            timestamps = range(len(values))
            
            ax.plot(timestamps, values, 'b-', linewidth=2, label='预测值')
            ax.fill_between(timestamps, lower, upper, alpha=0.3, color='blue', label='95%置信区间')
        else:
            # 示例数据
            np.random.seed(42)
            time_points = np.arange(24)
            predictions = 20 + 0.5 * time_points + np.random.normal(0, 2, 24)
            uncertainty = np.random.uniform(1, 3, 24)
            
            ax.plot(time_points, predictions, 'b-', linewidth=2, label='预测值')
            ax.fill_between(time_points, predictions - 2*uncertainty, predictions + 2*uncertainty, 
                           alpha=0.3, color='blue', label='95%置信区间')
            
        ax.set_xlabel('预测步数 (小时)')
        ax.set_ylabel('预测值')
        ax.set_title('预测置信区间')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self.pred_canvas.draw()
        
    def _plot_model_comparison(self):
        """绘制模型对比"""
        ax = self.pred_figure.add_subplot(111)
        
        # 示例数据 - 各模型预测
        np.random.seed(42)
        time_points = np.arange(24)
        
        tcn_pred = 20 + 0.5 * time_points + np.random.normal(0, 1.5, 24)
        cfgm_pred = 20 + 0.48 * time_points + np.random.normal(0, 2, 24)
        fgm_pred = 20 + 0.52 * time_points + np.random.normal(0, 1.8, 24)
        ensemble = 0.35 * tcn_pred + 0.25 * cfgm_pred + 0.25 * fgm_pred + 0.15 * (20 + 0.5 * time_points)
        
        ax.plot(time_points, tcn_pred, 'b-', linewidth=1.5, alpha=0.7, label='TCN')
        ax.plot(time_points, cfgm_pred, 'g-', linewidth=1.5, alpha=0.7, label='CFGM')
        ax.plot(time_points, fgm_pred, 'r-', linewidth=1.5, alpha=0.7, label='FGM')
        ax.plot(time_points, ensemble, 'k-', linewidth=2.5, label='集成预测')
        
        ax.set_xlabel('预测步数 (小时)')
        ax.set_ylabel('预测值')
        ax.set_title('多模型预测对比')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self.pred_canvas.draw()
        
    def _plot_uncertainty(self):
        """绘制不确定性"""
        ax = self.pred_figure.add_subplot(111)
        
        if self.prediction_results:
            uncertainties = self.prediction_results.get('uncertainties', [])
            timestamps = range(len(uncertainties))
            ax.bar(timestamps, uncertainties, color='steelblue', alpha=0.7)
        else:
            # 示例数据
            np.random.seed(42)
            time_points = np.arange(24)
            uncertainties = np.random.uniform(0.05, 0.25, 24)
            ax.bar(time_points, uncertainties, color='steelblue', alpha=0.7)
            
        ax.set_xlabel('预测步数 (小时)')
        ax.set_ylabel('不确定性')
        ax.set_title('预测不确定性分析')
        ax.axhline(y=0.15, color='r', linestyle='--', label='阈值')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        self.pred_canvas.draw()
        
    def refresh_all_plots(self):
        """刷新所有图表"""
        current_tab = self.viz_tabs.currentIndex()
        
        if current_tab == 0:
            self.plot_time_series()
        elif current_tab == 1:
            self.plot_spatial_distribution()
        elif current_tab == 2:
            self.plot_risk_heatmap()
        else:
            self.plot_prediction_results()
            
    def save_current_plot(self):
        """保存当前图表"""
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存图表",
            f"chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            "PNG图片 (*.png);;PDF文件 (*.pdf);;SVG文件 (*.svg);;所有文件 (*.*)"
        )
        
        if file_path:
            try:
                current_tab = self.viz_tabs.currentIndex()
                
                if current_tab == 0:
                    self.time_figure.savefig(file_path, dpi=300, bbox_inches='tight')
                elif current_tab == 1:
                    self.spatial_figure.savefig(file_path, dpi=300, bbox_inches='tight')
                elif current_tab == 2:
                    self.risk_figure.savefig(file_path, dpi=300, bbox_inches='tight')
                else:
                    self.pred_figure.savefig(file_path, dpi=300, bbox_inches='tight')
                    
                QMessageBox.information(self, "成功", "图表保存成功!")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")
