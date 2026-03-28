"""
地质灾害监测预警系统 - 桌面应用程序主程序
Geological Hazard Monitoring and Early Warning System - Desktop Application

Phase 3: PyQt5 GUI 实现
功能:
- 数据管理选项卡
- 模型训练选项卡
- 预测分析选项卡
- 可视化选项卡
- 报告生成选项卡

精度指标显示:
- MAPE < 10%
- 空间误差 < 15%

作者: Phase 3 GUI 开发
日期: 2026-03-28
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QLabel, QStatusBar, QMenuBar, QAction, QMessageBox,
    QProgressBar, QSplitter, QFrame, QToolBar
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt5.QtGui import QIcon, QFont, QPalette, QColor

# 导入自定义选项卡
from desktop_app.widgets.data_tab import DataTab
from desktop_app.widgets.training_tab import TrainingTab
from desktop_app.widgets.prediction_tab import PredictionTab
from desktop_app.widgets.visualization_tab import VisualizationTab
from desktop_app.widgets.report_tab import ReportTab

# 导入核心模块
from core.config import SystemConfig, DEFAULT_CONFIG
from core.ensemble_predictor import EnsemblePredictor
from core.spatial_awareness_system import SpatialAwarenessSystem


class MainWindow(QMainWindow):
    """主窗口类"""
    
    def __init__(self):
        super().__init__()
        
        # 系统配置
        self.config = DEFAULT_CONFIG
        
        # 核心组件
        self.ensemble_predictor = None
        self.spatial_system = None
        
        # 初始化UI
        self.init_ui()
        
        # 加载样式表
        self.load_stylesheet()
        
        # 初始化核心组件
        self.init_core_components()
        
    def init_ui(self):
        """初始化用户界面"""
        # 设置窗口属性
        self.setWindowTitle("地质灾害监测预警系统 v3.0")
        self.setGeometry(100, 100, 1400, 900)
        self.setMinimumSize(1200, 800)
        
        # 创建中央部件
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        
        # 主布局
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(10, 10, 10, 10)
        self.main_layout.setSpacing(10)
        
        # 创建标题栏
        self.create_header()
        
        # 创建选项卡
        self.create_tabs()
        
        # 创建状态栏
        self.create_statusbar()
        
        # 创建菜单栏
        self.create_menubar()
        
        # 创建工具栏
        self.create_toolbar()
        
    def create_header(self):
        """创建标题栏"""
        header_frame = QFrame()
        header_frame.setObjectName("headerFrame")
        header_frame.setMaximumHeight(80)
        header_frame.setFrameShape(QFrame.StyledPanel)
        
        header_layout = QHBoxLayout(header_frame)
        header_layout.setContentsMargins(20, 10, 20, 10)
        
        # 标题标签
        title_label = QLabel("地质灾害监测预警系统")
        title_label.setObjectName("titleLabel")
        title_font = QFont("Microsoft YaHei", 20, QFont.Bold)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        
        # 版本标签
        version_label = QLabel("v3.0")
        version_label.setObjectName("versionLabel")
        version_font = QFont("Microsoft YaHei", 12)
        version_label.setFont(version_font)
        version_label.setAlignment(Qt.AlignLeft | Qt.AlignBottom)
        
        # 精度指标显示
        metrics_frame = QFrame()
        metrics_frame.setObjectName("metricsFrame")
        metrics_layout = QHBoxLayout(metrics_frame)
        metrics_layout.setSpacing(20)
        
        self.mape_label = QLabel("MAPE: --%")
        self.mape_label.setObjectName("mapeLabel")
        self.mape_label.setToolTip("平均绝对百分比误差 (目标: < 10%)")
        
        self.spatial_error_label = QLabel("空间误差: --%")
        self.spatial_error_label.setObjectName("spatialErrorLabel")
        self.spatial_error_label.setToolTip("空间预测误差 (目标: < 15%)")
        
        self.r2_label = QLabel("R²: --")
        self.r2_label.setObjectName("r2Label")
        self.r2_label.setToolTip("决定系数 (目标: > 0.8)")
        
        metrics_layout.addWidget(self.mape_label)
        metrics_layout.addWidget(self.spatial_error_label)
        metrics_layout.addWidget(self.r2_label)
        
        header_layout.addWidget(title_label)
        header_layout.addWidget(version_label)
        header_layout.addStretch()
        header_layout.addWidget(metrics_frame)
        
        self.main_layout.addWidget(header_frame)
        
    def create_tabs(self):
        """创建选项卡"""
        self.tab_widget = QTabWidget()
        self.tab_widget.setObjectName("tabWidget")
        self.tab_widget.setDocumentMode(True)
        
        # 创建各个选项卡
        self.data_tab = DataTab(self.config)
        self.training_tab = TrainingTab(self.config)
        self.prediction_tab = PredictionTab(self.config)
        self.visualization_tab = VisualizationTab(self.config)
        self.report_tab = ReportTab(self.config)
        
        # 添加选项卡
        self.tab_widget.addTab(self.data_tab, "📊 数据管理")
        self.tab_widget.addTab(self.training_tab, "🎯 模型训练")
        self.tab_widget.addTab(self.prediction_tab, "🔮 预测分析")
        self.tab_widget.addTab(self.visualization_tab, "📈 可视化")
        self.tab_widget.addTab(self.report_tab, "📄 报告生成")
        
        # 连接信号
        self.tab_widget.currentChanged.connect(self.on_tab_changed)
        
        # 连接子选项卡信号
        self.data_tab.data_loaded.connect(self.on_data_loaded)
        self.training_tab.training_completed.connect(self.on_training_completed)
        self.prediction_tab.prediction_completed.connect(self.on_prediction_completed)
        
        self.main_layout.addWidget(self.tab_widget)
        
    def create_statusbar(self):
        """创建状态栏"""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        
        # 状态标签
        self.status_label = QLabel("就绪")
        self.statusbar.addWidget(self.status_label)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(200)
        self.progress_bar.setMaximumHeight(16)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.statusbar.addPermanentWidget(self.progress_bar)
        
        # 系统状态
        self.system_status = QLabel("🟢 系统正常")
        self.statusbar.addPermanentWidget(self.system_status)
        
    def create_menubar(self):
        """创建菜单栏"""
        menubar = self.menuBar()
        
        # 文件菜单
        file_menu = menubar.addMenu("文件(&F)")
        
        open_action = QAction("打开数据文件", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_data_file)
        file_menu.addAction(open_action)
        
        save_action = QAction("保存项目", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_project)
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("退出", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # 工具菜单
        tools_menu = menubar.addMenu("工具(&T)")
        
        config_action = QAction("系统配置", self)
        config_action.triggered.connect(self.show_config)
        tools_menu.addAction(config_action)
        
        validate_action = QAction("验证模型", self)
        validate_action.triggered.connect(self.validate_model)
        tools_menu.addAction(validate_action)
        
        # 帮助菜单
        help_menu = menubar.addMenu("帮助(&H)")
        
        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
        
        docs_action = QAction("使用文档", self)
        docs_action.triggered.connect(self.show_docs)
        help_menu.addAction(docs_action)
        
    def create_toolbar(self):
        """创建工具栏"""
        toolbar = QToolBar()
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        self.addToolBar(toolbar)
        
        # 打开文件按钮
        open_btn = QAction("📂 打开", self)
        open_btn.triggered.connect(self.open_data_file)
        toolbar.addAction(open_btn)
        
        # 保存按钮
        save_btn = QAction("💾 保存", self)
        save_btn.triggered.connect(self.save_project)
        toolbar.addAction(save_btn)
        
        toolbar.addSeparator()
        
        # 训练按钮
        train_btn = QAction("🎯 训练", self)
        train_btn.triggered.connect(self.start_training)
        toolbar.addAction(train_btn)
        
        # 预测按钮
        predict_btn = QAction("🔮 预测", self)
        predict_btn.triggered.connect(self.start_prediction)
        toolbar.addAction(predict_btn)
        
        toolbar.addSeparator()
        
        # 生成报告按钮
        report_btn = QAction("📄 报告", self)
        report_btn.triggered.connect(self.generate_report)
        toolbar.addAction(report_btn)
        
    def load_stylesheet(self):
        """加载样式表"""
        style_path = project_root / "desktop_app" / "assets" / "style.qss"
        if style_path.exists():
            with open(style_path, "r", encoding="utf-8") as f:
                self.setStyleSheet(f.read())
        else:
            # 使用默认样式
            self.set_default_style()
            
    def set_default_style(self):
        """设置默认样式"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f5f5;
            }
            #headerFrame {
                background-color: #2c3e50;
                border-radius: 8px;
            }
            #titleLabel {
                color: #ecf0f1;
            }
            #versionLabel {
                color: #bdc3c7;
            }
            #metricsFrame {
                background-color: #34495e;
                border-radius: 5px;
                padding: 5px;
            }
            #mapeLabel, #spatialErrorLabel, #r2Label {
                color: #2ecc71;
                font-weight: bold;
                font-size: 12px;
                padding: 5px 10px;
                background-color: #2c3e50;
                border-radius: 3px;
            }
            QTabWidget::pane {
                border: 1px solid #bdc3c7;
                background-color: white;
                border-radius: 5px;
            }
            QTabBar::tab {
                background-color: #ecf0f1;
                padding: 10px 20px;
                margin-right: 2px;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
            }
            QTabBar::tab:selected {
                background-color: #3498db;
                color: white;
            }
            QTabBar::tab:hover:!selected {
                background-color: #d5dbdb;
            }
        """)
        
    def init_core_components(self):
        """初始化核心组件"""
        try:
            # 初始化空间感知系统
            self.spatial_system = SpatialAwarenessSystem(
                interpolation_method=self.config.spatial.interpolation_method,
                anomaly_threshold=self.config.spatial.anomaly_threshold_factor
            )
            
            # 初始化集成预测器
            self.ensemble_predictor = EnsemblePredictor(
                cfgm_alpha=self.config.model.cfgm_alpha,
                fgm_fuzziness=self.config.model.fgm_fuzziness_ratio,
                ensemble_weights=self.config.ensemble.ensemble_weights
            )
            
            self.status_label.setText("核心组件初始化完成")
            
        except Exception as e:
            self.status_label.setText(f"核心组件初始化失败: {str(e)}")
            self.system_status.setText("🔴 系统异常")
            
    def update_metrics_display(self, mape=None, spatial_error=None, r2=None):
        """更新精度指标显示"""
        if mape is not None:
            color = "#2ecc71" if mape < 10 else "#e74c3c"
            self.mape_label.setText(f"MAPE: {mape:.2f}%")
            self.mape_label.setStyleSheet(f"color: {color}; font-weight: bold;")
            
        if spatial_error is not None:
            color = "#2ecc71" if spatial_error < 15 else "#e74c3c"
            self.spatial_error_label.setText(f"空间误差: {spatial_error:.2f}%")
            self.spatial_error_label.setStyleSheet(f"color: {color}; font-weight: bold;")
            
        if r2 is not None:
            color = "#2ecc71" if r2 > 0.8 else "#e74c3c"
            self.r2_label.setText(f"R²: {r2:.4f}")
            self.r2_label.setStyleSheet(f"color: {color}; font-weight: bold;")
            
    # ===== 槽函数 =====
    
    def on_tab_changed(self, index):
        """选项卡切换事件"""
        tab_names = ["数据管理", "模型训练", "预测分析", "可视化", "报告生成"]
        if 0 <= index < len(tab_names):
            self.status_label.setText(f"当前页面: {tab_names[index]}")
            
    def on_data_loaded(self, data_info):
        """数据加载完成事件"""
        self.status_label.setText(f"数据已加载: {data_info.get('filename', 'Unknown')}")
        self.training_tab.set_data_info(data_info)
        self.prediction_tab.set_data_info(data_info)
        
    def on_training_completed(self, results):
        """训练完成事件"""
        metrics = results.get('metrics', {})
        self.update_metrics_display(
            mape=metrics.get('mape'),
            spatial_error=metrics.get('spatial_error_pct'),
            r2=metrics.get('r2')
        )
        self.status_label.setText("模型训练完成")
        self.prediction_tab.set_model_trained(True)
        
    def on_prediction_completed(self, results):
        """预测完成事件"""
        self.visualization_tab.set_prediction_results(results)
        self.report_tab.set_prediction_results(results)
        self.status_label.setText("预测分析完成")
        
    def open_data_file(self):
        """打开数据文件"""
        self.data_tab.load_data_dialog()
        
    def save_project(self):
        """保存项目"""
        QMessageBox.information(self, "保存项目", "项目保存功能开发中...")
        
    def start_training(self):
        """开始训练"""
        self.tab_widget.setCurrentIndex(1)  # 切换到训练选项卡
        self.training_tab.start_training()
        
    def start_prediction(self):
        """开始预测"""
        self.tab_widget.setCurrentIndex(2)  # 切换到预测选项卡
        self.prediction_tab.start_prediction()
        
    def generate_report(self):
        """生成报告"""
        self.tab_widget.setCurrentIndex(4)  # 切换到报告选项卡
        self.report_tab.generate_report()
        
    def show_config(self):
        """显示系统配置"""
        self.config.print_config()
        QMessageBox.information(self, "系统配置", "配置信息已输出到控制台")
        
    def validate_model(self):
        """验证模型"""
        QMessageBox.information(self, "模型验证", "模型验证功能开发中...")
        
    def show_about(self):
        """显示关于对话框"""
        about_text = """
        <h2>地质灾害监测预警系统 v3.0</h2>
        <p><b>Phase 3: 桌面GUI应用程序</b></p>
        <p>本系统整合以下核心技术:</p>
        <ul>
            <li>TCN (时序卷积网络)</li>
            <li>CFGM (分数阶灰色模型)</li>
            <li>FGM (模糊灰色模型)</li>
            <li>VBMC (变分贝叶斯蒙特卡洛)</li>
            <li>D-S 证据理论</li>
            <li>协克里金空间插值</li>
        </ul>
        <p><b>精度指标:</b></p>
        <ul>
            <li>MAPE &lt; 10%</li>
            <li>空间误差 &lt; 15%</li>
        </ul>
        <p>© 2026 地质灾害监测预警系统</p>
        """
        QMessageBox.about(self, "关于", about_text)
        
    def show_docs(self):
        """显示使用文档"""
        QMessageBox.information(self, "使用文档", "请查看项目docs目录下的文档")
        
    def closeEvent(self, event):
        """关闭事件处理"""
        reply = QMessageBox.question(
            self, "确认退出",
            "确定要退出程序吗?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            event.accept()
        else:
            event.ignore()


def main():
    """主函数"""
    # 创建应用程序
    app = QApplication(sys.argv)
    
    # 设置应用程序属性
    app.setApplicationName("地质灾害监测预警系统")
    app.setApplicationVersion("3.0")
    
    # 设置字体
    font = QFont("Microsoft YaHei", 10)
    app.setFont(font)
    
    # 创建并显示主窗口
    window = MainWindow()
    window.show()
    
    # 运行应用程序
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
