"""
模型训练选项卡 (Training Tab)
地质灾害监测预警系统 - 桌面应用程序

功能:
- 模型参数配置
- 训练过程监控
- 训练结果展示
- 模型评估指标
"""

import numpy as np
import pandas as pd
from datetime import datetime

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QFormLayout, QLineEdit, QComboBox, QProgressBar,
    QSplitter, QTextEdit, QTableWidget, QTableWidgetItem,
    QDoubleSpinBox, QSpinBox, QCheckBox, QTabWidget, QFrame,
    QMessageBox, QHeaderView
)
from PyQt5.QtCore import Qt, pyqtSignal, QThread
from PyQt5.QtGui import QColor

from desktop_app.utils.worker_threads import TrainingWorker


class TrainingTab(QWidget):
    """模型训练选项卡"""
    
    # 信号定义
    training_completed = pyqtSignal(dict)
    training_progress = pyqtSignal(int)
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.data_info = None
        self.is_training = False
        self.training_results = None
        
        self.init_ui()
        
    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # 创建分割器
        splitter = QSplitter(Qt.Horizontal)
        
        # 左侧: 参数配置
        left_widget = self.create_config_panel()
        splitter.addWidget(left_widget)
        
        # 右侧: 训练监控和结果
        right_widget = self.create_monitor_panel()
        splitter.addWidget(right_widget)
        
        # 设置分割比例
        splitter.setSizes([400, 900])
        
        layout.addWidget(splitter)
        
    def create_config_panel(self):
        """创建配置面板"""
        config_frame = QFrame()
        config_frame.setObjectName("configFrame")
        config_frame.setFrameShape(QFrame.StyledPanel)
        config_frame.setMaximumWidth(450)
        
        layout = QVBoxLayout(config_frame)
        layout.setSpacing(15)
        
        # 标题
        title_label = QLabel("🎯 模型训练")
        title_label.setObjectName("sectionTitle")
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c3e50;")
        layout.addWidget(title_label)
        
        # TCN配置组
        tcn_group = QGroupBox("TCN 模型配置")
        tcn_layout = QFormLayout()
        tcn_layout.setSpacing(10)
        
        self.tcn_horizon_spin = QSpinBox()
        self.tcn_horizon_spin.setRange(1, 200)
        self.tcn_horizon_spin.setValue(self.config.model.tcn_horizon)
        tcn_layout.addRow("预测步数:", self.tcn_horizon_spin)
        
        self.tcn_dropout_spin = QDoubleSpinBox()
        self.tcn_dropout_spin.setRange(0.0, 0.5)
        self.tcn_dropout_spin.setSingleStep(0.05)
        self.tcn_dropout_spin.setValue(self.config.model.tcn_dropout)
        tcn_layout.addRow("Dropout率:", self.tcn_dropout_spin)
        
        self.tcn_kernel_spin = QSpinBox()
        self.tcn_kernel_spin.setRange(2, 7)
        self.tcn_kernel_spin.setValue(self.config.model.tcn_kernel_size)
        tcn_layout.addRow("卷积核大小:", self.tcn_kernel_spin)
        
        tcn_group.setLayout(tcn_layout)
        layout.addWidget(tcn_group)
        
        # CFGM配置组
        cfgm_group = QGroupBox("CFGM 模型配置")
        cfgm_layout = QFormLayout()
        cfgm_layout.setSpacing(10)
        
        self.cfgm_alpha_spin = QDoubleSpinBox()
        self.cfgm_alpha_spin.setRange(0.1, 1.0)
        self.cfgm_alpha_spin.setSingleStep(0.1)
        self.cfgm_alpha_spin.setValue(self.config.model.cfgm_alpha)
        cfgm_layout.addRow("分数阶α:", self.cfgm_alpha_spin)
        
        self.cfgm_optimization_check = QCheckBox("启用参数优化")
        self.cfgm_optimization_check.setChecked(self.config.model.cfgm_use_optimization)
        cfgm_layout.addRow("", self.cfgm_optimization_check)
        
        cfgm_group.setLayout(cfgm_layout)
        layout.addWidget(cfgm_group)
        
        # FGM配置组
        fgm_group = QGroupBox("FGM 模型配置")
        fgm_layout = QFormLayout()
        fgm_layout.setSpacing(10)
        
        self.fgm_fuzziness_spin = QDoubleSpinBox()
        self.fgm_fuzziness_spin.setRange(0.01, 0.5)
        self.fgm_fuzziness_spin.setSingleStep(0.01)
        self.fgm_fuzziness_spin.setValue(self.config.model.fgm_fuzziness_ratio)
        fgm_layout.addRow("模糊比率:", self.fgm_fuzziness_spin)
        
        fgm_group.setLayout(fgm_layout)
        layout.addWidget(fgm_group)
        
        # 集成配置组
        ensemble_group = QGroupBox("集成学习配置")
        ensemble_layout = QFormLayout()
        ensemble_layout.setSpacing(10)
        
        self.adaptive_weight_check = QCheckBox("启用自适应权重")
        self.adaptive_weight_check.setChecked(self.config.ensemble.adaptive_weighting)
        ensemble_layout.addRow("", self.adaptive_weight_check)
        
        self.ds_method_combo = QComboBox()
        self.ds_method_combo.addItems(["Murphy方法", "Dempster规则", "Yager规则"])
        ensemble_layout.addRow("D-S融合方法:", self.ds_method_combo)
        
        ensemble_group.setLayout(ensemble_layout)
        layout.addWidget(ensemble_group)
        
        # 训练控制按钮
        button_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("▶️ 开始训练")
        self.start_btn.setObjectName("primaryButton")
        self.start_btn.setMinimumHeight(45)
        self.start_btn.clicked.connect(self.start_training)
        button_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("⏹️ 停止训练")
        self.stop_btn.setMinimumHeight(45)
        self.stop_btn.clicked.connect(self.stop_training)
        self.stop_btn.setEnabled(False)
        button_layout.addWidget(self.stop_btn)
        
        layout.addLayout(button_layout)
        
        # 训练进度
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        layout.addWidget(self.progress_bar)
        
        layout.addStretch()
        
        return config_frame
        
    def create_monitor_panel(self):
        """创建监控面板"""
        monitor_widget = QWidget()
        monitor_layout = QVBoxLayout(monitor_widget)
        monitor_layout.setSpacing(15)
        
        # 训练日志
        log_group = QGroupBox("训练日志")
        log_layout = QVBoxLayout()
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        log_layout.addWidget(self.log_text)
        
        log_group.setLayout(log_layout)
        monitor_layout.addWidget(log_group)
        
        # 评估指标
        metrics_group = QGroupBox("模型评估指标")
        metrics_layout = QVBoxLayout()
        
        self.metrics_table = QTableWidget()
        self.metrics_table.setColumnCount(3)
        self.metrics_table.setHorizontalHeaderLabels(["指标", "数值", "状态"])
        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.metrics_table.setMaximumHeight(150)
        
        # 初始化指标行
        self.metrics_table.setRowCount(5)
        metrics_items = [
            ("MAPE (%)", "--", "目标: < 10%"),
            ("空间误差 (%)", "--", "目标: < 15%"),
            ("R²", "--", "目标: > 0.8"),
            ("RMSE", "--", "--"),
            ("MAE", "--", "--")
        ]
        
        for i, (metric, value, status) in enumerate(metrics_items):
            self.metrics_table.setItem(i, 0, QTableWidgetItem(metric))
            self.metrics_table.setItem(i, 1, QTableWidgetItem(value))
            self.metrics_table.setItem(i, 2, QTableWidgetItem(status))
            
        metrics_layout.addWidget(self.metrics_table)
        metrics_group.setLayout(metrics_layout)
        monitor_layout.addWidget(metrics_group)
        
        # 模型权重
        weights_group = QGroupBox("集成模型权重")
        weights_layout = QVBoxLayout()
        
        self.weights_table = QTableWidget()
        self.weights_table.setColumnCount(2)
        self.weights_table.setHorizontalHeaderLabels(["模型", "权重"])
        self.weights_table.horizontalHeader().setStretchLastSection(True)
        self.weights_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.weights_table.setMaximumHeight(150)
        
        # 初始化权重行
        self.weights_table.setRowCount(4)
        models = ["TCN", "CFGM", "FGM", "VBMC"]
        for i, model in enumerate(models):
            self.weights_table.setItem(i, 0, QTableWidgetItem(model))
            self.weights_table.setItem(i, 1, QTableWidgetItem("--"))
            
        weights_layout.addWidget(self.weights_table)
        weights_group.setLayout(weights_layout)
        monitor_layout.addWidget(weights_group)
        
        # 验证结果
        validation_group = QGroupBox("验证结果")
        validation_layout = QVBoxLayout()
        
        self.validation_text = QTextEdit()
        self.validation_text.setReadOnly(True)
        self.validation_text.setHtml("""
        <p style='color: #7f8c8d;'>等待训练完成... </p>
        <p>系统将自动验证以下指标:</p>
        <ul>
            <li>MAPE (平均绝对百分比误差) &lt; 10%</li>
            <li>空间预测误差 &lt; 15%</li>
            <li>R² (决定系数) &gt; 0.8</li>
        </ul>
        """)
        validation_layout.addWidget(self.validation_text)
        
        validation_group.setLayout(validation_layout)
        monitor_layout.addWidget(validation_group)
        
        return monitor_widget
        
    def set_data_info(self, data_info):
        """设置数据信息"""
        self.data_info = data_info
        self.log_message(f"数据已加载: {data_info.get('filename', 'Unknown')}")
        self.log_message(f"数据维度: {data_info.get('row_count', 0)} 行 x {data_info.get('col_count', 0)} 列")
        
    def log_message(self, message):
        """添加日志消息"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")
        
    def start_training(self):
        """开始训练"""
        if self.is_training:
            QMessageBox.warning(self, "警告", "训练正在进行中")
            return
            
        # 更新配置
        self.update_config_from_ui()
        
        # 创建训练工作线程
        self.worker = TrainingWorker(self.config, self.data_info)
        self.worker.progress.connect(self.update_progress)
        self.worker.log.connect(self.log_message)
        self.worker.finished.connect(self.on_training_finished)
        self.worker.error.connect(self.on_training_error)
        
        self.is_training = True
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        
        self.log_message("=" * 50)
        self.log_message("开始模型训练...")
        self.log_message(f"TCN预测步数: {self.config.model.tcn_horizon}")
        self.log_message(f"CFGM分数阶α: {self.config.model.cfgm_alpha}")
        self.log_message(f"FGM模糊比率: {self.config.model.fgm_fuzziness_ratio}")
        
        self.worker.start()
        
    def stop_training(self):
        """停止训练"""
        if self.worker and self.worker.isRunning():
            self.worker.terminate()
            self.worker.wait()
            
        self.is_training = False
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.log_message("训练已停止")
        
    def update_progress(self, value):
        """更新进度"""
        self.progress_bar.setValue(value)
        self.training_progress.emit(value)
        
    def on_training_finished(self, results):
        """训练完成处理"""
        self.is_training = False
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.training_results = results
        
        # 更新评估指标
        self.update_metrics(results.get('metrics', {}))
        
        # 更新权重
        self.update_weights(results.get('weights', {}))
        
        # 更新验证结果
        self.update_validation_results(results)
        
        self.log_message("=" * 50)
        self.log_message("训练完成!")
        
        # 发送信号
        self.training_completed.emit(results)
        
    def on_training_error(self, error_msg):
        """训练错误处理"""
        self.is_training = False
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        
        self.log_message(f"训练错误: {error_msg}")
        QMessageBox.critical(self, "训练错误", f"模型训练失败:\n{error_msg}")
        
    def update_metrics(self, metrics):
        """更新评估指标"""
        metric_values = [
            ("MAPE (%)", metrics.get('mape', 0), 10, "<"),
            ("空间误差 (%)", metrics.get('spatial_error_pct', 0), 15, "<"),
            ("R²", metrics.get('r2', 0), 0.8, ">"),
            ("RMSE", metrics.get('rmse', 0), None, None),
            ("MAE", metrics.get('mae', 0), None, None)
        ]
        
        for i, (metric, value, threshold, op) in enumerate(metric_values):
            self.metrics_table.setItem(i, 0, QTableWidgetItem(metric))
            
            if isinstance(value, float):
                value_str = f"{value:.4f}"
            else:
                value_str = str(value)
            self.metrics_table.setItem(i, 1, QTableWidgetItem(value_str))
            
            # 设置状态颜色
            if threshold is not None:
                if op == "<":
                    meets = value < threshold
                else:
                    meets = value > threshold
                    
                status_item = QTableWidgetItem("✓ 达标" if meets else "✗ 未达标")
                status_item.setForeground(QColor("#27ae60" if meets else "#e74c3c"))
                self.metrics_table.setItem(i, 2, status_item)
                
    def update_weights(self, weights):
        """更新模型权重"""
        weight_map = {
            "TCN": weights.get('tcn', 0.25),
            "CFGM": weights.get('cfgm', 0.25),
            "FGM": weights.get('fgm', 0.25),
            "VBMC": weights.get('vbmc', 0.25)
        }
        
        for i, (model, weight) in enumerate(weight_map.items()):
            self.weights_table.setItem(i, 0, QTableWidgetItem(model))
            weight_item = QTableWidgetItem(f"{weight:.4f}")
            weight_item.setForeground(QColor("#3498db"))
            self.weights_table.setItem(i, 1, weight_item)
            
    def update_validation_results(self, results):
        """更新验证结果"""
        metrics = results.get('metrics', {})
        
        mape = metrics.get('mape', 0)
        spatial_error = metrics.get('spatial_error_pct', 0)
        r2 = metrics.get('r2', 0)
        
        mape_pass = mape < 10
        spatial_pass = spatial_error < 15
        r2_pass = r2 > 0.8
        
        all_pass = mape_pass and spatial_pass and r2_pass
        
        html = f"""
        <h3>验证结果</h3>
        <table border='1' cellpadding='5' style='border-collapse: collapse;'>
            <tr style='background-color: #ecf0f1;'>
                <th>指标</th>
                <th>目标值</th>
                <th>实际值</th>
                <th>状态</th>
            </tr>
            <tr>
                <td>MAPE</td>
                <td>&lt; 10%</td>
                <td>{mape:.2f}%</td>
                <td style='color: {"#27ae60" if mape_pass else "#e74c3c"};'>{"✓ 通过" if mape_pass else "✗ 未通过"}</td>
            </tr>
            <tr>
                <td>空间误差</td>
                <td>&lt; 15%</td>
                <td>{spatial_error:.2f}%</td>
                <td style='color: {"#27ae60" if spatial_pass else "#e74c3c"};'>{"✓ 通过" if spatial_pass else "✗ 未通过"}</td>
            </tr>
            <tr>
                <td>R²</td>
                <td>&gt; 0.8</td>
                <td>{r2:.4f}</td>
                <td style='color: {"#27ae60" if r2_pass else "#e74c3c"};'>{"✓ 通过" if r2_pass else "✗ 未通过"}</td>
            </tr>
        </table>
        <p style='margin-top: 15px; font-weight: bold; color: {"#27ae60" if all_pass else "#e74c3c"};'>
            {"✓ 所有指标达标! 模型验证通过。" if all_pass else "✗ 部分指标未达标，建议调整参数重新训练。"}
        </p>
        """
        
        self.validation_text.setHtml(html)
        
    def update_config_from_ui(self):
        """从UI更新配置"""
        self.config.model.tcn_horizon = self.tcn_horizon_spin.value()
        self.config.model.tcn_dropout = self.tcn_dropout_spin.value()
        self.config.model.tcn_kernel_size = self.tcn_kernel_spin.value()
        
        self.config.model.cfgm_alpha = self.cfgm_alpha_spin.value()
        self.config.model.cfgm_use_optimization = self.cfgm_optimization_check.isChecked()
        
        self.config.model.fgm_fuzziness_ratio = self.fgm_fuzziness_spin.value()
        
        self.config.ensemble.adaptive_weighting = self.adaptive_weight_check.isChecked()
        
    def get_training_results(self):
        """获取训练结果"""
        return self.training_results
