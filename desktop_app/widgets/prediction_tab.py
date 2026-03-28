"""
预测分析选项卡 (Prediction Tab)
地质灾害监测预警系统 - 桌面应用程序

功能:
- 实时预测
- 风险等级评估
- 预警信息显示
- 预测结果导出
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QFormLayout, QLineEdit, QComboBox, QProgressBar,
    QSplitter, QTextEdit, QTableWidget, QTableWidgetItem,
    QSpinBox, QDoubleSpinBox, QCheckBox, QFrame, QMessageBox,
    QHeaderView, QDateTimeEdit
)
from PyQt5.QtCore import Qt, pyqtSignal, QThread, QDateTime
from PyQt5.QtGui import QColor

from desktop_app.utils.worker_threads import PredictionWorker


class PredictionTab(QWidget):
    """预测分析选项卡"""
    
    # 信号定义
    prediction_completed = pyqtSignal(dict)
    prediction_progress = pyqtSignal(int)
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.data_info = None
        self.model_trained = False
        self.prediction_results = None
        
        self.init_ui()
        
    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # 创建分割器
        splitter = QSplitter(Qt.Horizontal)
        
        # 左侧: 预测控制
        left_widget = self.create_control_panel()
        splitter.addWidget(left_widget)
        
        # 右侧: 预测结果
        right_widget = self.create_result_panel()
        splitter.addWidget(right_widget)
        
        # 设置分割比例
        splitter.setSizes([400, 900])
        
        layout.addWidget(splitter)
        
    def create_control_panel(self):
        """创建控制面板"""
        control_frame = QFrame()
        control_frame.setObjectName("controlFrame")
        control_frame.setFrameShape(QFrame.StyledPanel)
        control_frame.setMaximumWidth(450)
        
        layout = QVBoxLayout(control_frame)
        layout.setSpacing(15)
        
        # 标题
        title_label = QLabel("🔮 预测分析")
        title_label.setObjectName("sectionTitle")
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c3e50;")
        layout.addWidget(title_label)
        
        # 预测设置组
        settings_group = QGroupBox("预测设置")
        settings_layout = QFormLayout()
        settings_layout.setSpacing(10)
        
        # 预测起始时间
        self.start_time_edit = QDateTimeEdit()
        self.start_time_edit.setDateTime(QDateTime.currentDateTime())
        self.start_time_edit.setDisplayFormat("yyyy-MM-dd HH:mm")
        self.start_time_edit.setCalendarPopup(True)
        settings_layout.addRow("预测起始时间:", self.start_time_edit)
        
        # 预测步数
        self.forecast_steps_spin = QSpinBox()
        self.forecast_steps_spin.setRange(1, 168)
        self.forecast_steps_spin.setValue(24)
        self.forecast_steps_spin.setSuffix(" 小时")
        settings_layout.addRow("预测时长:", self.forecast_steps_spin)
        
        # 预测间隔
        self.interval_combo = QComboBox()
        self.interval_combo.addItems(["1小时", "3小时", "6小时", "12小时", "24小时"])
        settings_layout.addRow("预测间隔:", self.interval_combo)
        
        # 置信水平
        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.8, 0.99)
        self.confidence_spin.setSingleStep(0.01)
        self.confidence_spin.setValue(0.95)
        settings_layout.addRow("置信水平:", self.confidence_spin)
        
        settings_group.setLayout(settings_layout)
        layout.addWidget(settings_group)
        
        # 监测点选择组
        points_group = QGroupBox("监测点选择")
        points_layout = QVBoxLayout()
        
        self.all_points_check = QCheckBox("使用所有监测点")
        self.all_points_check.setChecked(True)
        points_layout.addWidget(self.all_points_check)
        
        self.select_points_btn = QPushButton("选择特定监测点...")
        self.select_points_btn.setEnabled(False)
        self.select_points_btn.clicked.connect(self.select_monitoring_points)
        points_layout.addWidget(self.select_points_btn)
        
        self.all_points_check.toggled.connect(
            lambda checked: self.select_points_btn.setEnabled(not checked)
        )
        
        points_group.setLayout(points_layout)
        layout.addWidget(points_group)
        
        # 预警阈值设置
        threshold_group = QGroupBox("预警阈值设置")
        threshold_layout = QFormLayout()
        threshold_layout.setSpacing(10)
        
        self.velocity_threshold_spin = QDoubleSpinBox()
        self.velocity_threshold_spin.setRange(0.1, 100.0)
        self.velocity_threshold_spin.setSingleStep(0.1)
        self.velocity_threshold_spin.setValue(self.config.warning.warning_velocity_threshold)
        self.velocity_threshold_spin.setSuffix(" mm/day")
        threshold_layout.addRow("速度阈值:", self.velocity_threshold_spin)
        
        self.displacement_threshold_spin = QDoubleSpinBox()
        self.displacement_threshold_spin.setRange(1.0, 500.0)
        self.displacement_threshold_spin.setSingleStep(1.0)
        self.displacement_threshold_spin.setValue(self.config.warning.warning_displacement_threshold)
        self.displacement_threshold_spin.setSuffix(" mm")
        threshold_layout.addRow("位移阈值:", self.displacement_threshold_spin)
        
        threshold_group.setLayout(threshold_layout)
        layout.addWidget(threshold_group)
        
        # 预测控制按钮
        button_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("▶️ 开始预测")
        self.start_btn.setObjectName("primaryButton")
        self.start_btn.setMinimumHeight(45)
        self.start_btn.clicked.connect(self.start_prediction)
        button_layout.addWidget(self.start_btn)
        
        self.export_btn = QPushButton("📤 导出结果")
        self.export_btn.setMinimumHeight(45)
        self.export_btn.clicked.connect(self.export_results)
        self.export_btn.setEnabled(False)
        button_layout.addWidget(self.export_btn)
        
        layout.addLayout(button_layout)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        layout.addWidget(self.progress_bar)
        
        # 模型状态
        self.model_status_label = QLabel("⚠️ 模型未训练")
        self.model_status_label.setStyleSheet("color: #f39c12;")
        layout.addWidget(self.model_status_label)
        
        layout.addStretch()
        
        return control_frame
        
    def create_result_panel(self):
        """创建结果面板"""
        result_widget = QWidget()
        result_layout = QVBoxLayout(result_widget)
        result_layout.setSpacing(15)
        
        # 预警信息
        warning_group = QGroupBox("⚠️ 预警信息")
        warning_layout = QVBoxLayout()
        
        self.warning_text = QTextEdit()
        self.warning_text.setReadOnly(True)
        self.warning_text.setMaximumHeight(150)
        self.warning_text.setHtml("""
        <p style='color: #7f8c8d;'>暂无预警信息</p>
        <p>系统将基于预测结果自动评估风险等级:</p>
        <ul>
            <li>🟢 安全 (Safe): 风险值 &lt; 10</li>
            <li>🟡 注意 (Attention): 10 ≤ 风险值 &lt; 30</li>
            <li>🟠 警告 (Warning): 30 ≤ 风险值 &lt; 50</li>
            <li>🔴 危险 (Danger): 风险值 ≥ 50</li>
        </ul>
        """)
        warning_layout.addWidget(self.warning_text)
        
        warning_group.setLayout(warning_layout)
        result_layout.addWidget(warning_group)
        
        # 预测结果表格
        result_table_group = QGroupBox("预测结果")
        result_table_layout = QVBoxLayout()
        
        self.result_table = QTableWidget()
        self.result_table.setColumnCount(6)
        self.result_table.setHorizontalHeaderLabels([
            "时间", "预测值", "置信下限", "置信上限", "风险等级", "不确定性"
        ])
        self.result_table.horizontalHeader().setStretchLastSection(True)
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.result_table.setMaximumHeight(250)
        
        result_table_layout.addWidget(self.result_table)
        
        result_table_group.setLayout(result_table_layout)
        result_layout.addWidget(result_table_group)
        
        # 统计摘要
        summary_group = QGroupBox("预测统计摘要")
        summary_layout = QVBoxLayout()
        
        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setHtml("""
        <p style='color: #7f8c8d;'>等待预测完成... </p>
        """)
        summary_layout.addWidget(self.summary_text)
        
        summary_group.setLayout(summary_layout)
        result_layout.addWidget(summary_group)
        
        return result_widget
        
    def set_data_info(self, data_info):
        """设置数据信息"""
        self.data_info = data_info
        
    def set_model_trained(self, trained):
        """设置模型训练状态"""
        self.model_trained = trained
        if trained:
            self.model_status_label.setText("✓ 模型已训练")
            self.model_status_label.setStyleSheet("color: #27ae60;")
        else:
            self.model_status_label.setText("⚠️ 模型未训练")
            self.model_status_label.setStyleSheet("color: #f39c12;")
            
    def select_monitoring_points(self):
        """选择监测点"""
        QMessageBox.information(self, "选择监测点", "监测点选择功能开发中...")
        
    def start_prediction(self):
        """开始预测"""
        if not self.model_trained:
            reply = QMessageBox.question(
                self, "确认",
                "模型尚未训练，是否使用默认参数进行预测?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return
                
        # 创建预测工作线程
        self.worker = PredictionWorker(self.config, self.data_info)
        self.worker.progress.connect(self.update_progress)
        self.worker.finished.connect(self.on_prediction_finished)
        self.worker.error.connect(self.on_prediction_error)
        
        self.start_btn.setEnabled(False)
        
        self.worker.start()
        
    def update_progress(self, value):
        """更新进度"""
        self.progress_bar.setValue(value)
        self.prediction_progress.emit(value)
        
    def on_prediction_finished(self, results):
        """预测完成处理"""
        self.prediction_results = results
        
        # 更新预警信息
        self.update_warning_info(results)
        
        # 更新结果表格
        self.update_result_table(results)
        
        # 更新统计摘要
        self.update_summary(results)
        
        self.start_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        
        # 发送信号
        self.prediction_completed.emit(results)
        
    def on_prediction_error(self, error_msg):
        """预测错误处理"""
        self.start_btn.setEnabled(True)
        QMessageBox.critical(self, "预测错误", f"预测失败:\n{error_msg}")
        
    def update_warning_info(self, results):
        """更新预警信息"""
        risk_levels = results.get('risk_levels', [])
        max_risk = results.get('max_risk', 0)
        
        if not risk_levels:
            html = "<p style='color: #7f8c8d;'>暂无预警信息</p>"
        else:
            # 统计各等级数量
            safe_count = risk_levels.count('safe')
            attention_count = risk_levels.count('attention')
            warning_count = risk_levels.count('warning')
            danger_count = risk_levels.count('danger')
            
            # 确定总体风险等级
            if danger_count > 0:
                overall_level = "danger"
                level_text = "🔴 危险"
                level_color = "#e74c3c"
            elif warning_count > 0:
                overall_level = "warning"
                level_text = "🟠 警告"
                level_color = "#e67e22"
            elif attention_count > 0:
                overall_level = "attention"
                level_text = "🟡 注意"
                level_color = "#f39c12"
            else:
                overall_level = "safe"
                level_text = "🟢 安全"
                level_color = "#27ae60"
                
            html = f"""
            <h3 style='color: {level_color};'>{level_text}</h3>
            <p><b>风险统计:</b></p>
            <ul>
                <li>🟢 安全: {safe_count} 个时间点</li>
                <li>🟡 注意: {attention_count} 个时间点</li>
                <li>🟠 警告: {warning_count} 个时间点</li>
                <li>🔴 危险: {danger_count} 个时间点</li>
            </ul>
            <p><b>最大风险值:</b> {max_risk:.2f}</p>
            """
            
        self.warning_text.setHtml(html)
        
    def update_result_table(self, results):
        """更新结果表格"""
        timestamps = results.get('timestamps', [])
        values = results.get('values', [])
        lower_bounds = results.get('lower_bounds', [])
        upper_bounds = results.get('upper_bounds', [])
        risk_levels = results.get('risk_levels', [])
        uncertainties = results.get('uncertainties', [])
        
        if not timestamps:
            return
            
        self.result_table.setRowCount(len(timestamps))
        
        risk_level_map = {
            'safe': ('🟢 安全', '#27ae60'),
            'attention': ('🟡 注意', '#f39c12'),
            'warning': ('🟠 警告', '#e67e22'),
            'danger': ('🔴 危险', '#e74c3c')
        }
        
        for i, (ts, val, lower, upper, risk, unc) in enumerate(
            zip(timestamps, values, lower_bounds, upper_bounds, risk_levels, uncertainties)
        ):
            # 时间
            if isinstance(ts, datetime):
                time_str = ts.strftime("%Y-%m-%d %H:%M")
            else:
                time_str = str(ts)
            self.result_table.setItem(i, 0, QTableWidgetItem(time_str))
            
            # 预测值
            self.result_table.setItem(i, 1, QTableWidgetItem(f"{val:.4f}"))
            
            # 置信区间
            self.result_table.setItem(i, 2, QTableWidgetItem(f"{lower:.4f}"))
            self.result_table.setItem(i, 3, QTableWidgetItem(f"{upper:.4f}"))
            
            # 风险等级
            risk_text, risk_color = risk_level_map.get(risk, ('未知', '#7f8c8d'))
            risk_item = QTableWidgetItem(risk_text)
            risk_item.setForeground(QColor(risk_color))
            self.result_table.setItem(i, 4, risk_item)
            
            # 不确定性
            unc_item = QTableWidgetItem(f"{unc:.4f}")
            if unc > 0.3:
                unc_item.setForeground(QColor("#e74c3c"))
            elif unc > 0.15:
                unc_item.setForeground(QColor("#f39c12"))
            else:
                unc_item.setForeground(QColor("#27ae60"))
            self.result_table.setItem(i, 5, unc_item)
            
    def update_summary(self, results):
        """更新统计摘要"""
        values = results.get('values', [])
        uncertainties = results.get('uncertainties', [])
        
        if not values:
            return
            
        html = f"""
        <h3>预测统计摘要</h3>
        <table border='1' cellpadding='5' style='border-collapse: collapse;'>
            <tr style='background-color: #ecf0f1;'>
                <th>统计量</th>
                <th>数值</th>
            </tr>
            <tr>
                <td>预测点数</td>
                <td>{len(values)}</td>
            </tr>
            <tr>
                <td>预测均值</td>
                <td>{np.mean(values):.4f}</td>
            </tr>
            <tr>
                <td>预测标准差</td>
                <td>{np.std(values):.4f}</td>
            </tr>
            <tr>
                <td>预测最大值</td>
                <td>{np.max(values):.4f}</td>
            </tr>
            <tr>
                <td>预测最小值</td>
                <td>{np.min(values):.4f}</td>
            </tr>
            <tr>
                <td>平均不确定性</td>
                <td>{np.mean(uncertainties):.4f}</td>
            </tr>
        </table>
        """
        
        self.summary_text.setHtml(html)
        
    def export_results(self):
        """导出预测结果"""
        if self.prediction_results is None:
            QMessageBox.warning(self, "警告", "没有可导出的预测结果")
            return
            
        from PyQt5.QtWidgets import QFileDialog
        
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出预测结果",
            f"prediction_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "CSV文件 (*.csv);;Excel文件 (*.xlsx);;JSON文件 (*.json)"
        )
        
        if file_path:
            try:
                # 创建DataFrame
                data = {
                    'timestamp': self.prediction_results.get('timestamps', []),
                    'predicted_value': self.prediction_results.get('values', []),
                    'lower_bound': self.prediction_results.get('lower_bounds', []),
                    'upper_bound': self.prediction_results.get('upper_bounds', []),
                    'risk_level': self.prediction_results.get('risk_levels', []),
                    'uncertainty': self.prediction_results.get('uncertainties', [])
                }
                df = pd.DataFrame(data)
                
                if file_path.endswith('.xlsx'):
                    df.to_excel(file_path, index=False)
                elif file_path.endswith('.json'):
                    df.to_json(file_path, orient='records', force_ascii=False, indent=2)
                else:
                    df.to_csv(file_path, index=False)
                    
                QMessageBox.information(self, "成功", "预测结果导出成功!")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"导出失败: {str(e)}")
                
    def get_prediction_results(self):
        """获取预测结果"""
        return self.prediction_results
