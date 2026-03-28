"""
数据管理选项卡 (Data Tab)
地质灾害监测预警系统 - 桌面应用程序

功能:
- 数据文件导入/导出
- 数据预览和编辑
- 数据质量检查
- 数据预处理
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QFileDialog, QMessageBox,
    QGroupBox, QFormLayout, QLineEdit, QComboBox, QProgressBar,
    QSplitter, QTextEdit, QHeaderView, QCheckBox, QSpinBox,
    QTabWidget, QFrame
)
from PyQt5.QtCore import Qt, pyqtSignal, QThread
from PyQt5.QtGui import QColor

from desktop_app.utils.worker_threads import DataLoadWorker


class DataTab(QWidget):
    """数据管理选项卡"""
    
    # 信号定义
    data_loaded = pyqtSignal(dict)
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.current_data = None
        self.data_info = {}
        
        self.init_ui()
        
    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # 创建分割器
        splitter = QSplitter(Qt.Vertical)
        
        # 上半部分: 控制面板
        control_widget = self.create_control_panel()
        splitter.addWidget(control_widget)
        
        # 下半部分: 数据表格
        table_widget = self.create_table_panel()
        splitter.addWidget(table_widget)
        
        # 设置分割比例
        splitter.setSizes([300, 500])
        
        layout.addWidget(splitter)
        
    def create_control_panel(self):
        """创建控制面板"""
        control_frame = QFrame()
        control_frame.setObjectName("controlFrame")
        control_frame.setFrameShape(QFrame.StyledPanel)
        
        layout = QVBoxLayout(control_frame)
        layout.setSpacing(15)
        
        # 标题
        title_label = QLabel("📊 数据管理")
        title_label.setObjectName("sectionTitle")
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c3e50;")
        layout.addWidget(title_label)
        
        # 按钮组
        button_layout = QHBoxLayout()
        button_layout.setSpacing(10)
        
        self.load_btn = QPushButton("📂 加载数据文件")
        self.load_btn.setObjectName("primaryButton")
        self.load_btn.setMinimumHeight(40)
        self.load_btn.clicked.connect(self.load_data_dialog)
        button_layout.addWidget(self.load_btn)
        
        self.save_btn = QPushButton("💾 保存数据")
        self.save_btn.setMinimumHeight(40)
        self.save_btn.clicked.connect(self.save_data)
        self.save_btn.setEnabled(False)
        button_layout.addWidget(self.save_btn)
        
        self.export_btn = QPushButton("📤 导出数据")
        self.export_btn.setMinimumHeight(40)
        self.export_btn.clicked.connect(self.export_data)
        self.export_btn.setEnabled(False)
        button_layout.addWidget(self.export_btn)
        
        self.preview_btn = QPushButton("👁️ 数据预览")
        self.preview_btn.setMinimumHeight(40)
        self.preview_btn.clicked.connect(self.preview_data)
        self.preview_btn.setEnabled(False)
        button_layout.addWidget(self.preview_btn)
        
        button_layout.addStretch()
        layout.addLayout(button_layout)
        
        # 信息显示组
        info_group = QGroupBox("数据信息")
        info_layout = QFormLayout()
        info_layout.setSpacing(10)
        
        self.file_name_label = QLabel("未加载")
        self.file_name_label.setStyleSheet("color: #7f8c8d;")
        info_layout.addRow("文件名:", self.file_name_label)
        
        self.file_size_label = QLabel("--")
        info_layout.addRow("文件大小:", self.file_size_label)
        
        self.row_count_label = QLabel("--")
        info_layout.addRow("数据行数:", self.row_count_label)
        
        self.col_count_label = QLabel("--")
        info_layout.addRow("数据列数:", self.col_count_label)
        
        self.missing_rate_label = QLabel("--")
        info_layout.addRow("缺失率:", self.missing_rate_label)
        
        info_group.setLayout(info_layout)
        layout.addWidget(info_group)
        
        # 数据预处理组
        preprocess_group = QGroupBox("数据预处理")
        preprocess_layout = QHBoxLayout()
        preprocess_layout.setSpacing(15)
        
        # 缺失值处理
        missing_layout = QVBoxLayout()
        missing_layout.addWidget(QLabel("缺失值处理:"))
        self.missing_combo = QComboBox()
        self.missing_combo.addItems(["线性插值", "前向填充", "后向填充", "均值填充", "删除行"])
        missing_layout.addWidget(self.missing_combo)
        preprocess_layout.addLayout(missing_layout)
        
        # 异常值处理
        outlier_layout = QVBoxLayout()
        outlier_layout.addWidget(QLabel("异常值处理:"))
        self.outlier_combo = QComboBox()
        self.outlier_combo.addItems(["不处理", "3σ原则剔除", "IQR方法剔除", "截断处理"])
        outlier_layout.addWidget(self.outlier_combo)
        preprocess_layout.addLayout(outlier_layout)
        
        # 归一化
        norm_layout = QVBoxLayout()
        norm_layout.addWidget(QLabel("归一化:"))
        self.norm_combo = QComboBox()
        self.norm_combo.addItems(["不归一化", "Min-Max归一化", "Z-Score标准化", "Robust标准化"])
        norm_layout.addWidget(self.norm_combo)
        preprocess_layout.addLayout(norm_layout)
        
        # 应用按钮
        self.apply_preprocess_btn = QPushButton("应用预处理")
        self.apply_preprocess_btn.setMinimumHeight(40)
        self.apply_preprocess_btn.clicked.connect(self.apply_preprocessing)
        self.apply_preprocess_btn.setEnabled(False)
        preprocess_layout.addWidget(self.apply_preprocess_btn)
        
        preprocess_group.setLayout(preprocess_layout)
        layout.addWidget(preprocess_group)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        layout.addWidget(self.progress_bar)
        
        return control_frame
        
    def create_table_panel(self):
        """创建数据表格面板"""
        table_frame = QFrame()
        table_frame.setObjectName("tableFrame")
        table_frame.setFrameShape(QFrame.StyledPanel)
        
        layout = QVBoxLayout(table_frame)
        layout.setSpacing(10)
        
        # 表格标题
        table_title = QLabel("数据预览")
        table_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #2c3e50;")
        layout.addWidget(table_title)
        
        # 数据表格
        self.data_table = QTableWidget()
        self.data_table.setObjectName("dataTable")
        self.data_table.setAlternatingRowColors(True)
        self.data_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.data_table.setSelectionMode(QTableWidget.ExtendedSelection)
        self.data_table.horizontalHeader().setStretchLastSection(True)
        self.data_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.data_table.verticalHeader().setVisible(True)
        
        layout.addWidget(self.data_table)
        
        # 统计信息
        stats_layout = QHBoxLayout()
        
        self.stats_label = QLabel("统计信息: 未加载数据")
        stats_layout.addWidget(self.stats_label)
        stats_layout.addStretch()
        
        layout.addLayout(stats_layout)
        
        return table_frame
        
    def load_data_dialog(self):
        """打开文件对话框加载数据"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择数据文件",
            str(Path(self.config.data.base_path) / self.config.data.data_dir),
            "数据文件 (*.csv *.xlsx *.xls *.txt);;CSV文件 (*.csv);;Excel文件 (*.xlsx *.xls);;所有文件 (*.*)"
        )
        
        if file_path:
            self.load_data(file_path)
            
    def load_data(self, file_path):
        """加载数据文件"""
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(100)
        
        # 创建工作线程
        self.worker = DataLoadWorker(file_path)
        self.worker.progress.connect(self.update_progress)
        self.worker.finished.connect(self.on_data_loaded_finished)
        self.worker.error.connect(self.on_data_load_error)
        
        self.load_btn.setEnabled(False)
        self.worker.start()
        
    def update_progress(self, value):
        """更新进度条"""
        self.progress_bar.setValue(value)
        
    def on_data_loaded_finished(self, data, info):
        """数据加载完成处理"""
        self.current_data = data
        self.data_info = info
        
        # 更新UI
        self.file_name_label.setText(info.get('filename', 'Unknown'))
        self.file_name_label.setStyleSheet("color: #27ae60; font-weight: bold;")
        self.file_size_label.setText(f"{info.get('file_size', 0):.2f} KB")
        self.row_count_label.setText(f"{info.get('row_count', 0):,} 行")
        self.col_count_label.setText(f"{info.get('col_count', 0)} 列")
        
        missing_rate = info.get('missing_rate', 0)
        self.missing_rate_label.setText(f"{missing_rate:.2f}%")
        if missing_rate > 5:
            self.missing_rate_label.setStyleSheet("color: #e74c3c;")
        else:
            self.missing_rate_label.setStyleSheet("color: #27ae60;")
            
        # 更新表格
        self.update_data_table(data)
        
        # 启用按钮
        self.save_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        self.preview_btn.setEnabled(True)
        self.apply_preprocess_btn.setEnabled(True)
        self.load_btn.setEnabled(True)
        
        # 更新统计信息
        self.update_statistics()
        
        # 发送信号
        self.data_loaded.emit(info)
        
        self.progress_bar.setValue(100)
        
    def on_data_load_error(self, error_msg):
        """数据加载错误处理"""
        QMessageBox.critical(self, "加载错误", f"加载数据文件失败:\n{error_msg}")
        self.load_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        
    def update_data_table(self, data):
        """更新数据表格"""
        if data is None or data.empty:
            return
            
        # 限制显示行数
        display_data = data.head(1000)
        
        self.data_table.setRowCount(len(display_data))
        self.data_table.setColumnCount(len(display_data.columns))
        self.data_table.setHorizontalHeaderLabels(display_data.columns.tolist())
        
        # 填充数据
        for i, row in enumerate(display_data.itertuples(index=False)):
            for j, value in enumerate(row):
                if pd.isna(value):
                    item = QTableWidgetItem("N/A")
                    item.setBackground(QColor(255, 200, 200))
                else:
                    if isinstance(value, (int, float)):
                        item = QTableWidgetItem(f"{value:.4f}")
                    else:
                        item = QTableWidgetItem(str(value))
                self.data_table.setItem(i, j, item)
                
        self.data_table.resizeColumnsToContents()
        
    def update_statistics(self):
        """更新统计信息"""
        if self.current_data is None:
            return
            
        data = self.current_data
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > 0:
            stats_text = f"数值列统计: 共 {len(numeric_cols)} 个数值列 | "
            stats_text += f"均值范围: [{data[numeric_cols].mean().min():.2f}, {data[numeric_cols].mean().max():.2f}] | "
            stats_text += f"标准差范围: [{data[numeric_cols].std().min():.2f}, {data[numeric_cols].std().max():.2f}]"
            self.stats_label.setText(stats_text)
        else:
            self.stats_label.setText("统计信息: 未检测到数值列")
            
    def save_data(self):
        """保存数据"""
        if self.current_data is None:
            QMessageBox.warning(self, "警告", "没有可保存的数据")
            return
            
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存数据文件",
            str(Path(self.config.data.base_path) / self.config.data.data_dir),
            "CSV文件 (*.csv);;Excel文件 (*.xlsx);;所有文件 (*.*)"
        )
        
        if file_path:
            try:
                if file_path.endswith('.xlsx'):
                    self.current_data.to_excel(file_path, index=False)
                else:
                    self.current_data.to_csv(file_path, index=False)
                QMessageBox.information(self, "成功", "数据保存成功!")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")
                
    def export_data(self):
        """导出数据"""
        self.save_data()
        
    def preview_data(self):
        """预览数据"""
        if self.current_data is None:
            QMessageBox.warning(self, "警告", "没有可预览的数据")
            return
            
        # 创建预览对话框
        from PyQt5.QtWidgets import QDialog
        
        dialog = QDialog(self)
        dialog.setWindowTitle("数据预览")
        dialog.setGeometry(100, 100, 1000, 700)
        
        layout = QVBoxLayout(dialog)
        
        # 描述统计
        desc_text = QTextEdit()
        desc_text.setReadOnly(True)
        desc_text.setHtml(self.get_data_description_html())
        layout.addWidget(desc_text)
        
        dialog.exec_()
        
    def get_data_description_html(self):
        """获取数据描述HTML"""
        if self.current_data is None:
            return "<p>无数据</p>"
            
        desc = self.current_data.describe()
        
        html = "<h2>数据描述统计</h2>"
        html += "<table border='1' cellpadding='5'>"
        html += "<tr><th>统计量</th>"
        
        for col in desc.columns:
            html += f"<th>{col}</th>"
        html += "</tr>"
        
        for stat in desc.index:
            html += f"<tr><td><b>{stat}</b></td>"
            for col in desc.columns:
                html += f"<td>{desc.loc[stat, col]:.4f}</td>"
            html += "</tr>"
            
        html += "</table>"
        return html
        
    def apply_preprocessing(self):
        """应用数据预处理"""
        if self.current_data is None:
            QMessageBox.warning(self, "警告", "没有可处理的数据")
            return
            
        reply = QMessageBox.question(
            self, "确认",
            "应用预处理将修改当前数据，是否继续?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply != QMessageBox.Yes:
            return
            
        try:
            data = self.current_data.copy()
            
            # 缺失值处理
            missing_method = self.missing_combo.currentText()
            if missing_method == "线性插值":
                data = data.interpolate(method='linear')
            elif missing_method == "前向填充":
                data = data.fillna(method='ffill')
            elif missing_method == "后向填充":
                data = data.fillna(method='bfill')
            elif missing_method == "均值填充":
                data = data.fillna(data.mean())
            elif missing_method == "删除行":
                data = data.dropna()
                
            # 异常值处理
            outlier_method = self.outlier_combo.currentText()
            if outlier_method == "3σ原则剔除":
                numeric_cols = data.select_dtypes(include=[np.number]).columns
                for col in numeric_cols:
                    mean = data[col].mean()
                    std = data[col].std()
                    data = data[np.abs(data[col] - mean) <= 3 * std]
            elif outlier_method == "IQR方法剔除":
                numeric_cols = data.select_dtypes(include=[np.number]).columns
                for col in numeric_cols:
                    Q1 = data[col].quantile(0.25)
                    Q3 = data[col].quantile(0.75)
                    IQR = Q3 - Q1
                    data = data[(data[col] >= Q1 - 1.5 * IQR) & (data[col] <= Q3 + 1.5 * IQR)]
                    
            # 归一化
            norm_method = self.norm_combo.currentText()
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            if norm_method == "Min-Max归一化":
                for col in numeric_cols:
                    min_val = data[col].min()
                    max_val = data[col].max()
                    if max_val > min_val:
                        data[col] = (data[col] - min_val) / (max_val - min_val)
            elif norm_method == "Z-Score标准化":
                for col in numeric_cols:
                    mean = data[col].mean()
                    std = data[col].std()
                    if std > 0:
                        data[col] = (data[col] - mean) / std
            elif norm_method == "Robust标准化":
                for col in numeric_cols:
                    median = data[col].median()
                    mad = np.median(np.abs(data[col] - median))
                    if mad > 0:
                        data[col] = (data[col] - median) / (1.4826 * mad)
                        
            self.current_data = data
            self.update_data_table(data)
            self.update_statistics()
            
            # 更新信息
            self.row_count_label.setText(f"{len(data):,} 行")
            self.missing_rate_label.setText("0.00%")
            self.missing_rate_label.setStyleSheet("color: #27ae60;")
            
            QMessageBox.information(self, "成功", "数据预处理完成!")
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"预处理失败: {str(e)}")
            
    def get_current_data(self):
        """获取当前数据"""
        return self.current_data
        
    def get_data_info(self):
        """获取数据信息"""
        return self.data_info
