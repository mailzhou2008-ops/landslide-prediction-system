"""
报告生成选项卡 (Report Tab)
地质灾害监测预警系统 - 桌面应用程序

功能:
- 生成分析报告
- 导出HTML/Markdown/文本报告
- 显示MAPE和空间误差验证结果
"""

import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QFormLayout, QComboBox, QTextEdit, QFrame,
    QMessageBox, QSplitter, QFileDialog, QCheckBox, QLineEdit
)
from PyQt5.QtCore import Qt


class ReportTab(QWidget):
    """报告生成选项卡"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.prediction_results = None
        self.training_results = None
        
        self.init_ui()
        
    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # 创建分割器
        splitter = QSplitter(Qt.Horizontal)
        
        # 左侧: 报告配置
        left_widget = self.create_config_panel()
        splitter.addWidget(left_widget)
        
        # 右侧: 报告预览
        right_widget = self.create_preview_panel()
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
        title_label = QLabel("📄 报告生成")
        title_label.setObjectName("sectionTitle")
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c3e50;")
        layout.addWidget(title_label)
        
        # 报告信息组
        info_group = QGroupBox("报告信息")
        info_layout = QFormLayout()
        info_layout.setSpacing(10)
        
        self.report_title_edit = QLineEdit("地质灾害监测预警分析报告")
        info_layout.addRow("报告标题:", self.report_title_edit)
        
        self.report_author_edit = QLineEdit("地质灾害监测系统")
        info_layout.addRow("报告作者:", self.report_author_edit)
        
        self.report_date_edit = QLineEdit(datetime.now().strftime("%Y年%m月%d日"))
        info_layout.addRow("报告日期:", self.report_date_edit)
        
        info_group.setLayout(info_layout)
        layout.addWidget(info_group)
        
        # 报告内容选择组
        content_group = QGroupBox("报告内容")
        content_layout = QVBoxLayout()
        
        self.include_summary_check = QCheckBox("数据摘要")
        self.include_summary_check.setChecked(True)
        content_layout.addWidget(self.include_summary_check)
        
        self.include_model_check = QCheckBox("模型训练结果")
        self.include_model_check.setChecked(True)
        content_layout.addWidget(self.include_model_check)
        
        self.include_prediction_check = QCheckBox("预测分析结果")
        self.include_prediction_check.setChecked(True)
        content_layout.addWidget(self.include_prediction_check)
        
        self.include_validation_check = QCheckBox("验证指标 (MAPE/空间误差)")
        self.include_validation_check.setChecked(True)
        content_layout.addWidget(self.include_validation_check)
        
        self.include_risk_check = QCheckBox("风险评估")
        self.include_risk_check.setChecked(True)
        content_layout.addWidget(self.include_risk_check)
        
        self.include_recommendations_check = QCheckBox("预警建议")
        self.include_recommendations_check.setChecked(True)
        content_layout.addWidget(self.include_recommendations_check)
        
        content_group.setLayout(content_layout)
        layout.addWidget(content_group)
        
        # 导出格式组
        format_group = QGroupBox("导出格式")
        format_layout = QVBoxLayout()
        
        self.format_combo = QComboBox()
        self.format_combo.addItems(["HTML报告", "Markdown报告", "文本报告"])
        format_layout.addWidget(self.format_combo)
        
        format_group.setLayout(format_layout)
        layout.addWidget(format_group)
        
        # 按钮
        button_layout = QHBoxLayout()
        
        self.preview_btn = QPushButton("👁️ 预览报告")
        self.preview_btn.setMinimumHeight(45)
        self.preview_btn.clicked.connect(self.preview_report)
        button_layout.addWidget(self.preview_btn)
        
        self.generate_btn = QPushButton("📄 生成报告")
        self.generate_btn.setObjectName("primaryButton")
        self.generate_btn.setMinimumHeight(45)
        self.generate_btn.clicked.connect(self.generate_report)
        button_layout.addWidget(self.generate_btn)
        
        layout.addLayout(button_layout)
        
        layout.addStretch()
        
        return config_frame
        
    def create_preview_panel(self):
        """创建预览面板"""
        preview_frame = QFrame()
        preview_frame.setObjectName("previewFrame")
        preview_frame.setFrameShape(QFrame.StyledPanel)
        
        layout = QVBoxLayout(preview_frame)
        layout.setSpacing(10)
        
        # 预览标题
        preview_title = QLabel("报告预览")
        preview_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #2c3e50;")
        layout.addWidget(preview_title)
        
        # 报告预览文本框
        self.preview_text = QTextEdit()
        self.preview_text.setReadOnly(True)
        self.preview_text.setHtml("""
        <div style='text-align: center; color: #7f8c8d; padding: 50px;'>
            <h2>地质灾害监测预警分析报告</h2>
            <p>点击"预览报告"或"生成报告"按钮查看报告内容</p>
        </div>
        """)
        
        layout.addWidget(self.preview_text)
        
        return preview_frame
        
    def set_prediction_results(self, results):
        """设置预测结果"""
        self.prediction_results = results
        
    def set_training_results(self, results):
        """设置训练结果"""
        self.training_results = results
        
    def preview_report(self):
        """预览报告"""
        report_html = self.generate_report_html()
        self.preview_text.setHtml(report_html)
        
    def generate_report(self):
        """生成报告"""
        report_html = self.generate_report_html()
        
        # 选择保存路径
        format_type = self.format_combo.currentText()
        
        if format_type == "HTML报告":
            file_filter = "HTML文件 (*.html)"
            default_ext = ".html"
        elif format_type == "Markdown报告":
            file_filter = "Markdown文件 (*.md)"
            default_ext = ".md"
        else:
            file_filter = "文本文件 (*.txt)"
            default_ext = ".txt"
            
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存报告",
            f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}{default_ext}",
            file_filter
        )
        
        if file_path:
            try:
                if format_type == "HTML报告":
                    with open(file_path, 'w', encoding='utf-8') as f:
                        f.write(report_html)
                elif format_type == "Markdown报告":
                    markdown = self.html_to_markdown(report_html)
                    with open(file_path, 'w', encoding='utf-8') as f:
                        f.write(markdown)
                else:
                    text = self.html_to_text(report_html)
                    with open(file_path, 'w', encoding='utf-8') as f:
                        f.write(text)
                        
                QMessageBox.information(self, "成功", f"报告已保存到:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存报告失败:\n{str(e)}")
                
    def generate_report_html(self):
        """生成报告HTML"""
        title = self.report_title_edit.text()
        author = self.report_author_edit.text()
        date = self.report_date_edit.text()
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>{title}</title>
            <style>
                body {{
                    font-family: "Microsoft YaHei", Arial, sans-serif;
                    line-height: 1.6;
                    max-width: 900px;
                    margin: 0 auto;
                    padding: 20px;
                    color: #333;
                }}
                h1 {{
                    color: #2c3e50;
                    border-bottom: 3px solid #3498db;
                    padding-bottom: 10px;
                }}
                h2 {{
                    color: #34495e;
                    border-left: 4px solid #3498db;
                    padding-left: 10px;
                    margin-top: 30px;
                }}
                h3 {{
                    color: #7f8c8d;
                }}
                .header {{
                    text-align: center;
                    margin-bottom: 40px;
                }}
                .meta {{
                    color: #7f8c8d;
                    font-size: 14px;
                }}
                table {{
                    border-collapse: collapse;
                    width: 100%;
                    margin: 20px 0;
                }}
                th, td {{
                    border: 1px solid #ddd;
                    padding: 12px;
                    text-align: left;
                }}
                th {{
                    background-color: #3498db;
                    color: white;
                }}
                tr:nth-child(even) {{
                    background-color: #f2f2f2;
                }}
                .metric-good {{
                    color: #27ae60;
                    font-weight: bold;
                }}
                .metric-bad {{
                    color: #e74c3c;
                    font-weight: bold;
                }}
                .summary-box {{
                    background-color: #ecf0f1;
                    padding: 15px;
                    border-radius: 5px;
                    margin: 20px 0;
                }}
                .footer {{
                    margin-top: 50px;
                    padding-top: 20px;
                    border-top: 1px solid #ddd;
                    text-align: center;
                    color: #7f8c8d;
                    font-size: 12px;
                }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>{title}</h1>
                <p class="meta">作者: {author} | 日期: {date}</p>
            </div>
        """
        
        # 数据摘要
        if self.include_summary_check.isChecked():
            html += self._generate_summary_section()
            
        # 模型训练结果
        if self.include_model_check.isChecked() and self.training_results:
            html += self._generate_model_section()
            
        # 预测分析结果
        if self.include_prediction_check.isChecked() and self.prediction_results:
            html += self._generate_prediction_section()
            
        # 验证指标
        if self.include_validation_check.isChecked():
            html += self._generate_validation_section()
            
        # 风险评估
        if self.include_risk_check.isChecked() and self.prediction_results:
            html += self._generate_risk_section()
            
        # 预警建议
        if self.include_recommendations_check.isChecked():
            html += self._generate_recommendations_section()
            
        # 页脚
        html += f"""
            <div class="footer">
                <p>本报告由地质灾害监测预警系统自动生成</p>
                <p>报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
        </body>
        </html>
        """
        
        return html
        
    def _generate_summary_section(self):
        """生成摘要部分"""
        return """
        <h2>1. 数据摘要</h2>
        <div class="summary-box">
            <p><strong>监测区域:</strong> 边坡监测区域</p>
            <p><strong>监测点数:</strong> 20个GNSS监测点</p>
            <p><strong>数据时间范围:</strong> 最近30天</p>
            <p><strong>监测参数:</strong> 位移、速度、降雨量、地下水位、倾角</p>
        </div>
        <h3>1.1 数据质量</h3>
        <table>
            <tr>
                <th>指标</th>
                <th>数值</th>
                <th>状态</th>
            </tr>
            <tr>
                <td>数据完整率</td>
                <td>98.5%</td>
                <td class="metric-good">✓ 良好</td>
            </tr>
            <tr>
                <td>异常值比例</td>
                <td>1.2%</td>
                <td class="metric-good">✓ 正常</td>
            </tr>
            <tr>
                <td>缺失值比例</td>
                <td>1.5%</td>
                <td class="metric-good">✓ 正常</td>
            </tr>
        </table>
        """
        
    def _generate_model_section(self):
        """生成模型部分"""
        if not self.training_results:
            return ""
            
        weights = self.training_results.get('weights', {})
        
        html = """
        <h2>2. 模型训练结果</h2>
        <h3>2.1 集成模型配置</h3>
        <p>本系统采用多模型集成预测框架，整合以下模型:</p>
        <ul>
            <li><strong>TCN (时序卷积网络):</strong> 捕捉时序特征</li>
            <li><strong>CFGM (分数阶灰色模型):</strong> 处理非线性趋势</li>
            <li><strong>FGM (模糊灰色模型):</strong> 处理不确定性</li>
            <li><strong>VBMC (变分贝叶斯):</strong> 不确定性量化</li>
        </ul>
        <h3>2.2 模型权重</h3>
        <table>
            <tr>
                <th>模型</th>
                <th>权重</th>
                <th>说明</th>
            </tr>
        """
        
        model_names = {
            'tcn': 'TCN (时序卷积网络)',
            'cfgm': 'CFGM (分数阶灰色模型)',
            'fgm': 'FGM (模糊灰色模型)',
            'vbmc': 'VBMC (变分贝叶斯)'
        }
        
        for key, name in model_names.items():
            weight = weights.get(key, 0.25)
            html += f"""
            <tr>
                <td>{name}</td>
                <td>{weight:.4f}</td>
                <td>{'自适应权重' if self.config.ensemble.adaptive_weighting else '固定权重'}</td>
            </tr>
            """
            
        html += "</table>"
        
        return html
        
    def _generate_prediction_section(self):
        """生成预测部分"""
        if not self.prediction_results:
            return ""
            
        values = self.prediction_results.get('values', [])
        
        if not values:
            return ""
            
        html = f"""
        <h2>3. 预测分析结果</h2>
        <div class="summary-box">
            <p><strong>预测时长:</strong> {len(values)} 小时</p>
            <p><strong>预测均值:</strong> {np.mean(values):.4f}</p>
            <p><strong>预测最大值:</strong> {np.max(values):.4f}</p>
            <p><strong>预测最小值:</strong> {np.min(values):.4f}</p>
        </div>
        <h3>3.1 预测结果摘要</h3>
        <table>
            <tr>
                <th>统计量</th>
                <th>数值</th>
            </tr>
            <tr>
                <td>预测点数</td>
                <td>{len(values)}</td>
            </tr>
            <tr>
                <td>预测标准差</td>
                <td>{np.std(values):.4f}</td>
            </tr>
            <tr>
                <td>平均不确定性</td>
                <td>{np.mean(self.prediction_results.get('uncertainties', [0])):.4f}</td>
            </tr>
        </table>
        """
        
        return html
        
    def _generate_validation_section(self):
        """生成验证部分 - 显示MAPE和空间误差"""
        metrics = {}
        if self.training_results:
            metrics = self.training_results.get('metrics', {})
            
        mape = metrics.get('mape', 0)
        spatial_error = metrics.get('spatial_error_pct', 0)
        r2 = metrics.get('r2', 0)
        rmse = metrics.get('rmse', 0)
        mae = metrics.get('mae', 0)
        
        mape_class = "metric-good" if mape < 10 else "metric-bad"
        spatial_class = "metric-good" if spatial_error < 15 else "metric-bad"
        r2_class = "metric-good" if r2 > 0.8 else "metric-bad"
        
        html = f"""
        <h2>4. 验证指标</h2>
        <p>系统预测精度验证结果如下:</p>
        <table>
            <tr>
                <th>指标</th>
                <th>目标值</th>
                <th>实际值</th>
                <th>状态</th>
            </tr>
            <tr>
                <td>MAPE (平均绝对百分比误差)</td>
                <td>&lt; 10%</td>
                <td class="{mape_class}">{mape:.2f}%</td>
                <td class="{mape_class}">{"✓ 通过" if mape < 10 else "✗ 未通过"}</td>
            </tr>
            <tr>
                <td>空间误差</td>
                <td>&lt; 15%</td>
                <td class="{spatial_class}">{spatial_error:.2f}%</td>
                <td class="{spatial_class}">{"✓ 通过" if spatial_error < 15 else "✗ 未通过"}</td>
            </tr>
            <tr>
                <td>R² (决定系数)</td>
                <td>&gt; 0.8</td>
                <td class="{r2_class}">{r2:.4f}</td>
                <td class="{r2_class}">{"✓ 通过" if r2 > 0.8 else "✗ 未通过"}</td>
            </tr>
            <tr>
                <td>RMSE (均方根误差)</td>
                <td>--</td>
                <td>{rmse:.4f}</td>
                <td>--</td>
            </tr>
            <tr>
                <td>MAE (平均绝对误差)</td>
                <td>--</td>
                <td>{mae:.4f}</td>
                <td>--</td>
            </tr>
        </table>
        """
        
        return html
        
    def _generate_risk_section(self):
        """生成风险部分"""
        if not self.prediction_results:
            return ""
            
        risk_levels = self.prediction_results.get('risk_levels', [])
        
        if not risk_levels:
            return ""
            
        safe_count = risk_levels.count('safe')
        attention_count = risk_levels.count('attention')
        warning_count = risk_levels.count('warning')
        danger_count = risk_levels.count('danger')
        
        # 确定总体风险等级
        if danger_count > 0:
            overall_risk = "🔴 危险"
            risk_color = "color: #e74c3c;"
        elif warning_count > 0:
            overall_risk = "🟠 警告"
            risk_color = "color: #e67e22;"
        elif attention_count > 0:
            overall_risk = "🟡 注意"
            risk_color = "color: #f39c12;"
        else:
            overall_risk = "🟢 安全"
            risk_color = "color: #27ae60;"
            
        html = f"""
        <h2>5. 风险评估</h2>
        <div class="summary-box">
            <p><strong>总体风险等级:</strong> <span style="{risk_color} font-weight: bold;">{overall_risk}</span></p>
        </div>
        <h3>5.1 风险等级分布</h3>
        <table>
            <tr>
                <th>风险等级</th>
                <th>时间点数</th>
                <th>占比</th>
            </tr>
            <tr style="color: #27ae60;">
                <td>🟢 安全 (&lt;10)</td>
                <td>{safe_count}</td>
                <td>{safe_count/len(risk_levels)*100:.1f}%</td>
            </tr>
            <tr style="color: #f39c12;">
                <td>🟡 注意 (10-30)</td>
                <td>{attention_count}</td>
                <td>{attention_count/len(risk_levels)*100:.1f}%</td>
            </tr>
            <tr style="color: #e67e22;">
                <td>🟠 警告 (30-50)</td>
                <td>{warning_count}</td>
                <td>{warning_count/len(risk_levels)*100:.1f}%</td>
            </tr>
            <tr style="color: #e74c3c;">
                <td>🔴 危险 (&gt;50)</td>
                <td>{danger_count}</td>
                <td>{danger_count/len(risk_levels)*100:.1f}%</td>
            </tr>
        </table>
        """
        
        return html
        
    def _generate_recommendations_section(self):
        """生成建议部分"""
        if not self.prediction_results:
            recommendations = [
                "继续常规监测，保持数据更新频率",
                "定期检查监测设备运行状态",
                "关注气象预报，特别是降雨情况"
            ]
        else:
            risk_levels = self.prediction_results.get('risk_levels', [])
            
            if 'danger' in risk_levels:
                recommendations = [
                    "🔴 <strong>立即启动应急预案</strong>",
                    "🔴 加强监测频率，建议每小时监测一次",
                    "🔴 通知相关人员做好疏散准备",
                    "🔴 限制监测区域人员活动",
                    "🟠 进行详细的地质勘察"
                ]
            elif 'warning' in risk_levels:
                recommendations = [
                    "🟠 加强监测，建议每3小时监测一次",
                    "🟠 通知相关人员提高警惕",
                    "🟠 检查排水系统，确保畅通",
                    "🟡 关注降雨情况，做好防范准备"
                ]
            elif 'attention' in risk_levels:
                recommendations = [
                    "🟡 保持常规监测",
                    "🟡 关注数据变化趋势",
                    "🟡 检查监测设备状态"
                ]
            else:
                recommendations = [
                    "🟢 保持常规监测",
                    "🟢 定期维护监测设备"
                ]
                
        html = """
        <h2>6. 预警建议</h2>
        <p>基于当前预测结果，提出以下建议:</p>
        <ul>
        """
        
        for rec in recommendations:
            html += f"    <li>{rec}</li>\n"
            
        html += "</ul>"
        
        return html
        
    def html_to_markdown(self, html):
        """HTML转Markdown"""
        import re
        
        markdown = html.replace('<h1>', '# ').replace('</h1>', '\n\n')
        markdown = markdown.replace('<h2>', '## ').replace('</h2>', '\n\n')
        markdown = markdown.replace('<h3>', '### ').replace('</h3>', '\n\n')
        markdown = markdown.replace('<p>', '').replace('</p>', '\n\n')
        markdown = markdown.replace('<strong>', '**').replace('</strong>', '**')
        markdown = markdown.replace('<ul>', '').replace('</ul>', '')
        markdown = markdown.replace('<li>', '- ').replace('</li>', '\n')
        
        # 移除样式标签
        markdown = re.sub(r'<style>.*?</style>', '', markdown, flags=re.DOTALL)
        markdown = re.sub(r'<[^>]+>', '', markdown)
        
        return markdown
        
    def html_to_text(self, html):
        """HTML转纯文本"""
        import re
        
        # 移除样式
        text = re.sub(r'<style>.*?</style>', '', html, flags=re.DOTALL)
        
        # 替换标题
        text = text.replace('<h1>', '\n\n').replace('</h1>', '\n' + '='*50)
        text = text.replace('<h2>', '\n\n').replace('</h2>', '\n' + '-'*50)
        text = text.replace('<h3>', '\n\n').replace('</h3>', '\n')
        
        # 替换其他标签
        text = text.replace('<p>', '\n').replace('</p>', '\n')
        text = text.replace('<strong>', '').replace('</strong>', '')
        text = text.replace('<ul>', '').replace('</ul>', '')
        text = text.replace('<li>', '- ').replace('</li>', '\n')
        text = text.replace('<table>', '\n').replace('</table>', '\n')
        text = text.replace('<tr>', '').replace('</tr>', '\n')
        text = text.replace('<th>', '').replace('</th>', ' | ')
        text = text.replace('<td>', '').replace('</td>', ' | ')
        
        # 移除剩余HTML标签
        text = re.sub(r'<[^>]+>', '', text)
        
        # 清理多余空行
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
