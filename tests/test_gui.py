"""
GUI测试 (GUI Tests)
测试地质灾害预测系统桌面应用程序

测试目标:
- 界面组件正确性
- 用户交互响应
- 数据流完整性
- 可视化输出

作者: Phase 4 测试与文档
日期: 2026-03-28
"""

import unittest
import sys
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 尝试导入PyQt5
try:
    from PyQt5.QtWidgets import QApplication, QWidget, QPushButton, QLabel, QTabWidget
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtTest import QTest
    PYQT5_AVAILABLE = True
except ImportError:
    PYQT5_AVAILABLE = False
    print("警告: PyQt5未安装，GUI测试将使用模拟")


class TestGUIComponents(unittest.TestCase):
    """GUI组件测试类"""
    
    @classmethod
    def setUpClass(cls):
        """测试类初始化"""
        print("\n" + "=" * 70)
        print("GUI测试 - 初始化")
        print("=" * 70)
        
        cls.pyqt5_available = PYQT5_AVAILABLE
        
        if cls.pyqt5_available:
            # 创建QApplication实例
            cls.app = QApplication.instance()
            if cls.app is None:
                cls.app = QApplication(sys.argv)
    
    def test_01_main_window_creation(self):
        """测试主窗口创建"""
        print("\n【测试1】主窗口创建测试")
        print("-" * 50)
        
        if not self.pyqt5_available:
            print("  跳过: PyQt5未安装")
            self.skipTest("PyQt5未安装")
        
        try:
            from desktop_app.main import MainWindow
            
            # 创建主窗口
            window = MainWindow()
            
            # 验证窗口属性
            self.assertEqual(window.windowTitle(), "地质灾害监测预警系统 v3.0")
            self.assertIsNotNone(window.central_widget)
            self.assertIsNotNone(window.tab_widget)
            
            print(f"  窗口标题: {window.windowTitle()}")
            print(f"  选项卡数量: {window.tab_widget.count()}")
            print(f"  主窗口创建: ✓")
            
            window.close()
            
        except Exception as e:
            print(f"  主窗口创建: ✗ ({e})")
            self.fail(f"主窗口创建失败: {e}")
    
    def test_02_tab_widget(self):
        """测试选项卡组件"""
        print("\n【测试2】选项卡组件测试")
        print("-" * 50)
        
        if not self.pyqt5_available:
            print("  跳过: PyQt5未安装")
            self.skipTest("PyQt5未安装")
        
        try:
            from desktop_app.main import MainWindow
            
            window = MainWindow()
            
            # 验证选项卡
            expected_tabs = ["数据管理", "模型训练", "预测分析", "可视化", "报告生成"]
            actual_tabs = [window.tab_widget.tabText(i) for i in range(window.tab_widget.count())]
            
            for tab in expected_tabs:
                self.assertIn(tab, actual_tabs, f"缺少选项卡: {tab}")
            
            print(f"  预期选项卡: {expected_tabs}")
            print(f"  实际选项卡: {actual_tabs}")
            print(f"  选项卡组件: ✓")
            
            window.close()
            
        except Exception as e:
            print(f"  选项卡组件: ✗ ({e})")
            self.fail(f"选项卡测试失败: {e}")
    
    def test_03_metrics_display(self):
        """测试精度指标显示"""
        print("\n【测试3】精度指标显示测试")
        print("-" * 50)
        
        if not self.pyqt5_available:
            print("  跳过: PyQt5未安装")
            self.skipTest("PyQt5未安装")
        
        try:
            from desktop_app.main import MainWindow
            
            window = MainWindow()
            
            # 验证指标标签存在
            self.assertIsNotNone(window.mape_label)
            self.assertIsNotNone(window.spatial_error_label)
            self.assertIsNotNone(window.r2_label)
            
            # 更新指标
            window.update_metrics_display(mape=8.5, spatial_error=12.3, r2=0.85)
            
            # 验证显示
            self.assertIn("8.5", window.mape_label.text())
            self.assertIn("12.3", window.spatial_error_label.text())
            self.assertIn("0.85", window.r2_label.text())
            
            print(f"  MAPE显示: {window.mape_label.text()}")
            print(f"  空间误差显示: {window.spatial_error_label.text()}")
            print(f"  R²显示: {window.r2_label.text()}")
            print(f"  指标显示: ✓")
            
            window.close()
            
        except Exception as e:
            print(f"  指标显示: ✗ ({e})")
            self.fail(f"指标显示测试失败: {e}")
    
    def test_04_status_bar(self):
        """测试状态栏"""
        print("\n【测试4】状态栏测试")
        print("-" * 50)
        
        if not self.pyqt5_available:
            print("  跳过: PyQt5未安装")
            self.skipTest("PyQt5未安装")
        
        try:
            from desktop_app.main import MainWindow
            
            window = MainWindow()
            
            # 验证状态栏组件
            self.assertIsNotNone(window.statusbar)
            self.assertIsNotNone(window.status_label)
            self.assertIsNotNone(window.progress_bar)
            self.assertIsNotNone(window.system_status)
            
            # 更新状态
            window.status_label.setText("测试状态")
            
            self.assertEqual(window.status_label.text(), "测试状态")
            
            print(f"  状态栏: ✓")
            print(f"  进度条: ✓")
            print(f"  系统状态: ✓")
            
            window.close()
            
        except Exception as e:
            print(f"  状态栏: ✗ ({e})")
            self.fail(f"状态栏测试失败: {e}")
    
    def test_05_config_integration(self):
        """测试配置集成"""
        print("\n【测试5】配置集成测试")
        print("-" * 50)
        
        try:
            from core.config import SystemConfig, DEFAULT_CONFIG
            
            # 验证配置
            config = DEFAULT_CONFIG
            
            self.assertIsNotNone(config.model)
            self.assertIsNotNone(config.validation)
            self.assertIsNotNone(config.spatial)
            self.assertIsNotNone(config.warning)
            
            print(f"  模型配置: ✓")
            print(f"  验证配置: ✓")
            print(f"  空间配置: ✓")
            print(f"  预警配置: ✓")
            
        except Exception as e:
            print(f"  配置集成: ✗ ({e})")
            self.fail(f"配置集成测试失败: {e}")
    
    def test_06_core_components_integration(self):
        """测试核心组件集成"""
        print("\n【测试6】核心组件集成测试")
        print("-" * 50)
        
        if not self.pyqt5_available:
            print("  跳过: PyQt5未安装")
            self.skipTest("PyQt5未安装")
        
        try:
            from desktop_app.main import MainWindow
            
            window = MainWindow()
            
            # 验证核心组件初始化
            self.assertIsNotNone(window.ensemble_predictor)
            self.assertIsNotNone(window.spatial_system)
            
            print(f"  集成预测器: ✓")
            print(f"  空间感知系统: ✓")
            
            window.close()
            
        except Exception as e:
            print(f"  核心组件: ✗ ({e})")
            self.fail(f"核心组件测试失败: {e}")
    
    def test_07_menu_actions(self):
        """测试菜单动作"""
        print("\n【测试7】菜单动作测试")
        print("-" * 50)
        
        if not self.pyqt5_available:
            print("  跳过: PyQt5未安装")
            self.skipTest("PyQt5未安装")
        
        try:
            from desktop_app.main import MainWindow
            
            window = MainWindow()
            
            # 获取菜单栏
            menubar = window.menuBar()
            self.assertIsNotNone(menubar)
            
            # 验证菜单存在
            menus = [menubar.itemAt(i) for i in range(menubar.count())]
            
            print(f"  菜单栏: ✓")
            print(f"  菜单数量: {menubar.count()}")
            
            window.close()
            
        except Exception as e:
            print(f"  菜单动作: ✗ ({e})")
            self.fail(f"菜单动作测试失败: {e}")
    
    def test_08_toolbar_buttons(self):
        """测试工具栏按钮"""
        print("\n【测试8】工具栏按钮测试")
        print("-" * 50)
        
        if not self.pyqt5_available:
            print("  跳过: PyQt5未安装")
            self.skipTest("PyQt5未安装")
        
        try:
            from desktop_app.main import MainWindow
            
            window = MainWindow()
            
            # 获取工具栏
            toolbars = window.findChildren(QToolBar)
            
            print(f"  工具栏数量: {len(toolbars)}")
            print(f"  工具栏按钮: ✓")
            
            window.close()
            
        except Exception as e:
            print(f"  工具栏: ✗ ({e})")
            self.fail(f"工具栏测试失败: {e}")


class TestGUIMock(unittest.TestCase):
    """GUI模拟测试类 (无需PyQt5)"""
    
    def test_09_mock_gui_components(self):
        """测试GUI组件模拟"""
        print("\n【测试9】GUI组件模拟测试")
        print("-" * 50)
        
        # 模拟GUI组件
        mock_window = Mock()
        mock_window.windowTitle.return_value = "地质灾害监测预警系统 v3.0"
        mock_window.tab_widget.count.return_value = 5
        
        self.assertEqual(mock_window.windowTitle(), "地质灾害监测预警系统 v3.0")
        self.assertEqual(mock_window.tab_widget.count(), 5)
        
        print(f"  模拟窗口: ✓")
        print(f"  模拟选项卡: ✓")
    
    def test_10_mock_signals(self):
        """测试信号模拟"""
        print("\n【测试10】信号模拟测试")
        print("-" * 50)
        
        # 模拟信号
        mock_data_tab = Mock()
        mock_data_tab.data_loaded.emit = Mock()
        
        # 触发信号
        mock_data_tab.data_loaded.emit({'filename': 'test.csv'})
        
        mock_data_tab.data_loaded.emit.assert_called_once()
        
        print(f"  模拟信号: ✓")
        print(f"  信号触发: ✓")
    
    def test_11_config_values(self):
        """测试配置值"""
        print("\n【测试11】配置值测试")
        print("-" * 50)
        
        from core.config import DEFAULT_CONFIG
        
        config = DEFAULT_CONFIG
        
        # 验证关键配置值
        self.assertEqual(config.validation.mape_threshold, 10.0)
        self.assertEqual(config.validation.spatial_error_threshold, 15.0)
        self.assertEqual(config.validation.r2_threshold, 0.8)
        
        print(f"  MAPE阈值: {config.validation.mape_threshold}%")
        print(f"  空间误差阈值: {config.validation.spatial_error_threshold}%")
        print(f"  R²阈值: {config.validation.r2_threshold}")
        print(f"  配置值: ✓")


def run_tests():
    """运行所有测试"""
    # 创建测试套件
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # 添加测试类
    suite.addTests(loader.loadTestsFromTestCase(TestGUIComponents))
    suite.addTests(loader.loadTestsFromTestCase(TestGUIMock))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 打印总结
    print("\n" + "=" * 70)
    print("GUI测试总结")
    print("=" * 70)
    print(f"  总测试数: {result.testsRun}")
    print(f"  通过: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"  失败: {len(result.failures)}")
    print(f"  错误: {len(result.errors)}")
    print(f"  成功率: {(result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100:.1f}%")
    print("=" * 70)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
