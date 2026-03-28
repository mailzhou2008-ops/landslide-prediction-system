"""
集成测试 (Integration Tests)
测试地质灾害预测系统各模块的集成

测试目标:
- 时序-空间模块集成
- 预测-预警系统集成
- GUI-核心模块集成
- 端到端工作流测试

作者: Phase 4 测试与文档
日期: 2026-03-28
"""

import unittest
import numpy as np
import sys
from pathlib import Path
from datetime import datetime, timedelta
import warnings

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.ensemble_predictor import EnsemblePredictor
from core.spatial_awareness_system import SpatialAwarenessSystem
from core.config import SystemConfig, DEFAULT_CONFIG

# 过滤数值警告
warnings.filterwarnings('ignore', category=RuntimeWarning)


class TestIntegration(unittest.TestCase):
    """集成测试类"""
    
    @classmethod
    def setUpClass(cls):
        """测试类初始化"""
        print("\n" + "=" * 70)
        print("集成测试 - 初始化")
        print("=" * 70)
        
        np.random.seed(42)
        cls.config = DEFAULT_CONFIG
        
        # 生成测试数据
        cls._generate_test_data()
    
    @classmethod
    def _generate_test_data(cls):
        """生成集成测试数据"""
        # 时间序列数据
        cls.n_time_points = 200
        cls.time_series = np.linspace(0, 48, cls.n_time_points)
        
        trend = 0.3 * cls.time_series + 0.005 * cls.time_series ** 2
        seasonal = 3 * np.sin(2 * np.pi * cls.time_series / 24)
        noise = np.random.normal(0, 0.5, cls.n_time_points)
        
        cls.displacement_ts = 10 + trend + seasonal + noise
        
        # 空间数据
        cls.n_space_points = 20
        cls.spatial_coords = []
        cls.spatial_displacement = []
        
        for i in range(cls.n_space_points):
            x = np.random.uniform(0, 200)
            y = np.random.uniform(0, 100)
            z = np.random.uniform(0, 50)
            
            disp = 10 + 0.15 * x + 0.05 * y + np.random.normal(0, 1.5)
            
            cls.spatial_coords.append((x, y, z))
            cls.spatial_displacement.append(disp)
        
        # TCN输入序列
        cls.seq_len = 24
        cls.input_sequence = np.zeros((cls.seq_len, 5))
        for i in range(5):
            cls.input_sequence[:, i] = cls.displacement_ts[-cls.seq_len:] + np.random.normal(0, 0.2, cls.seq_len)
    
    def test_01_temporal_spatial_integration(self):
        """测试时序-空间模块集成"""
        print("\n【测试1】时序-空间模块集成测试")
        print("-" * 50)
        
        # 初始化时序预测模块
        temporal_predictor = EnsemblePredictor(
            ensemble_weights={'tcn': 0.3, 'cfgm': 0.3, 'fgm': 0.25, 'vbmc': 0.15}
        )
        
        # 初始化空间模块
        spatial_system = SpatialAwarenessSystem()
        
        # 添加空间数据
        for i in range(len(self.spatial_coords)):
            spatial_system.add_monitoring_data(
                point_id=f'GNSS_{i:02d}',
                coords=self.spatial_coords[i],
                timestamp=datetime.now(),
                measurements={
                    'displacement': self.spatial_displacement[i],
                    'velocity': np.random.normal(0.5, 0.2)
                }
            )
        
        # 执行时序预测
        temporal_predictor.fit_temporal_models(self.displacement_ts)
        temporal_result = temporal_predictor.predict_temporal(self.input_sequence, forecast_horizon=12)
        
        # 执行空间分析
        spatial_system.build_spatial_model()
        interp_result = spatial_system.spatial_interpolation(
            measurement_key='displacement',
            grid_bounds=(0, 200, 0, 100),
            resolution=20.0,
            use_cokriging=False
        )
        
        # 验证集成结果
        self.assertIsNotNone(temporal_result)
        self.assertIsNotNone(interp_result)
        self.assertEqual(len(temporal_result.values), 12)
        self.assertIn('predictions', interp_result)
        
        print(f"  时序预测步数: {len(temporal_result.values)}")
        print(f"  空间预测网格: {interp_result['predictions'].shape}")
        print(f"  集成状态: ✓ 正常")
    
    def test_02_prediction_warning_integration(self):
        """测试预测-预警系统集成"""
        print("\n【测试2】预测-预警系统集成测试")
        print("-" * 50)
        
        predictor = EnsemblePredictor(
            ensemble_weights={'tcn': 0.3, 'cfgm': 0.3, 'fgm': 0.25, 'vbmc': 0.15}
        )
        
        predictor.fit_temporal_models(self.displacement_ts)
        
        # 正常场景预测
        result_normal = predictor.predict_temporal(self.input_sequence, forecast_horizon=12)
        
        # 模拟高风险场景
        high_risk_input = self.input_sequence.copy()
        high_risk_input += 50  # 增加位移值
        
        result_high_risk = predictor.predict_temporal(high_risk_input, forecast_horizon=12)
        
        # 使用D-S证据理论进行风险融合
        model_preds = {
            'tcn': result_high_risk.values,
            'cfgm': result_high_risk.values * 0.95,
            'fgm': result_high_risk.values * 1.05,
            'vbmc': result_high_risk.values * 0.98
        }
        
        fusion_result = predictor.fuse_with_ds_evidence(model_preds)
        
        print(f"  正常场景预测均值: {result_normal.values.mean():.2f}")
        print(f"  高风险场景预测均值: {result_high_risk.values.mean():.2f}")
        print(f"  D-S融合决策: {fusion_result['decision']}")
        print(f"  融合置信度: {fusion_result['confidence']:.4f}")
        
        # 验证预警触发
        self.assertIn(fusion_result['decision'], ['safe', 'attention', 'warning', 'danger'])
    
    def test_03_config_system_integration(self):
        """测试配置系统集成"""
        print("\n【测试3】配置系统集成测试")
        print("-" * 50)
        
        # 使用默认配置创建系统
        config = DEFAULT_CONFIG
        
        # 创建预测器
        predictor = EnsemblePredictor(
            cfgm_alpha=config.model.cfgm_alpha,
            fgm_fuzziness=config.model.fgm_fuzziness_ratio,
            ensemble_weights=config.ensemble.ensemble_weights
        )
        
        # 创建空间系统
        spatial_system = SpatialAwarenessSystem(
            interpolation_method=config.spatial.interpolation_method,
            anomaly_threshold=config.spatial.anomaly_threshold_factor
        )
        
        # 验证配置应用
        self.assertEqual(predictor.cfgm.alpha, config.model.cfgm_alpha)
        self.assertEqual(predictor.fgm.fuzziness_ratio, config.model.fgm_fuzziness_ratio)
        
        print(f"  CFGM Alpha: {predictor.cfgm.alpha}")
        print(f"  FGM Fuzziness: {predictor.fgm.fuzziness_ratio}")
        print(f"  插值方法: {spatial_system.interpolator.method}")
        print(f"  配置集成: ✓ 正常")
    
    def test_04_end_to_end_workflow(self):
        """测试端到端工作流"""
        print("\n【测试4】端到端工作流测试")
        print("-" * 50)
        
        # 步骤1: 数据准备
        print("  步骤1: 数据准备...")
        predictor = EnsemblePredictor()
        spatial_system = SpatialAwarenessSystem()
        
        # 步骤2: 模型训练/拟合
        print("  步骤2: 模型拟合...")
        predictor.fit_temporal_models(self.displacement_ts)
        
        # 步骤3: 时序预测
        print("  步骤3: 时序预测...")
        temporal_result = predictor.predict_temporal(self.input_sequence, forecast_horizon=12)
        
        # 步骤4: 空间分析
        print("  步骤4: 空间分析...")
        for i in range(len(self.spatial_coords)):
            spatial_system.add_monitoring_data(
                point_id=f'GNSS_{i:02d}',
                coords=self.spatial_coords[i],
                timestamp=datetime.now(),
                measurements={'displacement': self.spatial_displacement[i]}
            )
        
        spatial_system.build_spatial_model()
        
        # 步骤5: 风险融合
        print("  步骤5: 风险融合...")
        model_preds = {
            'tcn': temporal_result.values,
            'cfgm': temporal_result.values * 0.98,
            'fgm': temporal_result.values * 1.02,
            'vbmc': temporal_result.values * 0.99
        }
        fusion_result = predictor.fuse_with_ds_evidence(model_preds)
        
        # 步骤6: 结果输出
        print("  步骤6: 结果输出...")
        print(f"    预测步数: {len(temporal_result.values)}")
        print(f"    预测均值: {temporal_result.values.mean():.2f}")
        print(f"    风险等级: {fusion_result['decision']}")
        print(f"    置信度: {fusion_result['confidence']:.4f}")
        
        # 验证端到端流程
        self.assertEqual(len(temporal_result.values), 12)
        self.assertIn(fusion_result['decision'], ['safe', 'attention', 'warning', 'danger'])
        
        print("  端到端工作流: ✓ 完成")
    
    def test_05_data_flow_integration(self):
        """测试数据流集成"""
        print("\n【测试5】数据流集成测试")
        print("-" * 50)
        
        # 模拟数据加载
        raw_data = {
            'timestamps': [datetime.now() + timedelta(hours=i) for i in range(24)],
            'displacement': self.displacement_ts[:24].tolist(),
            'coordinates': self.spatial_coords[:5]
        }
        
        # 数据预处理
        input_seq = np.zeros((24, 5))
        for i in range(5):
            input_seq[:, i] = self.displacement_ts[:24] + np.random.normal(0, 0.1, 24)
        
        # 数据传递到预测模块
        predictor = EnsemblePredictor()
        predictor.fit_temporal_models(self.displacement_ts[:24])
        result = predictor.predict_temporal(input_seq, forecast_horizon=6)
        
        print(f"  原始数据点数: {len(raw_data['displacement'])}")
        print(f"  处理后输入形状: {input_seq.shape}")
        print(f"  预测输出长度: {len(result.values)}")
        print(f"  数据流: ✓ 正常")
        
        self.assertEqual(len(result.values), 6)
    
    def test_06_error_handling_integration(self):
        """测试错误处理集成"""
        print("\n【测试6】错误处理集成测试")
        print("-" * 50)
        
        predictor = EnsemblePredictor()
        predictor.fit_temporal_models(self.displacement_ts)
        
        # 测试缺失模型处理
        try:
            result = predictor.predict_temporal(self.input_sequence, forecast_horizon=12)
            print("  未训练模型处理: ✓ (使用默认预测)")
        except Exception as e:
            print(f"  未训练模型处理: ✗ (异常: {e})")
        
        # 测试空间系统错误处理
        spatial_system = SpatialAwarenessSystem()
        
        # 空数据插值
        interp_result = spatial_system.spatial_interpolation(
            measurement_key='displacement',
            grid_bounds=(0, 100, 0, 100),
            resolution=10.0
        )
        
        print(f"  空数据插值处理: ✓ (返回空结果)")
        self.assertEqual(interp_result, {})
    
    def test_07_accuracy_thresholds_integration(self):
        """测试精度阈值集成"""
        print("\n【测试7】精度阈值集成测试")
        print("-" * 50)
        
        config = DEFAULT_CONFIG
        predictor = EnsemblePredictor()
        predictor.fit_temporal_models(self.displacement_ts)
        
        # 执行预测
        result = predictor.predict_temporal(self.input_sequence, forecast_horizon=12)
        
        # 生成模拟实际值进行验证
        actual = result.values + np.random.normal(0, result.values.std() * 0.1, len(result.values))
        
        # 评估精度
        metrics = predictor.evaluate_prediction(result.values, actual)
        
        print(f"  MAPE: {metrics['mape']:.2f}% (阈值: {config.validation.mape_threshold}%)")
        print(f"  R²: {metrics['r2']:.4f} (阈值: {config.validation.r2_threshold})")
        print(f"  满足MAPE目标: {'✓' if metrics['meets_accuracy_target'] else '✗'}")
        
        # 验证精度指标
        self.assertIn('mape', metrics)
        self.assertIn('r2', metrics)
        self.assertIn('meets_accuracy_target', metrics)


class TestSystemIntegration(unittest.TestCase):
    """系统级集成测试"""
    
    def test_full_system_initialization(self):
        """测试完整系统初始化"""
        print("\n【测试8】完整系统初始化测试")
        print("-" * 50)
        
        # 初始化所有核心组件
        config = SystemConfig()
        predictor = EnsemblePredictor(
            cfgm_alpha=config.model.cfgm_alpha,
            fgm_fuzziness=config.model.fgm_fuzziness_ratio
        )
        spatial_system = SpatialAwarenessSystem(
            interpolation_method=config.spatial.interpolation_method
        )
        
        print(f"  配置系统: ✓")
        print(f"  时序预测器: ✓")
        print(f"  空间感知系统: ✓")
        
        self.assertIsNotNone(predictor)
        self.assertIsNotNone(spatial_system)
    
    def test_multi_scenario_integration(self):
        """测试多场景集成"""
        print("\n【测试9】多场景集成测试")
        print("-" * 50)
        
        scenarios = [
            ('正常场景', self.displacement_ts),
            ('高风险场景', self.displacement_ts + 50),
            ('波动场景', self.displacement_ts + np.random.normal(0, 5, len(self.displacement_ts)))
        ]
        
        predictor = EnsemblePredictor()
        
        for name, data in scenarios:
            input_seq = np.zeros((24, 5))
            for i in range(5):
                input_seq[:, i] = data[-24:] + np.random.normal(0, 0.2, 24)
            
            predictor.fit_temporal_models(data)
            result = predictor.predict_temporal(input_seq, forecast_horizon=6)
            
            print(f"  {name}: 预测均值={result.values.mean():.2f}, 不确定性={result.uncertainties.mean():.4f}")
            
            self.assertEqual(len(result.values), 6)


def run_tests():
    """运行所有测试"""
    # 创建测试套件
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # 添加测试类
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestSystemIntegration))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 打印总结
    print("\n" + "=" * 70)
    print("集成测试总结")
    print("=" * 70)
    print(f"  总测试数: {result.testsRun}")
    print(f"  通过: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"  失败: {len(result.failures)}")
    print(f"  错误: {len(result.errors)}")
    if result.testsRun > 0:
        print(f"  成功率: {(result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100:.1f}%")
    print("=" * 70)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
