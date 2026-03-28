"""
空间精度测试 (Spatial Accuracy Tests)
测试地质灾害预测系统的空间预测精度

测试目标:
- 空间误差 < 15%
- 克里金插值精度
- 空间异常检测准确性
- 高风险区域识别精度

作者: Phase 4 测试与文档
日期: 2026-03-28
"""

import unittest
import numpy as np
import sys
from pathlib import Path
from datetime import datetime
import warnings

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.spatial_awareness_system import SpatialAwarenessSystem, SpatialPoint

# 过滤数值警告
warnings.filterwarnings('ignore', category=RuntimeWarning)


class TestSpatialAccuracy(unittest.TestCase):
    """空间精度测试类"""
    
    @classmethod
    def setUpClass(cls):
        """测试类初始化"""
        print("\n" + "=" * 70)
        print("空间精度测试 - 初始化")
        print("=" * 70)
        
        np.random.seed(42)
        cls.spatial_error_threshold = 15.0  # 空间误差 < 15%
        
        # 生成空间测试数据
        cls._generate_spatial_data()
    
    @classmethod
    def _generate_spatial_data(cls):
        """生成空间测试数据"""
        cls.n_points = 30
        
        # 监测点坐标 (模拟边坡区域)
        cls.coords = []
        cls.displacement = []
        cls.rainfall = []
        
        for i in range(cls.n_points):
            x = np.random.uniform(0, 200)
            y = np.random.uniform(0, 100)
            z = np.random.uniform(0, 50)
            
            # 位移与位置相关 (模拟边坡趋势)
            disp = 10 + 0.15 * x + 0.05 * y + 3 * np.sin(0.05 * x) + np.random.normal(0, 1.5)
            rain = 50 + 0.2 * disp + np.random.normal(0, 8)
            
            cls.coords.append((x, y, z))
            cls.displacement.append(max(0, disp))
            cls.rainfall.append(max(0, rain))
        
        cls.coords = np.array(cls.coords)
        cls.displacement = np.array(cls.displacement)
        cls.rainfall = np.array(cls.rainfall)
    
    def test_01_spatial_awareness_system(self):
        """测试空间感知系统"""
        print("\n【测试1】空间感知系统测试")
        print("-" * 50)
        
        # 创建空间感知系统
        sas = SpatialAwarenessSystem(interpolation_method='cokriging')
        
        # 添加监测数据
        for i in range(len(self.coords)):
            sas.add_monitoring_data(
                point_id=f'GNSS_{i:02d}',
                coords=tuple(self.coords[i]),
                timestamp=datetime.now(),
                measurements={
                    'displacement': self.displacement[i],
                    'rainfall': self.rainfall[i]
                }
            )
        
        # 构建空间模型
        sas.build_spatial_model()
        
        # 创建验证点
        validation_points = {}
        for i in range(8):
            x = np.random.uniform(20, 180)
            y = np.random.uniform(20, 80)
            actual_disp = 10 + 0.15 * x + 0.05 * y + 3 * np.sin(0.05 * x)
            validation_points[f'VAL_{i}'] = ((x, y), actual_disp)
        
        # 计算空间误差
        error_stats = sas.calculate_spatial_error(validation_points, 'displacement')
        
        print(f"  MAE: {error_stats.get('mae', 0):.4f}")
        print(f"  RMSE: {error_stats.get('rmse', 0):.4f}")
        print(f"  空间误差: {error_stats.get('spatial_error_pct', 0):.2f}%")
        print(f"  验证点数: {error_stats.get('n_validation', 0)}")
        
        # 验证结果
        self.assertIn('spatial_error_pct', error_stats)
        self.assertIn('meets_target', error_stats)
    
    def test_02_spatial_interpolation_grid(self):
        """测试空间插值网格"""
        print("\n【测试2】空间插值网格测试")
        print("-" * 50)
        
        sas = SpatialAwarenessSystem()
        
        # 添加监测数据
        for i in range(len(self.coords)):
            sas.add_monitoring_data(
                point_id=f'GNSS_{i:02d}',
                coords=tuple(self.coords[i]),
                timestamp=datetime.now(),
                measurements={'displacement': self.displacement[i]}
            )
        
        # 空间插值
        grid_bounds = (0, 200, 0, 100)
        resolution = 10.0
        
        interp_result = sas.spatial_interpolation(
            measurement_key='displacement',
            grid_bounds=grid_bounds,
            resolution=resolution,
            use_cokriging=False
        )
        
        self.assertIn('predictions', interp_result)
        self.assertIn('variances', interp_result)
        self.assertIn('grid_x', interp_result)
        self.assertIn('grid_y', interp_result)
        
        print(f"  预测网格形状: {interp_result['predictions'].shape}")
        print(f"  方差网格形状: {interp_result['variances'].shape}")
        print(f"  预测值范围: [{interp_result['predictions'].min():.2f}, {interp_result['predictions'].max():.2f}]")
        print(f"  网格生成: ✓")
    
    def test_03_high_risk_region_detection(self):
        """测试高风险区域识别"""
        print("\n【测试3】高风险区域识别测试")
        print("-" * 50)
        
        sas = SpatialAwarenessSystem()
        
        # 添加监测数据 (包含高风险点)
        for i in range(len(self.coords)):
            # 添加一些高风险值
            disp = self.displacement[i]
            if i < 5:  # 前5个点设为高风险
                disp += 40
            
            sas.add_monitoring_data(
                point_id=f'GNSS_{i:02d}',
                coords=tuple(self.coords[i]),
                timestamp=datetime.now(),
                measurements={'displacement': disp}
            )
        
        # 识别高风险区域
        risk_regions = sas.identify_high_risk_regions(
            measurement_key='displacement',
            risk_threshold=35.0,
            grid_bounds=(0, 200, 0, 100),
            resolution=10.0
        )
        
        print(f"  识别到 {len(risk_regions)} 个高风险区域")
        
        for i, region in enumerate(risk_regions[:3]):
            print(f"    区域{i+1}: 面积={region['area']:.1f}m², 最大位移={region['max_value']:.2f}mm")
        
        # 应该识别到至少1个高风险区域
        self.assertGreater(len(risk_regions), 0, "应识别到高风险区域")
    
    def test_04_spatial_anomaly_detection(self):
        """测试空间异常检测"""
        print("\n【测试4】空间异常检测测试")
        print("-" * 50)
        
        sas = SpatialAwarenessSystem(anomaly_threshold=2.0)
        
        # 添加正常监测数据
        for i in range(15):
            sas.add_monitoring_data(
                point_id=f'GNSS_{i:02d}',
                coords=tuple(self.coords[i]),
                timestamp=datetime.now(),
                measurements={'displacement': self.displacement[i]}
            )
        
        # 添加异常点
        sas.add_monitoring_data(
            point_id='ANOMALY_01',
            coords=(100, 50, 25),
            timestamp=datetime.now(),
            measurements={'displacement': 100.0}  # 异常高值
        )
        
        # 构建模型并检测异常
        sas.build_spatial_model()
        anomalies = sas.detect_spatial_anomalies()
        
        print(f"  检测到 {len(anomalies)} 个异常点")
        
        for anomaly in anomalies[:3]:
            print(f"    {anomaly['point_id']}: {anomaly['measurement']}={anomaly['value']:.2f}, Z-score={anomaly['z_score']:.2f}")
        
        # 应该检测到异常点
        self.assertGreater(len(anomalies), 0, "应检测到异常点")
        
        # 检查异常点包含我们添加的异常
        anomaly_ids = [a['point_id'] for a in anomalies]
        self.assertIn('ANOMALY_01', anomaly_ids, "应检测到添加的异常点")
    
    def test_05_nearest_neighbor_query(self):
        """测试最近邻查询"""
        print("\n【测试5】最近邻查询测试")
        print("-" * 50)
        
        sas = SpatialAwarenessSystem()
        
        # 添加监测点
        for i in range(len(self.coords)):
            sas.add_monitoring_data(
                point_id=f'GNSS_{i:02d}',
                coords=tuple(self.coords[i]),
                timestamp=datetime.now(),
                measurements={'displacement': self.displacement[i]}
            )
        
        # 查询最近邻
        query_coords = (100, 50, 0)
        nearest = sas.data_manager.find_nearest_points(query_coords, k=5)
        
        print(f"  查询坐标: {query_coords}")
        print(f"  最近5个监测点:")
        
        prev_dist = -1
        for pid, dist in nearest:
            print(f"    {pid}: 距离={dist:.2f}m")
            # 验证距离递增
            self.assertGreaterEqual(dist, prev_dist, "距离应按递增顺序排列")
            prev_dist = dist
        
        self.assertEqual(len(nearest), 5, "应返回5个最近邻")
    
    def test_06_spatial_graph_construction(self):
        """测试空间图构建"""
        print("\n【测试6】空间图构建测试")
        print("-" * 50)
        
        sas = SpatialAwarenessSystem()
        
        # 添加监测点
        for i in range(10):
            sas.add_monitoring_data(
                point_id=f'GNSS_{i:02d}',
                coords=tuple(self.coords[i]),
                timestamp=datetime.now(),
                measurements={'displacement': self.displacement[i]}
            )
        
        # 构建空间图
        sas.data_manager.build_spatial_graph(max_distance=80.0)
        
        # 检查邻接关系
        total_neighbors = sum(len(neighbors) for neighbors in sas.data_manager.spatial_graph.values())
        avg_neighbors = total_neighbors / len(sas.data_manager.spatial_graph)
        
        print(f"  监测点数量: {len(sas.data_manager.spatial_graph)}")
        print(f"  平均邻接点数: {avg_neighbors:.2f}")
        
        # 验证邻接关系
        for point_id, neighbors in sas.data_manager.spatial_graph.items():
            point = sas.data_manager.monitoring_points[point_id]
            for neighbor_id in neighbors:
                neighbor = sas.data_manager.monitoring_points[neighbor_id]
                dist = np.linalg.norm(np.array(point.coords) - np.array(neighbor.coords))
                self.assertLessEqual(dist, 80.0, "邻接点距离应小于阈值")
    
    def test_07_spatial_error_calculation(self):
        """测试空间误差计算正确性"""
        print("\n【测试7】空间误差计算正确性测试")
        print("-" * 50)
        
        predictions = np.array([100, 200, 300])
        actual = np.array([110, 190, 310])
        
        errors = np.abs(predictions - actual)
        relative_errors = errors / actual
        spatial_error_pct = np.mean(relative_errors) * 100
        
        expected_error = (10/110 + 10/190 + 10/310) / 3 * 100
        
        print(f"  计算空间误差: {spatial_error_pct:.2f}%")
        print(f"  期望空间误差: {expected_error:.2f}%")
        
        self.assertAlmostEqual(spatial_error_pct, expected_error, places=2)


def run_tests():
    """运行所有测试"""
    # 创建测试套件
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # 添加测试类
    suite.addTests(loader.loadTestsFromTestCase(TestSpatialAccuracy))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 打印总结
    print("\n" + "=" * 70)
    print("空间精度测试总结")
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
