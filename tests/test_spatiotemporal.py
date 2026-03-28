"""
时空联合测试 (Spatiotemporal Tests)
测试地质灾害预测系统的时空一体化预测能力

测试目标:
- 空间邻接矩阵构建正确性
- STGCN模型功能正常
- 时空预测精度
- 地质识别置信度 > 0.7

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

from core.spatial.spatial_graph import SpatialGraphBuilder, MultiScaleSpatialGraph
from core.spatial.geological_identification import (
    RockProperties, RockTypeClassifier, RandomForestRockClassifier,
    LandslideIdentifier, StratigraphicIdentifier
)
from core.spatial.constrained_random_field import (
    GeologicallyConstrainedRandomField, ExponentialCovariance
)
from core.models.stgcn_model import STGCNModel, STGCNPredictor
from core.models.tcn_model import TCNModel

# 过滤数值警告
warnings.filterwarnings('ignore', category=RuntimeWarning)


class TestSpatialGraph(unittest.TestCase):
    """空间图构建测试类"""
    
    @classmethod
    def setUpClass(cls):
        """测试类初始化"""
        print("\n" + "=" * 70)
        print("空间图构建测试 - 初始化")
        print("=" * 70)
        
        np.random.seed(42)
        
        # 生成测试监测点坐标
        cls.n_nodes = 10
        cls.coordinates = np.array([
            [0, 0], [20, 5], [40, 10], [60, 15], [80, 20],
            [10, 30], [30, 35], [50, 40], [70, 45], [90, 50]
        ])
    
    def test_01_gaussian_adjacency(self):
        """测试高斯核邻接矩阵构建"""
        print("\n【空间测试1】高斯核邻接矩阵构建")
        print("-" * 50)
        
        builder = SpatialGraphBuilder(distance_threshold=100.0, sigma=30.0)
        adj = builder.build_from_coordinates(self.coordinates, method='gaussian')
        
        print(f"  节点数: {self.n_nodes}")
        print(f"  邻接矩阵形状: {adj.shape}")
        print(f"  非零元素数: {np.sum(adj > 0)}")
        print(f"  对称性检查: {'✓' if np.allclose(adj, adj.T) else '✗'}")
        
        self.assertEqual(adj.shape, (self.n_nodes, self.n_nodes))
        self.assertTrue(np.allclose(adj, adj.T))  # 对称
        self.assertTrue(np.all(adj >= 0))  # 非负
        self.assertEqual(np.sum(np.diag(adj) > 0), 0)  # 无自环
    
    def test_02_knn_adjacency(self):
        """测试KNN邻接矩阵构建"""
        print("\n【空间测试2】KNN邻接矩阵构建")
        print("-" * 50)
        
        k = 3
        builder = SpatialGraphBuilder(distance_threshold=100.0, k_nearest=k)
        adj = builder.build_from_coordinates(self.coordinates, method='knn')
        
        # 检查每个节点的度数
        degrees = np.sum(adj > 0, axis=1)
        
        print(f"  K值: {k}")
        print(f"  各节点度数: {degrees}")
        print(f"  平均度数: {degrees.mean():.2f}")
        print(f"  最大度数: {degrees.max()}")
        
        self.assertTrue(np.all(degrees <= k * 2))  # 无向图，每个节点最多2k邻居
    
    def test_03_delaunay_adjacency(self):
        """测试Delaunay三角剖分邻接矩阵"""
        print("\n【空间测试3】Delaunay三角剖分邻接矩阵")
        print("-" * 50)
        
        builder = SpatialGraphBuilder(distance_threshold=100.0)
        adj = builder.build_from_coordinates(self.coordinates, method='delaunay')
        
        stats = builder.get_graph_statistics()
        
        print(f"  节点数: {stats['n_nodes']}")
        print(f"  边数: {stats['n_edges']}")
        print(f"  平均度数: {stats['avg_degree']:.2f}")
        print(f"  图密度: {stats['density']:.4f}")
        print(f"  是否连通: {stats['is_connected']}")
        
        self.assertEqual(stats['n_nodes'], self.n_nodes)
        self.assertTrue(stats['is_connected'])
    
    def test_04_geological_similarity(self):
        """测试地质相似性邻接矩阵"""
        print("\n【空间测试4】地质相似性邻接矩阵")
        print("-" * 50)
        
        # 模拟地质特征
        geological_features = np.random.rand(self.n_nodes, 5)
        
        builder = SpatialGraphBuilder(distance_threshold=100.0, sigma=30.0)
        adj = builder.build_from_geological_similarity(
            self.coordinates, geological_features,
            coord_weight=0.5, feature_weight=0.5
        )
        
        print(f"  地质特征维度: {geological_features.shape[1]}")
        print(f"  非零元素数: {np.sum(adj > 0)}")
        print(f"  平均边权重: {adj[adj > 0].mean():.4f}")
        
        self.assertEqual(adj.shape, (self.n_nodes, self.n_nodes))
        self.assertTrue(np.all(adj >= 0))
    
    def test_05_multiscale_graph(self):
        """测试多尺度空间图"""
        print("\n【空间测试5】多尺度空间图")
        print("-" * 50)
        
        multi_scale = MultiScaleSpatialGraph(
            scales=[50.0, 100.0, 200.0],
            sigma_ratios=[0.5, 1.0, 2.0]
        )
        graphs = multi_scale.build(self.coordinates)
        
        print(f"  尺度数量: {len(graphs)}")
        for i, (scale, adj) in enumerate(zip(multi_scale.scales, graphs)):
            print(f"  尺度 {i+1} (阈值={scale}m): 非零元素={np.sum(adj > 0)}")
        
        # 融合
        fused_adj = multi_scale.get_fused_adjacency(weights=[0.2, 0.5, 0.3])
        print(f"  融合后非零元素: {np.sum(fused_adj > 0)}")
        
        self.assertEqual(len(graphs), 3)
        self.assertEqual(fused_adj.shape, (self.n_nodes, self.n_nodes))


class TestSTGCNModel(unittest.TestCase):
    """STGCN模型测试类"""
    
    @classmethod
    def setUpClass(cls):
        """测试类初始化"""
        print("\n" + "=" * 70)
        print("STGCN模型测试 - 初始化")
        print("=" * 70)
        
        np.random.seed(42)
        
        cls.n_nodes = 10
        cls.in_channels = 5
        cls.out_channels = 1
        cls.seq_len = 24
        cls.horizon = 12
        cls.batch_size = 4
        
        # 创建邻接矩阵
        builder = SpatialGraphBuilder(distance_threshold=100.0, sigma=30.0)
        coordinates = np.random.rand(cls.n_nodes, 2) * 100
        cls.adj_matrix = builder.build_from_coordinates(coordinates, method='gaussian')
    
    def test_01_model_creation(self):
        """测试STGCN模型创建"""
        print("\n【STGCN测试1】模型创建")
        print("-" * 50)
        
        model = STGCNModel(
            num_nodes=self.n_nodes,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            adj_matrix=self.adj_matrix,
            hidden_channels=[32, 32, 32],
            horizon=self.horizon
        )
        
        print(f"  节点数: {self.n_nodes}")
        print(f"  输入通道: {self.in_channels}")
        print(f"  输出通道: {self.out_channels}")
        print(f"  预测步数: {self.horizon}")
        
        self.assertIsNotNone(model)
    
    def test_02_forward_pass(self):
        """测试前向传播"""
        print("\n【STGCN测试2】前向传播")
        print("-" * 50)
        
        model = STGCNModel(
            num_nodes=self.n_nodes,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            adj_matrix=self.adj_matrix,
            hidden_channels=[32, 32, 32],
            horizon=self.horizon
        )
        
        # 创建输入
        x = np.random.randn(self.batch_size, self.seq_len, self.n_nodes, self.in_channels)
        x_tensor = x.transpose(0, 3, 2, 1)  # [batch, C, N, T]
        
        import torch
        x_tensor = torch.FloatTensor(x_tensor)
        
        # 前向传播
        output = model(x_tensor)
        
        print(f"  输入形状: {x.shape}")
        print(f"  输出形状: {output.shape}")
        print(f"  预期输出: [batch={self.batch_size}, horizon={self.horizon}, N={self.n_nodes}, out={self.out_channels}]")
        
        self.assertEqual(output.shape, (self.batch_size, self.horizon, self.n_nodes, self.out_channels))
    
    def test_03_predictor(self):
        """测试STGCN预测器"""
        print("\n【STGCN测试3】预测器")
        print("-" * 50)
        
        predictor = STGCNPredictor(
            num_nodes=self.n_nodes,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            adj_matrix=self.adj_matrix
        )
        
        # 创建输入数据
        input_data = np.random.randn(self.batch_size, self.seq_len, self.n_nodes, self.in_channels)
        
        # 预测
        predictions = predictor.predict(input_data)
        
        print(f"  输入数据形状: {input_data.shape}")
        print(f"  预测输出形状: {predictions.shape}")
        print(f"  预测值范围: [{predictions.min():.3f}, {predictions.max():.3f}]")
        
        self.assertEqual(predictions.shape, (self.batch_size, self.horizon, self.n_nodes, self.out_channels))
    
    def test_04_uncertainty_estimation(self):
        """测试不确定性估计"""
        print("\n【STGCN测试4】不确定性估计")
        print("-" * 50)
        
        predictor = STGCNPredictor(
            num_nodes=self.n_nodes,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            adj_matrix=self.adj_matrix
        )
        
        input_data = np.random.randn(1, self.seq_len, self.n_nodes, self.in_channels)
        
        pred, unc = predictor.predict(input_data, return_uncertainty=True)
        
        print(f"  预测形状: {pred.shape}")
        print(f"  不确定性形状: {unc.shape}")
        print(f"  平均不确定性: {unc.mean():.4f}")
        
        self.assertEqual(pred.shape, (1, self.horizon, self.n_nodes, self.out_channels))
        self.assertEqual(unc.shape, (1, self.horizon, self.n_nodes, self.out_channels))
        self.assertTrue(np.all(unc >= 0))


class TestGeologicalIdentification(unittest.TestCase):
    """地质识别测试类"""
    
    @classmethod
    def setUpClass(cls):
        """测试类初始化"""
        print("\n" + "=" * 70)
        print("地质识别测试 - 初始化")
        print("=" * 70)
        
        np.random.seed(42)
    
    def test_01_rock_type_classifier(self):
        """测试岩性分类器"""
        print("\n【地质测试1】岩性分类器")
        print("-" * 50)
        
        classifier = RockTypeClassifier(method='rule_based')
        
        # 测试花岗岩
        granite_props = RockProperties(
            density=2.65,
            porosity=0.01,
            compressive_strength=150,
            elastic_modulus=50,
            wave_velocity_p=5500
        )
        
        rock_type, confidence = classifier.classify(granite_props)
        
        print(f"  测试岩石: 花岗岩")
        print(f"  识别结果: {rock_type.value}")
        print(f"  置信度: {confidence:.4f}")
        
        self.assertEqual(rock_type.value, "花岗岩")
        self.assertGreater(confidence, 0.5)
    
    def test_02_random_forest_classifier(self):
        """测试随机森林分类器"""
        print("\n【地质测试2】随机森林分类器")
        print("-" * 50)
        
        try:
            rf_classifier = RandomForestRockClassifier(
                n_estimators=50,
                max_depth=10,
                random_state=42
            )
            
            # 训练
            rf_classifier.fit()
            
            # 测试
            test_props = RockProperties(
                density=2.65,
                porosity=0.01,
                compressive_strength=150,
                tensile_strength=10,
                elastic_modulus=50,
                poisson_ratio=0.25,
                cohesion=15,
                friction_angle=35,
                wave_velocity_p=5500,
                wave_velocity_s=3200
            )
            
            rock_type, confidence = rf_classifier.classify(test_props)
            
            print(f"  识别结果: {rock_type.value}")
            print(f"  置信度: {confidence:.4f}")
            print(f"  置信度>0.7: {'✓' if confidence > 0.7 else '✗'}")
            
            # 评估
            metrics = rf_classifier.evaluate_classifier()
            print(f"  分类器精度: {metrics.get('accuracy', 'N/A')}")
            print(f"  平均置信度: {metrics.get('avg_confidence', 'N/A')}")
            
            # 验证置信度 > 0.7
            self.assertGreater(confidence, 0.7, "地质识别置信度应大于0.7")
            
        except ImportError:
            print("  scikit-learn未安装，跳过随机森林测试")
            self.skipTest("scikit-learn未安装")
    
    def test_03_landslide_identification(self):
        """测试滑坡识别"""
        print("\n【地质测试3】滑坡识别")
        print("-" * 50)
        
        identifier = LandslideIdentifier()
        
        # 模拟DEM数据
        x = np.linspace(0, 100, 50)
        y = np.linspace(0, 100, 50)
        X, Y = np.meshgrid(x, y)
        Z = 100 - 0.5 * X + 10 * np.sin(0.1 * Y) + np.random.normal(0, 1, X.shape)
        
        features = identifier.identify_from_dem(Z, slope_threshold=20)
        
        print(f"  识别潜在滑坡区域数量: {len(features)}")
        
        self.assertIsInstance(features, list)
        if features:
            self.assertGreater(features[0].confidence, 0)
    
    def test_04_stratigraphic_identification(self):
        """测试地层识别"""
        print("\n【地质测试4】地层识别")
        print("-" * 50)
        
        stratigraphy = StratigraphicIdentifier()
        
        # 模拟钻孔数据
        depths = np.linspace(0, 50, 50)
        properties = []
        for d in depths:
            if d < 5:
                props = RockProperties(density=1.8, compressive_strength=0.1, wave_velocity_p=800)
            elif d < 15:
                props = RockProperties(density=2.3, compressive_strength=10, wave_velocity_p=2000)
            elif d < 30:
                props = RockProperties(density=2.5, compressive_strength=40, wave_velocity_p=3500)
            else:
                props = RockProperties(density=2.65, compressive_strength=80, wave_velocity_p=5000)
            properties.append(props)
        
        layers = stratigraphy.identify_layers_from_borehole(depths, properties)
        
        print(f"  识别地层数: {len(layers)}")
        for layer in layers:
            print(f"    层{layer['layer_id']}: {layer['rock_type'].value}, "
                  f"置信度 {layer['confidence']:.2f}")
        
        self.assertGreater(len(layers), 0)


class TestGeologicallyConstrainedField(unittest.TestCase):
    """地质约束随机场测试类"""
    
    @classmethod
    def setUpClass(cls):
        """测试类初始化"""
        print("\n" + "=" * 70)
        print("地质约束随机场测试 - 初始化")
        print("=" * 70)
        
        np.random.seed(42)
    
    def test_01_creation(self):
        """测试地质约束随机场创建"""
        print("\n【约束场测试1】地质约束随机场创建")
        print("-" * 50)
        
        cov_model = ExponentialCovariance(variance=1.0, correlation_length=10.0)
        
        gcrf = GeologicallyConstrainedRandomField(
            covariance_model=cov_model,
            mean=30.0,
            grid_size=(50, 50),
            grid_extent=((0, 100), (0, 100))
        )
        
        print(f"  网格尺寸: (50, 50)")
        print(f"  均值: 30.0")
        print(f"  方差: 1.0")
        
        self.assertIsNotNone(gcrf)
    
    def test_02_lithology_constraint(self):
        """测试岩性分区约束"""
        print("\n【约束场测试2】岩性分区约束")
        print("-" * 50)
        
        cov_model = ExponentialCovariance(variance=1.0, correlation_length=10.0)
        
        gcrf = GeologicallyConstrainedRandomField(
            covariance_model=cov_model,
            mean=30.0,
            grid_size=(50, 50),
            grid_extent=((0, 100), (0, 100))
        )
        
        # 添加岩性分区
        zone_polygon = np.array([[10, 10], [40, 10], [40, 40], [10, 40]])
        gcrf.add_lithology_zone(zone_polygon, zone_mean=50.0, zone_variance=5.0)
        
        # 生成随机场
        field = gcrf.generate_geologically_constrained(n_realizations=1, seed=42)
        
        print(f"  随机场形状: {field.shape}")
        print(f"  全局均值: {field.mean():.2f}")
        print(f"  全局标准差: {field.std():.2f}")
        
        self.assertEqual(field.shape, (50, 50))
    
    def test_03_stratigraphic_constraint(self):
        """测试地层边界约束"""
        print("\n【约束场测试3】地层边界约束")
        print("-" * 50)
        
        cov_model = ExponentialCovariance(variance=1.0, correlation_length=10.0)
        
        gcrf = GeologicallyConstrainedRandomField(
            covariance_model=cov_model,
            mean=30.0,
            grid_size=(50, 50),
            grid_extent=((0, 100), (0, 100))
        )
        
        # 添加地层边界
        boundary_points = np.array([[0, 50], [25, 45], [50, 50], [75, 55], [100, 50]])
        gcrf.add_stratigraphic_boundary(boundary_points, boundary_value=35.0)
        
        # 生成随机场
        field = gcrf.generate_geologically_constrained(n_realizations=1, seed=42)
        
        print(f"  随机场形状: {field.shape}")
        print(f"  边界约束点数: {len(boundary_points)}")
        
        self.assertEqual(field.shape, (50, 50))


class TestTCNReceptiveField(unittest.TestCase):
    """TCN感受野测试类"""
    
    @classmethod
    def setUpClass(cls):
        """测试类初始化"""
        print("\n" + "=" * 70)
        print("TCN感受野测试 - 初始化")
        print("=" * 70)
    
    def test_01_receptive_field_calculation(self):
        """测试感受野计算"""
        print("\n【TCN测试1】感受野计算")
        print("-" * 50)
        
        model = TCNModel(
            input_size=5,
            output_size=1,
            num_channels=[64, 64, 64, 64, 64, 64],  # 6层
            kernel_size=3,
            horizon=60
        )
        
        rf = model.get_receptive_field()
        
        print(f"  层数: 6")
        print(f"  卷积核大小: 3")
        print(f"  感受野: {rf}")
        print(f"  预期感受野: 127")
        print(f"  感受野验证 (>=120): {'✓ 通过' if rf >= 120 else '✗ 失败'}")
        
        self.assertEqual(rf, 127)
        self.assertTrue(model.validate_receptive_field(120))
    
    def test_02_different_layers(self):
        """测试不同层数的感受野"""
        print("\n【TCN测试2】不同层数的感受野")
        print("-" * 50)
        
        for n_layers in [4, 5, 6, 7]:
            model = TCNModel(
                input_size=5,
                output_size=1,
                num_channels=[64] * n_layers,
                kernel_size=3,
                horizon=60
            )
            rf = model.get_receptive_field()
            meets = "✓" if rf >= 120 else "✗"
            print(f"  {n_layers}层: 感受野={rf}, 满足>=120: {meets}")
        
        # 6层及以上应满足>=120
        model_6 = TCNModel(
            input_size=5,
            output_size=1,
            num_channels=[64] * 6,
            kernel_size=3,
            horizon=60
        )
        self.assertTrue(model_6.validate_receptive_field(120))


class TestSpatiotemporalIntegration(unittest.TestCase):
    """时空一体化测试类"""
    
    @classmethod
    def setUpClass(cls):
        """测试类初始化"""
        print("\n" + "=" * 70)
        print("时空一体化测试 - 初始化")
        print("=" * 70)
        
        np.random.seed(42)
        
        cls.n_nodes = 10
        cls.seq_len = 24
        cls.horizon = 12
        cls.in_channels = 5
    
    def test_01_spatiotemporal_prediction(self):
        """测试时空一体化预测"""
        print("\n【时空测试1】时空一体化预测")
        print("-" * 50)
        
        from core.ensemble_predictor import EnsemblePredictor
        
        # 创建空间邻接矩阵
        builder = SpatialGraphBuilder(distance_threshold=100.0, sigma=30.0)
        coordinates = np.random.rand(self.n_nodes, 2) * 100
        adj_matrix = builder.build_from_coordinates(coordinates, method='gaussian')
        
        # 初始化集成预测器
        predictor = EnsemblePredictor(
            tcn_model_path=None,
            cfgm_alpha=0.5,
            fgm_fuzziness=0.1
        )
        
        # 准备时空数据
        spatial_data = np.random.rand(self.n_nodes, 3)  # 空间特征
        temporal_data = np.random.randn(self.seq_len, self.n_nodes, self.in_channels)
        
        # 时空预测
        result = predictor.predict_spatiotemporal(
            spatial_data, temporal_data, adj_matrix,
            forecast_horizon=self.horizon
        )
        
        print(f"  监测点数: {self.n_nodes}")
        print(f"  预测步数: {self.horizon}")
        print(f"  时空预测形状: {result['spatial_predictions'].shape}")
        print(f"  空间一致性: {result['spatial_consistency']:.4f}")
        print(f"  时间一致性: {result['temporal_consistency']:.4f}")
        
        self.assertEqual(result['spatial_predictions'].shape, (self.horizon, self.n_nodes))
        self.assertGreaterEqual(result['spatial_consistency'], 0)
        self.assertLessEqual(result['spatial_consistency'], 1)


def run_tests():
    """运行所有测试"""
    # 创建测试套件
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # 添加测试类
    suite.addTests(loader.loadTestsFromTestCase(TestSpatialGraph))
    suite.addTests(loader.loadTestsFromTestCase(TestSTGCNModel))
    suite.addTests(loader.loadTestsFromTestCase(TestGeologicalIdentification))
    suite.addTests(loader.loadTestsFromTestCase(TestGeologicallyConstrainedField))
    suite.addTests(loader.loadTestsFromTestCase(TestTCNReceptiveField))
    suite.addTests(loader.loadTestsFromTestCase(TestSpatiotemporalIntegration))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 打印总结
    print("\n" + "=" * 70)
    print("时空联合测试总结")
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
