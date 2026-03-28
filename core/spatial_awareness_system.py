"""
空间感知系统 (Spatial Awareness System)
地质灾害监测预警的空间分析与感知模块

核心功能:
- 多源空间数据融合
- 地质体空间关系分析
- 空间异常检测
- 时空一体化建模
- 空间预测与插值

集成Phase 1空间算法:
- 协克里金插值 (Cokriging)
- 约束随机场 (Constrained Random Field)
- 地质识别 (Geological Identification)
- 贝叶斯网络空间推理

作者: Phase 2 集成预测系统
日期: 2026-03-28
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Union, Callable
from dataclasses import dataclass
from scipy.spatial.distance import cdist
from scipy.spatial import Delaunay, ConvexHull
from scipy.interpolate import griddata
import warnings
from datetime import datetime

# 导入Phase 1空间模块
import sys
sys.path.insert(0, '/root/.openclaw/workspace/landslide_prediction_system')

from core.spatial.cokriging_interpolator import (
    CokrigingInterpolator, OrdinaryKriging,
    SphericalVariogram, ExponentialVariogram, GaussianVariogram
)
from core.spatial.geological_identification import (
    LandslideIdentifier, GeologicalFeature,
    RockTypeClassifier, RockProperties
)


@dataclass
class SpatialPoint:
    """空间点数据类"""
    point_id: str
    coords: Tuple[float, float, float]  # (x, y, z)
    timestamp: datetime
    measurements: Dict[str, float]
    uncertainty: float = 0.0
    
@dataclass
class SpatialRegion:
    """空间区域数据类"""
    region_id: str
    boundary: np.ndarray  # [N, 2] 边界点
    center: Tuple[float, float, float]
    area: float
    risk_level: str
    features: List[GeologicalFeature]
    prediction_grid: Optional[np.ndarray] = None


class SpatialDataManager:
    """
    空间数据管理器
    
    管理监测点、地质特征、空间关系
    """
    
    def __init__(self):
        self.monitoring_points: Dict[str, SpatialPoint] = {}
        self.geological_features: Dict[str, GeologicalFeature] = {}
        self.spatial_regions: Dict[str, SpatialRegion] = {}
        self.spatial_graph: Dict[str, List[str]] = {}  # 空间邻接图
        
        # 空间索引
        self.point_coords = np.array([])
        self.point_ids = []
        
    def add_monitoring_point(self, point: SpatialPoint) -> 'SpatialDataManager':
        """添加监测点"""
        self.monitoring_points[point.point_id] = point
        
        # 更新空间索引
        if len(self.point_coords) == 0:
            self.point_coords = np.array([point.coords])
            self.point_ids = [point.point_id]
        else:
            self.point_coords = np.vstack([self.point_coords, point.coords])
            self.point_ids.append(point.point_id)
        
        return self
    
    def add_geological_feature(self, feature: GeologicalFeature) -> 'SpatialDataManager':
        """添加地质特征"""
        self.geological_features[feature.feature_id] = feature
        return self
    
    def find_nearest_points(
        self,
        coords: Tuple[float, float, float],
        k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        查找最近的k个监测点
        
        Args:
            coords: 查询坐标
            k: 返回点数
            
        Returns:
            [(point_id, distance), ...]
        """
        if len(self.point_coords) == 0:
            return []
        
        query = np.array(coords).reshape(1, -1)
        distances = cdist(query, self.point_coords)[0]
        
        # 获取最近的k个
        nearest_indices = np.argsort(distances)[:k]
        
        return [(self.point_ids[i], distances[i]) for i in nearest_indices]
    
    def build_spatial_graph(self, max_distance: float = 100.0) -> 'SpatialDataManager':
        """
        构建空间邻接图
        
        Args:
            max_distance: 最大邻接距离
        """
        self.spatial_graph = {}
        
        for pid, point in self.monitoring_points.items():
            neighbors = []
            for other_pid, other_point in self.monitoring_points.items():
                if pid != other_pid:
                    dist = np.linalg.norm(
                        np.array(point.coords) - np.array(other_point.coords)
                    )
                    if dist <= max_distance:
                        neighbors.append(other_pid)
            
            self.spatial_graph[pid] = neighbors
        
        return self
    
    def get_spatial_neighbors(self, point_id: str) -> List[str]:
        """获取空间邻接点"""
        return self.spatial_graph.get(point_id, [])


class SpatialInterpolator:
    """
    空间插值器
    
    集成多种空间插值方法
    """
    
    def __init__(
        self,
        method: str = 'cokriging',
        variogram_model: str = 'spherical'
    ):
        """
        初始化插值器
        
        Args:
            method: 插值方法 ('cokriging', 'kriging', 'idw', 'rbf')
            variogram_model: 变差函数模型类型
        """
        self.method = method
        self.variogram_model = variogram_model
        
        # 变差函数参数
        self.variogram_params = {
            'nugget': 0.0,
            'sill': 1.0,
            'range_': 100.0
        }
        
        # 插值器实例
        self.cokriging: Optional[CokrigingInterpolator] = None
        self.kriging: Optional[OrdinaryKriging] = None
        
        # 训练数据
        self.coords_primary = None
        self.values_primary = None
        self.coords_secondary = None
        self.values_secondary = None
    
    def fit(
        self,
        coords_primary: np.ndarray,
        values_primary: np.ndarray,
        coords_secondary: Optional[np.ndarray] = None,
        values_secondary: Optional[np.ndarray] = None
    ) -> 'SpatialInterpolator':
        """
        拟合插值模型
        
        Args:
            coords_primary: 主变量坐标 [N, ndim]
            values_primary: 主变量值 [N]
            coords_secondary: 辅助变量坐标 [M, ndim]
            values_secondary: 辅助变量值 [M]
        """
        self.coords_primary = coords_primary
        self.values_primary = values_primary
        self.coords_secondary = coords_secondary
        self.values_secondary = values_secondary
        
        # 创建变差函数
        if self.variogram_model == 'spherical':
            vario_primary = SphericalVariogram(**self.variogram_params)
        elif self.variogram_model == 'exponential':
            vario_primary = ExponentialVariogram(**self.variogram_params)
        elif self.variogram_model == 'gaussian':
            vario_primary = GaussianVariogram(**self.variogram_params)
        else:
            vario_primary = SphericalVariogram(**self.variogram_params)
        
        if self.method == 'cokriging' and coords_secondary is not None:
            # 创建辅助变量变差函数
            vario_secondary = SphericalVariogram(
                nugget=self.variogram_params['nugget'] * 1.2,
                sill=self.variogram_params['sill'] * 1.5,
                range_=self.variogram_params['range_'] * 0.9
            )
            # 创建交叉变差函数
            vario_cross = SphericalVariogram(
                nugget=self.variogram_params['nugget'] * 0.8,
                sill=self.variogram_params['sill'] * 1.2,
                range_=self.variogram_params['range_']
            )
            
            self.cokriging = CokrigingInterpolator(
                vario_primary, vario_secondary, vario_cross
            )
            self.cokriging.fit(
                coords_primary, values_primary,
                coords_secondary, values_secondary
            )
        else:
            # 使用普通克里金
            self.kriging = OrdinaryKriging(vario_primary)
            self.kriging.fit(coords_primary, values_primary)
        
        return self
    
    def predict(
        self,
        coords_new: np.ndarray,
        return_variance: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        空间预测
        
        Args:
            coords_new: 新位置坐标 [N, ndim]
            return_variance: 是否返回预测方差
            
        Returns:
            predictions: 预测值 [N]
            variance: 预测方差 [N] (可选)
        """
        if self.method == 'cokriging' and self.cokriging is not None:
            return self.cokriging.predict(coords_new, return_variance)
        elif self.kriging is not None:
            return self.kriging.predict(coords_new, return_variance)
        else:
            # 使用IDW作为备选
            return self._idw_predict(coords_new, return_variance)
    
    def _idw_predict(
        self,
        coords_new: np.ndarray,
        return_variance: bool = False,
        power: float = 2.0
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        反距离加权插值 (IDW)
        
        Args:
            coords_new: 新位置坐标
            return_variance: 是否返回方差
            power: 距离幂次
        """
        n_new = len(coords_new)
        predictions = np.zeros(n_new)
        
        if return_variance:
            variances = np.zeros(n_new)
        
        for i, coord in enumerate(coords_new):
            distances = cdist([coord], self.coords_primary)[0]
            
            # 避免零距离
            distances = np.maximum(distances, 1e-10)
            
            # 计算权重
            weights = 1.0 / (distances ** power)
            weights /= weights.sum()
            
            # 加权预测
            predictions[i] = np.sum(weights * self.values_primary)
            
            if return_variance:
                # 使用加权方差作为不确定性估计
                variances[i] = np.sum(weights * (self.values_primary - predictions[i]) ** 2)
        
        if return_variance:
            return predictions, variances
        return predictions
    
    def create_prediction_grid(
        self,
        bounds: Tuple[float, float, float, float],  # (xmin, xmax, ymin, ymax)
        resolution: float = 10.0,
        return_grid: bool = True
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        创建预测网格
        
        Args:
            bounds: 边界 (xmin, xmax, ymin, ymax)
            resolution: 网格分辨率
            return_grid: 是否返回网格坐标
            
        Returns:
            grid_coords: 网格坐标 [N, 2]
            grid_x: X网格 (可选)
            grid_y: Y网格 (可选)
        """
        xmin, xmax, ymin, ymax = bounds
        
        x_grid = np.arange(xmin, xmax + resolution, resolution)
        y_grid = np.arange(ymin, ymax + resolution, resolution)
        
        grid_x, grid_y = np.meshgrid(x_grid, y_grid)
        grid_coords = np.column_stack([grid_x.flatten(), grid_y.flatten()])
        
        if return_grid:
            return grid_coords, grid_x, grid_y
        return grid_coords


class SpatialAnomalyDetector:
    """
    空间异常检测器
    
    检测空间数据中的异常模式和热点区域
    """
    
    def __init__(
        self,
        threshold_factor: float = 2.0,
        neighborhood_size: int = 5
    ):
        """
        初始化异常检测器
        
        Args:
            threshold_factor: 异常阈值因子 (标准差的倍数)
            neighborhood_size: 邻域大小
        """
        self.threshold_factor = threshold_factor
        self.neighborhood_size = neighborhood_size
        
        self.baseline_stats = {}
        
    def fit_baseline(self, spatial_data: Dict[str, SpatialPoint]) -> 'SpatialAnomalyDetector':
        """
        拟合基线统计
        
        Args:
            spatial_data: 空间点数据
        """
        # 提取各测量值的统计信息
        measurements = {}
        
        for point in spatial_data.values():
            for key, value in point.measurements.items():
                if key not in measurements:
                    measurements[key] = []
                measurements[key].append(value)
        
        # 计算统计量
        for key, values in measurements.items():
            values_array = np.array(values)
            self.baseline_stats[key] = {
                'mean': np.mean(values_array),
                'std': np.std(values_array),
                'median': np.median(values_array),
                'q25': np.percentile(values_array, 25),
                'q75': np.percentile(values_array, 75)
            }
        
        return self
    
    def detect_anomalies(
        self,
        spatial_data: Dict[str, SpatialPoint]
    ) -> List[Dict]:
        """
        检测空间异常
        
        Args:
            spatial_data: 空间点数据
            
        Returns:
            异常点列表
        """
        anomalies = []
        
        for point_id, point in spatial_data.items():
            for measurement_key, value in point.measurements.items():
                if measurement_key in self.baseline_stats:
                    stats = self.baseline_stats[measurement_key]
                    
                    # 计算Z-score
                    z_score = (value - stats['mean']) / (stats['std'] + 1e-10)
                    
                    # 判断是否异常
                    if abs(z_score) > self.threshold_factor:
                        anomaly = {
                            'point_id': point_id,
                            'coords': point.coords,
                            'measurement': measurement_key,
                            'value': value,
                            'expected': stats['mean'],
                            'z_score': z_score,
                            'severity': 'high' if abs(z_score) > 3 else 'medium',
                            'timestamp': point.timestamp
                        }
                        anomalies.append(anomaly)
        
        return anomalies
    
    def detect_spatial_clusters(
        self,
        spatial_data: Dict[str, SpatialPoint],
        measurement_key: str,
        eps: float = 50.0,
        min_samples: int = 3
    ) -> List[Dict]:
        """
        检测空间聚类 (使用DBSCAN思想)
        
        Args:
            spatial_data: 空间点数据
            measurement_key: 测量值键
            eps: 邻域半径
            min_samples: 最小样本数
            
        Returns:
            聚类列表
        """
        # 提取坐标和值
        coords = []
        values = []
        point_ids = []
        
        for point_id, point in spatial_data.items():
            if measurement_key in point.measurements:
                coords.append(point.coords[:2])  # 使用2D坐标
                values.append(point.measurements[measurement_key])
                point_ids.append(point_id)
        
        if len(coords) < min_samples:
            return []
        
        coords = np.array(coords)
        values = np.array(values)
        
        # 计算距离矩阵
        dist_matrix = cdist(coords, coords)
        
        # 标记访问状态
        visited = np.zeros(len(coords), dtype=bool)
        clustered = np.zeros(len(coords), dtype=bool)
        clusters = []
        
        for i in range(len(coords)):
            if visited[i]:
                continue
            
            visited[i] = True
            
            # 查找邻居
            neighbors = np.where(dist_matrix[i] <= eps)[0]
            
            if len(neighbors) >= min_samples:
                # 开始新聚类
                cluster_points = []
                cluster_values = []
                
                # 扩展聚类
                queue = list(neighbors)
                while queue:
                    j = queue.pop(0)
                    if not visited[j]:
                        visited[j] = True
                        j_neighbors = np.where(dist_matrix[j] <= eps)[0]
                        if len(j_neighbors) >= min_samples:
                            queue.extend(j_neighbors)
                    
                    if not clustered[j]:
                        clustered[j] = True
                        cluster_points.append(point_ids[j])
                        cluster_values.append(values[j])
                
                if cluster_points:
                    clusters.append({
                        'points': cluster_points,
                        'center': coords[clustered & np.isin(point_ids, cluster_points)].mean(axis=0),
                        'mean_value': np.mean(cluster_values),
                        'max_value': np.max(cluster_values),
                        'std_value': np.std(cluster_values),
                        'size': len(cluster_points)
                    })
        
        return clusters


class SpatialAwarenessSystem:
    """
    空间感知系统主类
    
    整合空间数据管理、插值、异常检测、地质识别
    """
    
    def __init__(
        self,
        interpolation_method: str = 'cokriging',
        anomaly_threshold: float = 2.0
    ):
        """
        初始化空间感知系统
        
        Args:
            interpolation_method: 默认插值方法
            anomaly_threshold: 异常检测阈值
        """
        self.data_manager = SpatialDataManager()
        self.interpolator = SpatialInterpolator(method=interpolation_method)
        self.anomaly_detector = SpatialAnomalyDetector(threshold_factor=anomaly_threshold)
        self.landslide_identifier = LandslideIdentifier()
        
        # 空间预测缓存
        self.prediction_cache = {}
        
        # 空间误差统计
        self.spatial_errors = []
        
    def add_monitoring_data(
        self,
        point_id: str,
        coords: Tuple[float, float, float],
        timestamp: datetime,
        measurements: Dict[str, float],
        uncertainty: float = 0.0
    ) -> 'SpatialAwarenessSystem':
        """
        添加监测数据
        
        Args:
            point_id: 监测点ID
            coords: 坐标 (x, y, z)
            timestamp: 时间戳
            measurements: 测量值字典
            uncertainty: 不确定性
        """
        point = SpatialPoint(
            point_id=point_id,
            coords=coords,
            timestamp=timestamp,
            measurements=measurements,
            uncertainty=uncertainty
        )
        
        self.data_manager.add_monitoring_point(point)
        return self
    
    def build_spatial_model(self) -> 'SpatialAwarenessSystem':
        """构建空间模型"""
        # 构建空间图
        self.data_manager.build_spatial_graph()
        
        # 拟合异常检测基线
        self.anomaly_detector.fit_baseline(self.data_manager.monitoring_points)
        
        return self
    
    def spatial_interpolation(
        self,
        measurement_key: str,
        grid_bounds: Tuple[float, float, float, float],
        resolution: float = 10.0,
        use_cokriging: bool = True,
        auxiliary_key: Optional[str] = None
    ) -> Dict:
        """
        空间插值预测
        
        Args:
            measurement_key: 主变量键
            grid_bounds: 网格边界 (xmin, xmax, ymin, ymax)
            resolution: 网格分辨率
            use_cokriging: 是否使用协克里金
            auxiliary_key: 辅助变量键
            
        Returns:
            插值结果字典
        """
        # 提取数据
        coords_primary = []
        values_primary = []
        coords_secondary = []
        values_secondary = []
        
        for point in self.data_manager.monitoring_points.values():
            if measurement_key in point.measurements:
                coords_primary.append(point.coords[:2])
                values_primary.append(point.measurements[measurement_key])
            
            if use_cokriging and auxiliary_key and auxiliary_key in point.measurements:
                coords_secondary.append(point.coords[:2])
                values_secondary.append(point.measurements[auxiliary_key])
        
        if len(coords_primary) < 3:
            warnings.warn("监测点数量不足，无法进行空间插值")
            return {}
        
        coords_primary = np.array(coords_primary)
        values_primary = np.array(values_primary)
        
        # 拟合插值器
        if use_cokriging and len(coords_secondary) >= 3:
            coords_secondary = np.array(coords_secondary)
            values_secondary = np.array(values_secondary)
            self.interpolator.fit(coords_primary, values_primary, coords_secondary, values_secondary)
        else:
            self.interpolator.fit(coords_primary, values_primary)
        
        # 创建预测网格
        grid_coords, grid_x, grid_y = self.interpolator.create_prediction_grid(
            grid_bounds, resolution, return_grid=True
        )
        
        # 预测
        predictions, variances = self.interpolator.predict(grid_coords, return_variance=True)
        
        # 重塑为网格
        grid_shape = grid_x.shape
        prediction_grid = predictions.reshape(grid_shape)
        variance_grid = variances.reshape(grid_shape)
        
        return {
            'grid_x': grid_x,
            'grid_y': grid_y,
            'predictions': prediction_grid,
            'variances': variance_grid,
            'std_dev': np.sqrt(variance_grid),
            'grid_coords': grid_coords,
            'measurement_key': measurement_key
        }
    
    def detect_spatial_anomalies(self) -> List[Dict]:
        """检测空间异常"""
        return self.anomaly_detector.detect_anomalies(
            self.data_manager.monitoring_points
        )
    
    def identify_high_risk_regions(
        self,
        measurement_key: str,
        risk_threshold: float,
        grid_bounds: Tuple[float, float, float, float],
        resolution: float = 10.0
    ) -> List[Dict]:
        """
        识别高风险区域
        
        Args:
            measurement_key: 测量值键
            risk_threshold: 风险阈值
            grid_bounds: 网格边界
            resolution: 网格分辨率
            
        Returns:
            高风险区域列表
        """
        # 空间插值
        interp_result = self.spatial_interpolation(
            measurement_key, grid_bounds, resolution
        )
        
        if not interp_result:
            return []
        
        predictions = interp_result['predictions']
        grid_x = interp_result['grid_x']
        grid_y = interp_result['grid_y']
        
        # 识别高风险区域
        high_risk_mask = predictions > risk_threshold
        
        # 标记连通区域
        from scipy import ndimage
        labeled, num_features = ndimage.label(high_risk_mask)
        
        risk_regions = []
        for i in range(1, num_features + 1):
            region_mask = labeled == i
            
            # 计算区域属性
            region_coords = np.argwhere(region_mask)
            
            if len(region_coords) < 5:  # 过滤小区域
                continue
            
            # 计算边界
            y_indices, x_indices = np.where(region_mask)
            
            y_mean = int(y_indices.mean())
            x_mean = int(x_indices.mean())
            y_min = int(y_indices.min())
            y_max = int(y_indices.max())
            x_min = int(x_indices.min())
            x_max = int(x_indices.max())
            
            region_info = {
                'region_id': f'risk_region_{i}',
                'center': (
                    float(grid_x[y_mean, x_mean]),
                    float(grid_y[y_mean, x_mean]),
                    0.0
                ),
                'area': len(region_coords) * resolution ** 2,
                'max_value': float(predictions[region_mask].max()),
                'mean_value': float(predictions[region_mask].mean()),
                'grid_cells': len(region_coords),
                'bounds': {
                    'xmin': float(grid_x[y_min, x_min]),
                    'xmax': float(grid_x[y_max, x_max]),
                    'ymin': float(grid_y[y_min, x_min]),
                    'ymax': float(grid_y[y_max, x_max])
                }
            }
            
            risk_regions.append(region_info)
        
        # 按面积排序
        risk_regions.sort(key=lambda x: x['area'], reverse=True)
        
        return risk_regions
    
    def calculate_spatial_error(
        self,
        validation_points: Dict[str, Tuple[Tuple[float, float], float]],
        measurement_key: str
    ) -> Dict:
        """
        计算空间预测误差
        
        Args:
            validation_points: 验证点 {(x, y): actual_value}
            measurement_key: 测量值键
            
        Returns:
            误差统计
        """
        errors = []
        
        for point_id, (coords, actual_value) in validation_points.items():
            # 使用最近邻预测
            nearest = self.data_manager.find_nearest_points((coords[0], coords[1], 0), k=3)
            
            if nearest:
                # 加权平均
                weights = []
                values = []
                
                for pid, dist in nearest:
                    if pid in self.data_manager.monitoring_points:
                        point = self.data_manager.monitoring_points[pid]
                        if measurement_key in point.measurements:
                            weights.append(1.0 / (dist + 1e-6))
                            values.append(point.measurements[measurement_key])
                
                if weights:
                    weights = np.array(weights)
                    weights /= weights.sum()
                    predicted = np.sum(weights * np.array(values))
                    
                    errors.append({
                        'point_id': point_id,
                        'predicted': predicted,
                        'actual': actual_value,
                        'error': predicted - actual_value,
                        'relative_error': abs(predicted - actual_value) / (abs(actual_value) + 1e-6)
                    })
        
        if not errors:
            return {'spatial_error_pct': 0, 'meets_target': True}
        
        # 计算统计量
        error_values = [e['error'] for e in errors]
        relative_errors = [e['relative_error'] for e in errors]
        
        spatial_error_pct = np.mean(relative_errors) * 100
        
        return {
            'mae': np.mean(np.abs(error_values)),
            'rmse': np.sqrt(np.mean(np.array(error_values) ** 2)),
            'spatial_error_pct': spatial_error_pct,
            'meets_target': spatial_error_pct < 15,  # 空间误差 < 15%
            'n_validation': len(errors)
        }


# ==================== 测试代码 ====================

def test_spatial_awareness_system():
    """测试空间感知系统"""
    print("=" * 70)
    print("测试 空间感知系统")
    print("=" * 70)
    
    # 创建空间感知系统
    sas = SpatialAwarenessSystem(
        interpolation_method='cokriging',
        anomaly_threshold=2.0
    )
    
    print("\n1. 添加监测数据")
    print("-" * 50)
    
    np.random.seed(42)
    
    # 添加主监测点 (位移监测)
    n_points = 20
    for i in range(n_points):
        x = np.random.uniform(0, 200)
        y = np.random.uniform(0, 100)
        z = np.random.uniform(0, 50)
        
        # 位移与位置相关 (模拟边坡)
        displacement = 10 + 0.1 * x + 5 * np.sin(0.05 * y) + np.random.normal(0, 2)
        rainfall = 50 + 0.3 * displacement + np.random.normal(0, 10)
        
        sas.add_monitoring_data(
            point_id=f'GNSS_{i:02d}',
            coords=(x, y, z),
            timestamp=datetime.now(),
            measurements={
                'displacement': max(0, displacement),
                'rainfall': max(0, rainfall),
                'velocity': np.random.normal(0.5, 0.2)
            },
            uncertainty=0.1
        )
    
    print(f"   添加了 {n_points} 个监测点")
    
    # 构建空间模型
    sas.build_spatial_model()
    print("   空间模型构建完成")
    
    print("\n2. 空间插值测试")
    print("-" * 50)
    
    grid_bounds = (0, 200, 0, 100)
    resolution = 10.0
    
    interp_result = sas.spatial_interpolation(
        measurement_key='displacement',
        grid_bounds=grid_bounds,
        resolution=resolution,
        use_cokriging=True,
        auxiliary_key='rainfall'
    )
    
    if interp_result:
        print(f"   插值网格: {interp_result['predictions'].shape}")
        print(f"   预测值范围: [{interp_result['predictions'].min():.2f}, {interp_result['predictions'].max():.2f}]")
        print(f"   平均标准差: {interp_result['std_dev'].mean():.4f}")
    
    print("\n3. 空间异常检测")
    print("-" * 50)
    
    # 添加一些异常点
    sas.add_monitoring_data(
        point_id='ANOMALY_01',
        coords=(100, 50, 25),
        timestamp=datetime.now(),
        measurements={
            'displacement': 100.0,  # 异常高值
            'rainfall': 200.0,
            'velocity': 5.0
        }
    )
    
    # 重新拟合基线
    sas.anomaly_detector.fit_baseline(sas.data_manager.monitoring_points)
    
    anomalies = sas.detect_spatial_anomalies()
    print(f"   检测到 {len(anomalies)} 个异常")
    
    for anomaly in anomalies[:3]:
        print(f"     {anomaly['point_id']}: {anomaly['measurement']}={anomaly['value']:.2f}, "
              f"Z-score={anomaly['z_score']:.2f}")
    
    print("\n4. 高风险区域识别")
    print("-" * 50)
    
    # 移除异常点重新插值
    sas.data_manager.monitoring_points.pop('ANOMALY_01', None)
    
    risk_regions = sas.identify_high_risk_regions(
        measurement_key='displacement',
        risk_threshold=20.0,
        grid_bounds=grid_bounds,
        resolution=resolution
    )
    
    print(f"   识别到 {len(risk_regions)} 个高风险区域")
    
    for region in risk_regions[:3]:
        print(f"     {region['region_id']}: 面积={region['area']:.1f}m², "
              f"最大位移={region['max_value']:.2f}mm")
    
    print("\n5. 空间误差计算")
    print("-" * 50)
    
    # 创建验证点
    validation_points = {}
    for i in range(5):
        x = np.random.uniform(0, 200)
        y = np.random.uniform(0, 100)
        actual_disp = 10 + 0.1 * x + 5 * np.sin(0.05 * y)
        validation_points[f'VAL_{i}'] = ((x, y), actual_disp)
    
    error_stats = sas.calculate_spatial_error(validation_points, 'displacement')
    
    print(f"   MAE: {error_stats.get('mae', 0):.4f}")
    print(f"   RMSE: {error_stats.get('rmse', 0):.4f}")
    print(f"   空间误差: {error_stats.get('spatial_error_pct', 0):.2f}%")
    print(f"   满足目标 (<15%): {'✓' if error_stats.get('meets_target', False) else '✗'}")
    
    print("\n6. 最近邻查询")
    print("-" * 50)
    
    query_coords = (100, 50, 0)
    nearest = sas.data_manager.find_nearest_points(query_coords, k=5)
    
    print(f"   查询坐标: {query_coords}")
    print(f"   最近5个监测点:")
    for pid, dist in nearest:
        print(f"     {pid}: 距离={dist:.2f}m")
    
    print("\n" + "=" * 70)
    print("空间感知系统测试完成!")
    print("=" * 70)
    
    return sas, interp_result, risk_regions


if __name__ == "__main__":
    test_spatial_awareness_system()
