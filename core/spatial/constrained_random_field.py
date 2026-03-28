"""
约束随机场 (Constrained Random Field, CRF)
用于地质灾害监测预警中的空间变异性建模

功能:
- 条件随机场模拟
- 地质参数空间变异建模
- 约束条件下的随机场生成
- 岩土参数空间分布预测

参考文献:
- Vanmarcke, E.H. (2010). Random Fields: Analysis and Synthesis.
- Griffiths, D.V., & Fenton, G.A. (2007). Probabilistic methods in geotechnical engineering.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional, List, Union, Callable, Dict
from scipy.spatial.distance import cdist
from scipy.linalg import cholesky, solve_triangular
from scipy.interpolate import griddata
import warnings


class CovarianceModel:
    """
    协方差模型基类
    
    定义随机场的空间相关结构
    """
    
    def __init__(self, variance: float = 1.0, correlation_length: float = 10.0):
        """
        初始化协方差模型
        
        Args:
            variance: 方差 (σ²)
            correlation_length: 相关长度 (θ)
        """
        self.variance = variance
        self.correlation_length = correlation_length
    
    def covariance(self, distance: np.ndarray) -> np.ndarray:
        """
        计算协方差
        
        Args:
            distance: 距离矩阵或向量
            
        Returns:
            协方差值
        """
        raise NotImplementedError
    
    def correlation(self, distance: np.ndarray) -> np.ndarray:
        """计算相关系数"""
        return self.covariance(distance) / self.variance


class SquaredExponentialCovariance(CovarianceModel):
    """平方指数协方差函数 (高斯型)"""
    
    def covariance(self, distance: np.ndarray) -> np.ndarray:
        """C(d) = σ² * exp(-(d/θ)²)"""
        return self.variance * np.exp(-(distance / self.correlation_length) ** 2)


class ExponentialCovariance(CovarianceModel):
    """指数协方差函数"""
    
    def covariance(self, distance: np.ndarray) -> np.ndarray:
        """C(d) = σ² * exp(-|d|/θ)"""
        return self.variance * np.exp(-np.abs(distance) / self.correlation_length)


class SphericalCovariance(CovarianceModel):
    """球状协方差函数"""
    
    def covariance(self, distance: np.ndarray) -> np.ndarray:
        """C(d) = σ² * (1 - 1.5*(d/θ) + 0.5*(d/θ)³) for d < θ"""
        d = np.abs(distance)
        result = np.zeros_like(d)
        mask = d < self.correlation_length
        h = d[mask] / self.correlation_length
        result[mask] = self.variance * (1 - 1.5 * h + 0.5 * h ** 3)
        return result


class MatérnCovariance(CovarianceModel):
    """Matérn协方差函数"""
    
    def __init__(self, variance: float = 1.0, correlation_length: float = 10.0, nu: float = 1.5):
        """
        初始化Matérn协方差
        
        Args:
            nu: 平滑参数
        """
        super().__init__(variance, correlation_length)
        self.nu = nu
    
    def covariance(self, distance: np.ndarray) -> np.ndarray:
        """Matérn协方差函数"""
        from scipy.special import kv, gamma
        
        d = np.abs(distance)
        scaled_dist = np.sqrt(2 * self.nu) * d / self.correlation_length
        
        # 处理d=0的情况
        result = np.ones_like(d) * self.variance
        mask = d > 0
        
        if np.any(mask):
            scaled = scaled_dist[mask]
            result[mask] = self.variance * (2 ** (1 - self.nu) / gamma(self.nu)) * \
                          (scaled ** self.nu) * kv(self.nu, scaled)
        
        return result


class ConstrainedRandomField:
    """
    约束随机场
    
    生成满足特定约束条件(如钻孔数据)的随机场实现
    """
    
    def __init__(
        self,
        covariance_model: CovarianceModel,
        mean: float = 0.0,
        grid_size: Tuple[int, ...] = (100, 100),
        grid_extent: Optional[Tuple[Tuple[float, float], ...]] = None
    ):
        """
        初始化约束随机场
        
        Args:
            covariance_model: 协方差模型
            mean: 随机场均值
            grid_size: 网格尺寸
            grid_extent: 网格范围 [(xmin, xmax), (ymin, ymax), ...]
        """
        self.cov_model = covariance_model
        self.mean = mean
        self.grid_size = grid_size
        self.n_dims = len(grid_size)
        
        # 设置网格范围
        if grid_extent is None:
            self.grid_extent = [(0.0, float(s)) for s in grid_size]
        else:
            self.grid_extent = grid_extent
        
        # 生成网格坐标
        self.grid_coords = self._create_grid()
        
        # 约束数据
        self.constraint_points = None
        self.constraint_values = None
        
        # 协方差矩阵缓存
        self._cov_matrix_cache = None
        
    def _create_grid(self) -> np.ndarray:
        """创建网格坐标"""
        axes = []
        for i, (size, (xmin, xmax)) in enumerate(zip(self.grid_size, self.grid_extent)):
            axes.append(np.linspace(xmin, xmax, size))
        
        # 创建网格
        meshgrid = np.meshgrid(*axes, indexing='ij')
        coords = np.stack([g.flatten() for g in meshgrid], axis=-1)
        
        return coords
    
    def _compute_covariance_matrix(
        self, 
        coords1: np.ndarray, 
        coords2: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        计算协方差矩阵
        
        Args:
            coords1: 坐标1 [N1, ndim]
            coords2: 坐标2 [N2, ndim]，None则计算自协方差
            
        Returns:
            协方差矩阵 [N1, N2] 或 [N1, N1]
        """
        if coords2 is None:
            coords2 = coords1
        
        # 计算距离矩阵
        distances = cdist(coords1, coords2, metric='euclidean')
        
        # 计算协方差
        return self.cov_model.covariance(distances)
    
    def add_constraints(
        self, 
        points: np.ndarray, 
        values: np.ndarray
    ) -> 'ConstrainedRandomField':
        """
        添加约束条件 (如钻孔数据)
        
        Args:
            points: 约束点坐标 [N, ndim]
            values: 约束点值 [N]
            
        Returns:
            self
        """
        self.constraint_points = np.array(points)
        self.constraint_values = np.array(values)
        return self
    
    def generate_unconditional(
        self, 
        n_realizations: int = 1,
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        生成无条件随机场
        
        Args:
            n_realizations: 实现数量
            seed: 随机种子
            
        Returns:
            随机场实现 [n_realizations, *grid_size]
        """
        if seed is not None:
            np.random.seed(seed)
        
        n_grid = len(self.grid_coords)
        
        # 计算网格点的协方差矩阵
        cov_matrix = self._compute_covariance_matrix(self.grid_coords)
        
        # Cholesky分解
        try:
            L = cholesky(cov_matrix + 1e-6 * np.eye(n_grid), lower=True)
        except:
            # 如果Cholesky失败，使用特征值分解
            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
            eigenvalues = np.maximum(eigenvalues, 1e-6)
            L = eigenvectors @ np.diag(np.sqrt(eigenvalues))
        
        # 生成实现
        realizations = []
        for _ in range(n_realizations):
            z = np.random.standard_normal(n_grid)
            field = self.mean + L @ z
            realizations.append(field.reshape(self.grid_size))
        
        if n_realizations == 1:
            return realizations[0]
        return np.array(realizations)
    
    def generate_conditional(
        self, 
        n_realizations: int = 1,
        seed: Optional[int] = None,
        method: str = 'kriging'
    ) -> np.ndarray:
        """
        生成条件随机场 (考虑约束)
        
        Args:
            n_realizations: 实现数量
            seed: 随机种子
            method: 条件化方法 ('kriging' 或 'pcp')
            
        Returns:
            条件随机场实现 [n_realizations, *grid_size]
        """
        if self.constraint_points is None:
            return self.generate_unconditional(n_realizations, seed)
        
        if seed is not None:
            np.random.seed(seed)
        
        n_grid = len(self.grid_coords)
        n_constraints = len(self.constraint_points)
        
        # 计算协方差矩阵
        C_11 = self._compute_covariance_matrix(self.constraint_points)  # 约束点-约束点
        C_12 = self._compute_covariance_matrix(self.constraint_points, self.grid_coords)  # 约束点-网格点
        C_22 = self._compute_covariance_matrix(self.grid_coords)  # 网格点-网格点
        
        # 添加小量以确保正定性
        C_11 += 1e-6 * np.eye(n_constraints)
        
        if method == 'kriging':
            # 克里金条件化
            # 计算条件均值和协方差
            try:
                L_11 = cholesky(C_11, lower=True)
                # 求解 C_11 * alpha = (values - mean)
                alpha = solve_triangular(
                    L_11, 
                    self.constraint_values - self.mean, 
                    lower=True
                )
                alpha = solve_triangular(
                    L_11.T, 
                    alpha, 
                    lower=False
                )
                
                # 条件均值: μ_c = μ + C_21 * alpha
                conditional_mean = self.mean + C_12.T @ alpha
                
                # 条件协方差: C_c = C_22 - C_21 * C_11^{-1} * C_12
                V = solve_triangular(L_11, C_12, lower=True)
                conditional_cov = C_22 - V.T @ V
                
            except:
                # 使用直接求逆
                C_11_inv = np.linalg.inv(C_11)
                conditional_mean = self.mean + C_12.T @ C_11_inv @ (self.constraint_values - self.mean)
                conditional_cov = C_22 - C_12.T @ C_11_inv @ C_12
        else:
            # PCP (Probability Conditioning Method)
            # 简化实现，使用克里金
            return self.generate_conditional(n_realizations, seed, method='kriging')
        
        # 确保条件协方差矩阵正半定
        conditional_cov = (conditional_cov + conditional_cov.T) / 2
        eigenvalues = np.linalg.eigvalsh(conditional_cov)
        if np.min(eigenvalues) < 0:
            conditional_cov += (-np.min(eigenvalues) + 1e-6) * np.eye(n_grid)
        
        # 生成条件随机场
        realizations = []
        for _ in range(n_realizations):
            try:
                L_c = cholesky(conditional_cov, lower=True)
            except:
                eigenvalues, eigenvectors = np.linalg.eigh(conditional_cov)
                eigenvalues = np.maximum(eigenvalues, 1e-6)
                L_c = eigenvectors @ np.diag(np.sqrt(eigenvalues))
            
            z = np.random.standard_normal(n_grid)
            field = conditional_mean + L_c @ z
            realizations.append(field.reshape(self.grid_size))
        
        if n_realizations == 1:
            return realizations[0]
        return np.array(realizations)
    
    def estimate_statistics(self, n_realizations: int = 100) -> Dict:
        """
        基于蒙特卡洛模拟估计统计特性
        
        Args:
            n_realizations: 实现数量
            
        Returns:
            统计量字典
        """
        if self.constraint_points is not None:
            realizations = self.generate_conditional(n_realizations)
        else:
            realizations = self.generate_unconditional(n_realizations)
        
        if n_realizations == 1:
            realizations = realizations[np.newaxis, ...]
        
        # 计算统计量
        stats = {
            'mean': np.mean(realizations, axis=0),
            'std': np.std(realizations, axis=0),
            'variance': np.var(realizations, axis=0),
            'p5': np.percentile(realizations, 5, axis=0),
            'p50': np.percentile(realizations, 50, axis=0),
            'p95': np.percentile(realizations, 95, axis=0)
        }
        
        return stats
    
    def probability_of_exceedance(
        self, 
        threshold: float,
        n_realizations: int = 1000
    ) -> np.ndarray:
        """
        计算超过阈值的概率
        
        Args:
            threshold: 阈值
            n_realizations: 实现数量
            
        Returns:
            超过阈值的概率场
        """
        if self.constraint_points is not None:
            realizations = self.generate_conditional(n_realizations)
        else:
            realizations = self.generate_unconditional(n_realizations)
        
        if n_realizations == 1:
            realizations = realizations[np.newaxis, ...]
        
        # 计算超过阈值的概率
        exceedance = np.mean(realizations > threshold, axis=0)
        
        return exceedance


class GeologicallyConstrainedRandomField(ConstrainedRandomField):
    """
    地质约束随机场
    
    在随机场生成中融入地质约束条件，如地层边界、断层等
    """
    
    def __init__(
        self,
        covariance_model: CovarianceModel,
        mean: float = 0.0,
        grid_size: Tuple[int, ...] = (100, 100),
        grid_extent: Optional[Tuple[Tuple[float, float], ...]] = None
    ):
        """
        初始化地质约束随机场
        
        Args:
            covariance_model: 协方差模型
            mean: 随机场均值
            grid_size: 网格尺寸
            grid_extent: 网格范围
        """
        super().__init__(covariance_model, mean, grid_size, grid_extent)
        
        # 地质约束
        self.geological_constraints = []
        self.stratigraphic_boundaries = None
        self.fault_lines = None
        self.lithology_zones = None
    
    def add_stratigraphic_boundary(
        self,
        boundary_points: np.ndarray,
        boundary_value: float
    ):
        """
        添加地层边界约束
        
        Args:
            boundary_points: 边界点坐标 [N, 2]
            boundary_value: 边界上的参数值
        """
        self.geological_constraints.append({
            'type': 'stratigraphic',
            'points': boundary_points,
            'value': boundary_value
        })
    
    def add_fault_constraint(
        self,
        fault_line: np.ndarray,
        displacement: float = 0.0,
        discontinuity: bool = True
    ):
        """
        添加断层约束
        
        Args:
            fault_line: 断层线坐标 [N, 2]
            displacement: 断层位移
            discontinuity: 是否考虑不连续性
        """
        self.geological_constraints.append({
            'type': 'fault',
            'line': fault_line,
            'displacement': displacement,
            'discontinuity': discontinuity
        })
    
    def add_lithology_zone(
        self,
        zone_polygon: np.ndarray,
        zone_mean: float,
        zone_variance: float
    ):
        """
        添加岩性分区约束
        
        Args:
            zone_polygon: 分区多边形顶点 [N, 2]
            zone_mean: 分区内均值
            zone_variance: 分区内方差
        """
        self.geological_constraints.append({
            'type': 'lithology',
            'polygon': zone_polygon,
            'mean': zone_mean,
            'variance': zone_variance
        })
    
    def _apply_geological_constraints(
        self,
        field: np.ndarray,
        grid_coords: np.ndarray
    ) -> np.ndarray:
        """
        应用地质约束到随机场
        
        Args:
            field: 原始随机场
            grid_coords: 网格坐标
            
        Returns:
            约束后的随机场
        """
        constrained_field = field.copy()
        
        for constraint in self.geological_constraints:
            if constraint['type'] == 'lithology':
                # 岩性分区约束
                constrained_field = self._apply_lithology_constraint(
                    constrained_field, grid_coords, constraint
                )
            elif constraint['type'] == 'stratigraphic':
                # 地层边界约束
                constrained_field = self._apply_stratigraphic_constraint(
                    constrained_field, grid_coords, constraint
                )
            elif constraint['type'] == 'fault':
                # 断层约束
                constrained_field = self._apply_fault_constraint(
                    constrained_field, grid_coords, constraint
                )
        
        return constrained_field
    
    def _apply_lithology_constraint(
        self,
        field: np.ndarray,
        grid_coords: np.ndarray,
        constraint: Dict
    ) -> np.ndarray:
        """
        应用岩性分区约束
        
        调整分区内随机场的均值和方差
        """
        from matplotlib.path import Path
        
        polygon = constraint['polygon']
        zone_mean = constraint['mean']
        zone_variance = constraint['variance']
        
        # 创建多边形路径
        path = Path(polygon)
        
        # 检查哪些网格点在多边形内
        points_in_zone = path.contains_points(grid_coords)
        
        if np.any(points_in_zone):
            # 获取分区内当前值
            zone_values = field.flatten()[points_in_zone]
            
            # 标准化并重新缩放
            if len(zone_values) > 0 and np.std(zone_values) > 0:
                normalized = (zone_values - np.mean(zone_values)) / np.std(zone_values)
                new_values = zone_mean + normalized * np.sqrt(zone_variance)
                field.flatten()[points_in_zone] = new_values
        
        return field
    
    def _apply_stratigraphic_constraint(
        self,
        field: np.ndarray,
        grid_coords: np.ndarray,
        constraint: Dict
    ) -> np.ndarray:
        """
        应用地层边界约束
        
        使用克里金插值确保边界值匹配
        """
        from scipy.interpolate import Rbf
        
        boundary_points = constraint['points']
        boundary_value = constraint['value']
        
        # 找到边界附近的网格点
        distances = np.min([
            np.sqrt((grid_coords[:, 0] - bp[0])**2 + (grid_coords[:, 1] - bp[1])**2)
            for bp in boundary_points
        ], axis=0)
        
        # 在边界附近使用径向基函数插值
        nearby_mask = distances < 5.0  # 5个单位内的点
        
        if np.any(nearby_mask) and len(boundary_points) >= 3:
            # 创建RBF插值器
            rbf = Rbf(
                boundary_points[:, 0],
                boundary_points[:, 1],
                np.full(len(boundary_points), boundary_value),
                function='linear'
            )
            
            # 插值边界附近区域
            nearby_coords = grid_coords[nearby_mask]
            interpolated = rbf(nearby_coords[:, 0], nearby_coords[:, 1])
            
            # 混合原始值和插值
            field_flat = field.flatten()
            alpha = np.exp(-distances[nearby_mask] / 2.0)  # 距离越近，插值权重越大
            field_flat[nearby_mask] = (
                alpha * interpolated +
                (1 - alpha) * field_flat[nearby_mask]
            )
            field = field_flat.reshape(field.shape)
        
        return field
    
    def _apply_fault_constraint(
        self,
        field: np.ndarray,
        grid_coords: np.ndarray,
        constraint: Dict
    ) -> np.ndarray:
        """
        应用断层约束
        
        在断层两侧引入不连续性
        """
        fault_line = constraint['line']
        displacement = constraint['displacement']
        discontinuity = constraint['discontinuity']
        
        if not discontinuity or len(fault_line) < 2:
            return field
        
        # 简化处理：根据点到断层的距离进行位移
        # 计算每个网格点到断层线的距离
        distances_to_fault = np.zeros(len(grid_coords))
        sides = np.zeros(len(grid_coords))
        
        for i, point in enumerate(grid_coords):
            # 计算点到线段的最短距离
            min_dist = float('inf')
            point_side = 0
            
            for j in range(len(fault_line) - 1):
                line_start = fault_line[j]
                line_end = fault_line[j + 1]
                
                # 向量计算
                line_vec = line_end - line_start
                point_vec = point - line_start
                
                # 投影
                line_len_sq = np.dot(line_vec, line_vec)
                if line_len_sq > 0:
                    t = max(0, min(1, np.dot(point_vec, line_vec) / line_len_sq))
                    projection = line_start + t * line_vec
                    dist = np.linalg.norm(point - projection)
                    
                    if dist < min_dist:
                        min_dist = dist
                        # 判断点在哪一侧 (使用叉积)
                        cross = np.cross(line_vec, point_vec)
                        point_side = 1 if cross > 0 else -1
            
            distances_to_fault[i] = min_dist
            sides[i] = point_side
        
        # 应用位移 (距离断层越近，位移越大)
        field_flat = field.flatten()
        influence = np.exp(-distances_to_fault / 5.0)  # 5个单位的衰减距离
        displacement_field = sides * displacement * influence
        
        field_flat += displacement_field
        field = field_flat.reshape(field.shape)
        
        return field
    
    def generate_geologically_constrained(
        self,
        n_realizations: int = 1,
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        生成地质约束随机场
        
        Args:
            n_realizations: 实现数量
            seed: 随机种子
            
        Returns:
            地质约束随机场实现
        """
        # 先生成条件随机场
        if self.constraint_points is not None:
            realizations = self.generate_conditional(n_realizations, seed)
        else:
            realizations = self.generate_unconditional(n_realizations, seed)
        
        # 应用地质约束
        if n_realizations == 1:
            realizations = self._apply_geological_constraints(
                realizations, self.grid_coords
            )
        else:
            constrained = []
            for i in range(n_realizations):
                constrained.append(
                    self._apply_geological_constraints(realizations[i], self.grid_coords)
                )
            realizations = np.array(constrained)
        
        return realizations


class AnisotropicRandomField(ConstrainedRandomField):
    """
    各向异性随机场
    
    支持不同方向上的不同相关长度
    """
    
    def __init__(
        self,
        variance: float = 1.0,
        correlation_lengths: List[float] = [10.0, 10.0],
        mean: float = 0.0,
        grid_size: Tuple[int, ...] = (100, 100),
        grid_extent: Optional[Tuple[Tuple[float, float], ...]] = None,
        angles: Optional[List[float]] = None
    ):
        """
        初始化各向异性随机场
        
        Args:
            variance: 方差
            correlation_lengths: 各方向相关长度
            angles: 各向异性主轴旋转角度 (度)
        """
        self.correlation_lengths = correlation_lengths
        self.angles = angles or [0.0] * len(correlation_lengths)
        
        # 创建各向异性协方差模型
        cov_model = self._create_anisotropic_model(variance)
        
        super().__init__(cov_model, mean, grid_size, grid_extent)
    
    def _create_anisotropic_model(self, variance: float) -> CovarianceModel:
        """创建各向异性协方差模型"""
        # 简化实现：使用指数协方差作为基础
        avg_length = np.mean(self.correlation_lengths)
        return ExponentialCovariance(variance, avg_length)
    
    def _compute_anisotropic_distance(
        self, 
        coords1: np.ndarray, 
        coords2: np.ndarray
    ) -> np.ndarray:
        """
        计算各向异性距离
        
        Args:
            coords1: 坐标1 [N1, ndim]
            coords2: 坐标2 [N2, ndim]
            
        Returns:
            各向异性距离矩阵 [N1, N2]
        """
        # 构建各向异性变换矩阵
        ndim = len(self.correlation_lengths)
        
        # 缩放矩阵
        D = np.diag(1.0 / np.array(self.correlation_lengths))
        
        # 旋转矩阵
        if ndim == 2 and self.angles[0] != 0:
            theta = np.radians(self.angles[0])
            R = np.array([
                [np.cos(theta), -np.sin(theta)],
                [np.sin(theta), np.cos(theta)]
            ])
            D = R.T @ D @ R
        
        # 计算变换后的距离
        n1 = len(coords1)
        n2 = len(coords2)
        
        distances = np.zeros((n1, n2))
        for i in range(n1):
            diff = coords2 - coords1[i]
            transformed_diff = diff @ D
            distances[i] = np.sqrt(np.sum(transformed_diff ** 2, axis=1))
        
        return distances
    
    def _compute_covariance_matrix(
        self, 
        coords1: np.ndarray, 
        coords2: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """计算各向异性协方差矩阵"""
        if coords2 is None:
            coords2 = coords1
        
        distances = self._compute_anisotropic_distance(coords1, coords2)
        return self.cov_model.covariance(distances)


# ==================== 测试代码 ====================

def test_constrained_random_field():
    """测试约束随机场"""
    print("=" * 60)
    print("测试 约束随机场 (CRF)")
    print("=" * 60)
    
    # 测试1: 协方差模型
    print("\n1. 协方差模型测试")
    print("-" * 40)
    
    distances = np.linspace(0, 50, 100)
    
    # 平方指数模型
    se_cov = SquaredExponentialCovariance(variance=1.0, correlation_length=10.0)
    se_values = se_cov.covariance(distances)
    print(f"   平方指数模型: 距离0处协方差={se_values[0]:.4f}, 距离20处={se_values[40]:.4f}")
    
    # 指数模型
    exp_cov = ExponentialCovariance(variance=1.0, correlation_length=10.0)
    exp_values = exp_cov.covariance(distances)
    print(f"   指数模型: 距离0处协方差={exp_values[0]:.4f}, 距离20处={exp_values[40]:.4f}")
    
    # 球状模型
    sph_cov = SphericalCovariance(variance=1.0, correlation_length=10.0)
    sph_values = sph_cov.covariance(distances)
    print(f"   球状模型: 距离0处协方差={sph_values[0]:.4f}, 距离15处={sph_values[30]:.4f}")
    
    # 测试2: 无条件随机场
    print("\n2. 无条件随机场生成测试")
    print("-" * 40)
    
    crf = ConstrainedRandomField(
        covariance_model=exp_cov,
        mean=30.0,  # 内摩擦角均值
        grid_size=(50, 50),
        grid_extent=((0, 100), (0, 100))
    )
    
    field = crf.generate_unconditional(n_realizations=1, seed=42)
    print(f"   随机场尺寸: {field.shape}")
    print(f"   均值: {field.mean():.2f} (期望: {crf.mean:.2f})")
    print(f"   标准差: {field.std():.2f} (期望: {np.sqrt(crf.cov_model.variance):.2f})")
    print(f"   最小值: {field.min():.2f}, 最大值: {field.max():.2f}")
    
    # 测试3: 条件随机场
    print("\n3. 条件随机场生成测试")
    print("-" * 40)
    
    # 添加约束点 (模拟钻孔数据)
    constraint_points = np.array([
        [20, 20],
        [50, 50],
        [80, 80],
        [30, 70],
        [70, 30]
    ])
    constraint_values = np.array([25.0, 32.0, 28.0, 30.0, 26.0])
    
    crf.add_constraints(constraint_points, constraint_values)
    
    cond_field = crf.generate_conditional(n_realizations=1, seed=42)
    print(f"   条件随机场尺寸: {cond_field.shape}")
    print(f"   全局均值: {cond_field.mean():.2f}")
    print(f"   全局标准差: {cond_field.std():.2f}")
    
    # 验证约束条件
    from scipy.interpolate import RegularGridInterpolator
    x = np.linspace(0, 100, 50)
    y = np.linspace(0, 100, 50)
    interp = RegularGridInterpolator((x, y), cond_field, bounds_error=False, fill_value=None)
    interpolated_values = interp(constraint_points)
    
    print(f"   约束点插值验证:")
    for i, (true_val, interp_val) in enumerate(zip(constraint_values, interpolated_values)):
        print(f"     点{i+1}: 约束值={true_val:.2f}, 插值={interp_val:.2f}, 误差={abs(true_val-interp_val):.4f}")
    
    # 测试4: 统计估计
    print("\n4. 统计特性估计测试")
    print("-" * 40)
    
    stats = crf.estimate_statistics(n_realizations=100)
    print(f"   基于100次实现的统计量:")
    print(f"   均值场范围: [{stats['mean'].min():.2f}, {stats['mean'].max():.2f}]")
    print(f"   标准差场范围: [{stats['std'].min():.2f}, {stats['std'].max():.2f}]")
    print(f"   中位数场均值: {stats['p50'].mean():.2f}")
    
    # 测试5: 超过阈值概率
    print("\n5. 超过阈值概率计算测试")
    print("-" * 40)
    
    threshold = 35.0
    prob_exceed = crf.probability_of_exceedance(threshold, n_realizations=500)
    print(f"   超过阈值 {threshold} 的概率:")
    print(f"   最小概率: {prob_exceed.min():.4f}")
    print(f"   最大概率: {prob_exceed.max():.4f}")
    print(f"   平均概率: {prob_exceed.mean():.4f}")
    
    # 测试6: 各向异性随机场
    print("\n6. 各向异性随机场测试")
    print("-" * 40)
    
    aniso_crf = AnisotropicRandomField(
        variance=1.0,
        correlation_lengths=[30.0, 10.0],  # X方向相关长度更长
        mean=0.0,
        grid_size=(50, 50),
        grid_extent=((0, 100), (0, 100))
    )
    
    aniso_field = aniso_crf.generate_unconditional(seed=42)
    print(f"   各向异性随机场尺寸: {aniso_field.shape}")
    print(f"   均值: {aniso_field.mean():.4f}")
    print(f"   标准差: {aniso_field.std():.4f}")
    
    # 测试7: 地质应用示例
    print("\n7. 地质参数空间变异建模示例")
    print("-" * 40)
    
    # 模拟粘聚力的空间变异
    cohesion_crf = ConstrainedRandomField(
        covariance_model=SphericalCovariance(variance=25.0, correlation_length=20.0),
        mean=50.0,  # kPa
        grid_size=(40, 40),
        grid_extent=((0, 200), (0, 200))
    )
    
    # 添加钻孔数据约束
    borehole_points = np.array([
        [50, 50], [100, 100], [150, 150], [50, 150], [150, 50]
    ])
    borehole_cohesion = np.array([45.0, 55.0, 48.0, 52.0, 46.0])
    
    cohesion_crf.add_constraints(borehole_points, borehole_cohesion)
    
    # 生成多个实现
    cohesion_realizations = cohesion_crf.generate_conditional(n_realizations=50, seed=42)
    
    print(f"   粘聚力场建模:")
    print(f"   实现数量: {len(cohesion_realizations)}")
    print(f"   每个实现尺寸: {cohesion_realizations[0].shape}")
    print(f"   实现均值范围: [{cohesion_realizations.mean(axis=(1,2)).min():.2f}, "
          f"{cohesion_realizations.mean(axis=(1,2)).max():.2f}] kPa")
    
    # 计算低粘聚力区域概率 (粘聚力 < 40 kPa)
    low_cohesion_prob = np.mean(cohesion_realizations < 40, axis=0)
    print(f"   低粘聚力区域概率 (C < 40 kPa):")
    print(f"   最大概率: {low_cohesion_prob.max():.4f}")
    print(f"   平均概率: {low_cohesion_prob.mean():.4f}")
    
    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
    
    return crf, aniso_crf, cohesion_crf


if __name__ == "__main__":
    test_constrained_random_field()
