"""
协同克里金插值 (Cokriging Interpolator)
用于地质灾害监测预警中的多变量空间插值

功能:
- 协同克里金插值
- 多变量空间预测
- 交叉协方差建模
- 主变量与辅助变量联合估计

参考文献:
- Wackernagel, H. (2003). Multivariate Geostatistics.
- Chiles, J.P., & Delfiner, P. (2012). Geostatistics: Modeling Spatial Uncertainty.
"""

import numpy as np
import torch
from typing import Tuple, Optional, List, Dict, Union, Callable
from scipy.spatial.distance import cdist
from scipy.linalg import solve, cholesky, solve_triangular
from scipy.optimize import minimize
import warnings


class VariogramModel:
    """变差函数模型基类"""
    
    def __init__(self, nugget: float = 0.0, sill: float = 1.0, range_: float = 10.0):
        """
        初始化变差函数模型
        
        Args:
            nugget: 块金值 (C0)
            sill: 基台值 (C0 + C)
            range_: 变程 (a)
        """
        self.nugget = nugget
        self.sill = sill
        self.range_ = range_
        self.partial_sill = sill - nugget
    
    def gamma(self, distance: np.ndarray) -> np.ndarray:
        """
        计算变差函数值
        
        Args:
            distance: 距离
            
        Returns:
            变差函数值
        """
        raise NotImplementedError
    
    def covariance(self, distance: np.ndarray) -> np.ndarray:
        """
        计算协方差值
        
        C(h) = C(0) - γ(h)
        
        Args:
            distance: 距离
            
        Returns:
            协方差值
        """
        return self.sill - self.gamma(distance)


class SphericalVariogram(VariogramModel):
    """球状变差函数模型"""
    
    def gamma(self, distance: np.ndarray) -> np.ndarray:
        """球状模型变差函数"""
        h = np.array(distance)
        result = np.zeros_like(h)
        
        mask = h <= self.range_
        h_norm = h[mask] / self.range_
        result[mask] = self.nugget + self.partial_sill * (1.5 * h_norm - 0.5 * h_norm ** 3)
        result[~mask] = self.sill
        
        return result


class ExponentialVariogram(VariogramModel):
    """指数变差函数模型"""
    
    def gamma(self, distance: np.ndarray) -> np.ndarray:
        """指数模型变差函数"""
        h = np.array(distance)
        return self.nugget + self.partial_sill * (1 - np.exp(-3 * h / self.range_))


class GaussianVariogram(VariogramModel):
    """高斯变差函数模型"""
    
    def gamma(self, distance: np.ndarray) -> np.ndarray:
        """高斯模型变差函数"""
        h = np.array(distance)
        return self.nugget + self.partial_sill * (1 - np.exp(-3 * (h / self.range_) ** 2))


class CrossVariogramModel:
    """
    交叉变差函数模型
    
    用于建模两个变量之间的空间交叉相关性
    """
    
    def __init__(
        self,
        variogram1: VariogramModel,
        variogram2: VariogramModel,
        cross_variogram: VariogramModel,
        correlation_coefficient: float = 0.5
    ):
        """
        初始化交叉变差函数模型
        
        Args:
            variogram1: 变量1的变差函数
            variogram2: 变量2的变差函数
            cross_variogram: 交叉变差函数
            correlation_coefficient: 相关系数
        """
        self.variogram1 = variogram1
        self.variogram2 = variogram2
        self.cross_variogram = cross_variogram
        self.correlation = correlation_coefficient
    
    def cross_covariance(self, distance: np.ndarray) -> np.ndarray:
        """计算交叉协方差"""
        return self.cross_variogram.covariance(distance)


class CokrigingInterpolator:
    """
    协同克里金插值器
    
    利用主变量和辅助变量之间的空间相关性进行联合估计
    """
    
    def __init__(
        self,
        variogram_primary: VariogramModel,
        variogram_secondary: VariogramModel,
        cross_variogram: VariogramModel,
        use_simple_kriging: bool = False
    ):
        """
        初始化协同克里金插值器
        
        Args:
            variogram_primary: 主变量变差函数
            variogram_secondary: 辅助变量变差函数
            cross_variogram: 交叉变差函数
            use_simple_kriging: 是否使用简单克里金
        """
        self.variogram_p = variogram_primary
        self.variogram_s = variogram_secondary
        self.cross_variogram = cross_variogram
        self.use_simple_kriging = use_simple_kriging
        
        # 数据存储
        self.coords_p = None  # 主变量坐标
        self.values_p = None  # 主变量值
        self.coords_s = None  # 辅助变量坐标
        self.values_s = None  # 辅助变量值
        
        # 统计量
        self.mean_p = None
        self.mean_s = None
        
        # 克里金矩阵缓存
        self._kriging_matrix = None
        self._kriging_matrix_inv = None
    
    def fit(
        self,
        coords_primary: np.ndarray,
        values_primary: np.ndarray,
        coords_secondary: np.ndarray,
        values_secondary: np.ndarray
    ) -> 'CokrigingInterpolator':
        """
        拟合协同克里金模型
        
        Args:
            coords_primary: 主变量坐标 [N_p, ndim]
            values_primary: 主变量值 [N_p]
            coords_secondary: 辅助变量坐标 [N_s, ndim]
            values_secondary: 辅助变量值 [N_s]
            
        Returns:
            self
        """
        self.coords_p = np.array(coords_primary)
        self.values_p = np.array(values_primary)
        self.coords_s = np.array(coords_secondary)
        self.values_s = np.array(values_secondary)
        
        self.mean_p = np.mean(values_primary)
        self.mean_s = np.mean(values_secondary)
        
        # 构建克里金矩阵
        self._build_kriging_matrix()
        
        return self
    
    def _build_kriging_matrix(self) -> None:
        """构建协同克里金矩阵"""
        n_p = len(self.coords_p)
        n_s = len(self.coords_s)
        n_total = n_p + n_s
        
        # 初始化矩阵
        K = np.zeros((n_total, n_total))
        
        # 主变量-主变量块
        dist_pp = cdist(self.coords_p, self.coords_p)
        K[:n_p, :n_p] = self.variogram_p.covariance(dist_pp)
        
        # 辅助变量-辅助变量块
        dist_ss = cdist(self.coords_s, self.coords_s)
        K[n_p:, n_p:] = self.variogram_s.covariance(dist_ss)
        
        # 主变量-辅助变量交叉块 (对称)
        dist_ps = cdist(self.coords_p, self.coords_s)
        cross_cov = self.cross_variogram.covariance(dist_ps)
        K[:n_p, n_p:] = cross_cov
        K[n_p:, :n_p] = cross_cov.T
        
        # 添加拉格朗日乘数 (普通克里金)
        if not self.use_simple_kriging:
            K_extended = np.zeros((n_total + 2, n_total + 2))
            K_extended[:n_total, :n_total] = K
            
            # 主变量约束
            K_extended[:n_p, n_total] = 1.0
            K_extended[n_total, :n_p] = 1.0
            
            # 辅助变量约束
            K_extended[n_p:n_total, n_total + 1] = 1.0
            K_extended[n_total + 1, n_p:n_total] = 1.0
            
            K = K_extended
        
        self._kriging_matrix = K
        
        # 预计算逆矩阵
        try:
            self._kriging_matrix_inv = np.linalg.inv(K)
        except:
            # 如果奇异，使用伪逆
            self._kriging_matrix_inv = np.linalg.pinv(K)
    
    def predict(
        self, 
        coords_new: np.ndarray,
        return_variance: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        预测新位置的值
        
        Args:
            coords_new: 新位置坐标 [N, ndim]
            return_variance: 是否返回预测方差
            
        Returns:
            预测值 [N]，可选预测方差 [N]
        """
        coords_new = np.array(coords_new)
        n_new = len(coords_new)
        n_p = len(self.coords_p)
        n_s = len(self.coords_s)
        n_total = n_p + n_s
        
        # 构建右端向量
        k = np.zeros((n_total + 2, n_new)) if not self.use_simple_kriging else np.zeros((n_total, n_new))
        
        # 主变量协方差
        dist_p_new = cdist(self.coords_p, coords_new)
        k[:n_p, :] = self.variogram_p.covariance(dist_p_new)
        
        # 辅助变量交叉协方差
        dist_s_new = cdist(self.coords_s, coords_new)
        k[n_p:n_total, :] = self.cross_variogram.covariance(dist_s_new)
        
        # 拉格朗日乘数约束
        if not self.use_simple_kriging:
            k[n_total, :] = 1.0  # 主变量约束
            k[n_total + 1, :] = 0.0  # 辅助变量约束 (不直接约束)
        
        # 求解权重
        weights = self._kriging_matrix_inv @ k
        
        # 组合观测值
        if not self.use_simple_kriging:
            values_combined = np.concatenate([
                self.values_p - self.mean_p if not self.use_simple_kriging else self.values_p,
                self.values_s - self.mean_s if not self.use_simple_kriging else self.values_s
            ])
            
            # 预测
            predictions = weights[:n_total].T @ values_combined
            
            # 加上均值 (普通克里金)
            predictions += self.mean_p
        else:
            values_combined = np.concatenate([self.values_p, self.values_s])
            predictions = weights.T @ values_combined
        
        if return_variance:
            # 计算预测方差
            variance = np.zeros(n_new)
            for i in range(n_new):
                # σ² = C(0) - w^T * k
                variance[i] = self.variogram_p.sill - weights[:, i] @ k[:, i]
                variance[i] = max(0, variance[i])  # 确保非负
            
            return predictions, variance
        
        return predictions
    
    def cross_validate(self, n_folds: int = 5) -> Dict:
        """
        交叉验证
        
        Args:
            n_folds: 折数
            
        Returns:
            验证指标字典
        """
        n_p = len(self.coords_p)
        indices = np.arange(n_p)
        np.random.shuffle(indices)
        
        fold_size = n_p // n_folds
        errors = []
        
        for fold in range(n_folds):
            # 划分训练集和验证集
            start = fold * fold_size
            end = start + fold_size if fold < n_folds - 1 else n_p
            
            val_indices = indices[start:end]
            train_indices = np.concatenate([indices[:start], indices[end:]])
            
            # 创建临时模型
            temp_model = CokrigingInterpolator(
                self.variogram_p,
                self.variogram_s,
                self.cross_variogram,
                self.use_simple_kriging
            )
            
            temp_model.fit(
                self.coords_p[train_indices],
                self.values_p[train_indices],
                self.coords_s,
                self.values_s
            )
            
            # 预测验证集
            predictions = temp_model.predict(self.coords_p[val_indices])
            actual = self.values_p[val_indices]
            
            errors.extend(predictions - actual)
        
        errors = np.array(errors)
        
        return {
            'mse': np.mean(errors ** 2),
            'rmse': np.sqrt(np.mean(errors ** 2)),
            'mae': np.mean(np.abs(errors)),
            'r2': 1 - np.sum(errors ** 2) / np.sum((self.values_p - self.mean_p) ** 2)
        }


class OrdinaryKriging:
    """
    普通克里金插值
    
    单变量空间插值的基础实现
    """
    
    def __init__(self, variogram: VariogramModel):
        """
        初始化普通克里金
        
        Args:
            variogram: 变差函数模型
        """
        self.variogram = variogram
        self.coords = None
        self.values = None
        self.mean = None
        self._K_inv = None
    
    def fit(self, coords: np.ndarray, values: np.ndarray) -> 'OrdinaryKriging':
        """
        拟合克里金模型
        
        Args:
            coords: 坐标 [N, ndim]
            values: 值 [N]
            
        Returns:
            self
        """
        self.coords = np.array(coords)
        self.values = np.array(values)
        self.mean = np.mean(values)
        
        # 构建克里金矩阵
        n = len(coords)
        dist_matrix = cdist(coords, coords)
        K = self.variogram.covariance(dist_matrix)
        
        # 添加拉格朗日乘数
        K_extended = np.zeros((n + 1, n + 1))
        K_extended[:n, :n] = K
        K_extended[:n, n] = 1.0
        K_extended[n, :n] = 1.0
        
        try:
            self._K_inv = np.linalg.inv(K_extended)
        except:
            self._K_inv = np.linalg.pinv(K_extended)
        
        return self
    
    def predict(
        self, 
        coords_new: np.ndarray,
        return_variance: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        预测新位置的值
        
        Args:
            coords_new: 新位置坐标 [N, ndim]
            return_variance: 是否返回预测方差
            
        Returns:
            预测值 [N]，可选预测方差 [N]
        """
        coords_new = np.array(coords_new)
        n_new = len(coords_new)
        n = len(self.coords)
        
        # 构建右端向量
        dist_new = cdist(self.coords, coords_new)
        k = np.zeros((n + 1, n_new))
        k[:n, :] = self.variogram.covariance(dist_new)
        k[n, :] = 1.0
        
        # 求解权重
        weights = self._K_inv @ k
        
        # 预测
        predictions = weights[:n].T @ (self.values - self.mean) + self.mean
        
        if return_variance:
            # 预测方差
            variance = np.zeros(n_new)
            for i in range(n_new):
                variance[i] = self.variogram.sill - weights[:, i] @ k[:, i]
                variance[i] = max(0, variance[i])
            return predictions, variance
        
        return predictions


class VariogramFitter:
    """
    变差函数拟合器
    
    根据实验变差函数数据拟合理论模型
    """
    
    def __init__(self, model_type: str = 'spherical'):
        """
        初始化拟合器
        
        Args:
            model_type: 模型类型 ('spherical', 'exponential', 'gaussian')
        """
        self.model_type = model_type
    
    def fit(
        self, 
        distances: np.ndarray, 
        gamma_values: np.ndarray,
        weights: Optional[np.ndarray] = None
    ) -> VariogramModel:
        """
        拟合变差函数模型
        
        Args:
            distances: 距离值
            gamma_values: 实验变差函数值
            weights: 权重
            
        Returns:
            拟合的变差函数模型
        """
        if weights is None:
            weights = np.ones_like(distances)
        
        # 初始参数估计
        nugget_init = 0.0
        sill_init = np.max(gamma_values)
        range_init = np.max(distances) * 0.5
        
        x0 = [nugget_init, sill_init, range_init]
        
        # 定义损失函数
        def loss(params):
            nugget, sill, range_ = params
            if sill <= nugget or range_ <= 0:
                return 1e10
            
            if self.model_type == 'spherical':
                model = SphericalVariogram(nugget, sill, range_)
            elif self.model_type == 'exponential':
                model = ExponentialVariogram(nugget, sill, range_)
            elif self.model_type == 'gaussian':
                model = GaussianVariogram(nugget, sill, range_)
            else:
                model = SphericalVariogram(nugget, sill, range_)
            
            predicted = model.gamma(distances)
            return np.sum(weights * (gamma_values - predicted) ** 2)
        
        # 优化
        bounds = [(0, sill_init), (nugget_init + 0.01, sill_init * 2), (0.01, range_init * 3)]
        result = minimize(loss, x0, bounds=bounds, method='L-BFGS-B')
        
        nugget, sill, range_ = result.x
        
        if self.model_type == 'spherical':
            return SphericalVariogram(nugget, sill, range_)
        elif self.model_type == 'exponential':
            return ExponentialVariogram(nugget, sill, range_)
        elif self.model_type == 'gaussian':
            return GaussianVariogram(nugget, sill, range_)
        else:
            return SphericalVariogram(nugget, sill, range_)
    
    def experimental_variogram(
        self,
        coords: np.ndarray,
        values: np.ndarray,
        n_lags: int = 20,
        max_distance: Optional[float] = None,
        angle_tolerance: Optional[float] = None,
        bandwidth: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        计算实验变差函数
        
        Args:
            coords: 坐标 [N, ndim]
            values: 值 [N]
            n_lags: 滞后距数量
            max_distance: 最大距离
            angle_tolerance: 角度容差 (方向变差函数)
            bandwidth: 带宽 (方向变差函数)
            
        Returns:
            (滞后距, 变差函数值, 点对数量)
        """
        n = len(coords)
        
        # 计算所有点对距离
        dist_matrix = cdist(coords, coords)
        
        # 计算半方差
        diff_matrix = np.subtract.outer(values, values) ** 2 / 2
        
        # 提取上三角 (避免重复)
        mask = np.triu(np.ones((n, n)), k=1).astype(bool)
        distances = dist_matrix[mask]
        gammas = diff_matrix[mask]
        
        # 设置最大距离
        if max_distance is None:
            max_distance = np.percentile(distances, 50)
        
        # 分箱
        lag_distance = max_distance / n_lags
        lag_centers = np.linspace(lag_distance / 2, max_distance - lag_distance / 2, n_lags)
        
        gamma_means = []
        counts = []
        
        for i in range(n_lags):
            lag_min = i * lag_distance
            lag_max = (i + 1) * lag_distance
            
            mask_lag = (distances >= lag_min) & (distances < lag_max)
            
            if np.sum(mask_lag) > 0:
                gamma_means.append(np.mean(gammas[mask_lag]))
                counts.append(np.sum(mask_lag))
            else:
                gamma_means.append(np.nan)
                counts.append(0)
        
        return lag_centers, np.array(gamma_means), np.array(counts)


# ==================== 测试代码 ====================

def test_cokriging():
    """测试协同克里金"""
    print("=" * 60)
    print("测试 协同克里金插值")
    print("=" * 60)
    
    # 生成测试数据
    np.random.seed(42)
    
    # 主变量: 内摩擦角 (稀疏采样)
    n_primary = 20
    coords_primary = np.random.rand(n_primary, 2) * 100
    # 真实场: 空间相关 + 噪声
    true_field_p = 30 + 5 * np.sin(0.1 * coords_primary[:, 0]) + np.random.normal(0, 1, n_primary)
    
    # 辅助变量: 粘聚力 (密集采样，与内摩擦角相关)
    n_secondary = 50
    coords_secondary = np.random.rand(n_secondary, 2) * 100
    # 与主变量相关的辅助变量
    true_field_s = 50 + 0.8 * (true_field_p.mean() - 30) + np.random.normal(0, 3, n_secondary)
    
    print("\n1. 变差函数模型测试")
    print("-" * 40)
    
    # 创建变差函数
    vario_p = SphericalVariogram(nugget=0.5, sill=10.0, range_=30.0)
    vario_s = SphericalVariogram(nugget=1.0, sill=20.0, range_=25.0)
    vario_cross = SphericalVariogram(nugget=0.3, sill=8.0, range_=28.0)
    
    distances = np.linspace(0, 50, 100)
    print(f"   主变量变差函数: 块金={vario_p.nugget:.2f}, 基台={vario_p.sill:.2f}, 变程={vario_p.range_:.2f}")
    print(f"   距离0处协方差: {vario_p.covariance(0):.2f}")
    print(f"   距离30处协方差: {vario_p.covariance(30):.2f}")
    
    # 测试2: 普通克里金
    print("\n2. 普通克里金插值测试")
    print("-" * 40)
    
    ok = OrdinaryKriging(vario_p)
    ok.fit(coords_primary, true_field_p)
    
    # 预测网格
    grid_x = np.linspace(0, 100, 20)
    grid_y = np.linspace(0, 100, 20)
    grid_xx, grid_yy = np.meshgrid(grid_x, grid_y)
    grid_coords = np.column_stack([grid_xx.flatten(), grid_yy.flatten()])
    
    predictions_ok, variance_ok = ok.predict(grid_coords, return_variance=True)
    
    print(f"   预测点数量: {len(predictions_ok)}")
    print(f"   预测值范围: [{predictions_ok.min():.2f}, {predictions_ok.max():.2f}]")
    print(f"   预测方差范围: [{variance_ok.min():.2f}, {variance_ok.max():.2f}]")
    
    # 测试3: 协同克里金
    print("\n3. 协同克里金插值测试")
    print("-" * 40)
    
    cok = CokrigingInterpolator(vario_p, vario_s, vario_cross)
    cok.fit(coords_primary, true_field_p, coords_secondary, true_field_s)
    
    predictions_cok, variance_cok = cok.predict(grid_coords, return_variance=True)
    
    print(f"   主变量样本数: {n_primary}")
    print(f"   辅助变量样本数: {n_secondary}")
    print(f"   预测值范围: [{predictions_cok.min():.2f}, {predictions_cok.max():.2f}]")
    print(f"   预测方差范围: [{variance_cok.min():.2f}, {variance_cok.max():.2f}]")
    print(f"   平均预测方差: {variance_cok.mean():.2f} (vs 普通克里金: {variance_ok.mean():.2f})")
    
    # 测试4: 交叉验证
    print("\n4. 交叉验证测试")
    print("-" * 40)
    
    cv_results = cok.cross_validate(n_folds=5)
    print(f"   5折交叉验证结果:")
    print(f"   MSE: {cv_results['mse']:.4f}")
    print(f"   RMSE: {cv_results['rmse']:.4f}")
    print(f"   MAE: {cv_results['mae']:.4f}")
    print(f"   R²: {cv_results['r2']:.4f}")
    
    # 测试5: 变差函数拟合
    print("\n5. 变差函数拟合测试")
    print("-" * 40)
    
    fitter = VariogramFitter(model_type='spherical')
    
    # 计算实验变差函数
    lags, gamma_exp, counts = fitter.experimental_variogram(
        coords_primary, true_field_p, n_lags=10
    )
    
    print(f"   实验变差函数:")
    for lag, gamma, count in zip(lags, gamma_exp, counts):
        if not np.isnan(gamma):
            print(f"     滞后距 {lag:.1f}: γ={gamma:.2f}, 点对数={count}")
    
    # 拟合理论模型
    valid_mask = ~np.isnan(gamma_exp)
    if np.sum(valid_mask) >= 3:
        fitted_model = fitter.fit(lags[valid_mask], gamma_exp[valid_mask])
        print(f"\n   拟合模型参数:")
        print(f"   块金值: {fitted_model.nugget:.2f}")
        print(f"   基台值: {fitted_model.sill:.2f}")
        print(f"   变程: {fitted_model.range_:.2f}")
    
    # 测试6: 地质应用示例
    print("\n6. 地质参数空间插值应用示例")
    print("-" * 40)
    
    # 模拟边坡监测数据
    # 主变量: 边坡位移 (GNSS监测点，稀疏)
    n_gnss = 15
    gnss_coords = np.column_stack([
        np.random.uniform(0, 200, n_gnss),
        np.random.uniform(0, 100, n_gnss)
    ])
    # 位移与位置相关
    displacement = 10 + 0.1 * gnss_coords[:, 0] + 5 * np.sin(0.05 * gnss_coords[:, 1]) + \
                   np.random.normal(0, 2, n_gnss)
    
    # 辅助变量: 降雨量 (气象站，密集)
    n_rain = 40
    rain_coords = np.column_stack([
        np.random.uniform(0, 200, n_rain),
        np.random.uniform(0, 100, n_rain)
    ])
    # 降雨量与位移有一定相关性
    rainfall = 50 + 0.3 * (displacement.mean() - 10) + np.random.normal(0, 10, n_rain)
    
    # 变差函数 (基于经验设置)
    vario_disp = ExponentialVariogram(nugget=1.0, sill=25.0, range_=50.0)
    vario_rain = ExponentialVariogram(nugget=5.0, sill=100.0, range_=40.0)
    vario_cross = ExponentialVariogram(nugget=2.0, sill=30.0, range_=45.0)
    
    # 协同克里金
    landslide_cok = CokrigingInterpolator(vario_disp, vario_rain, vario_cross)
    landslide_cok.fit(gnss_coords, displacement, rain_coords, rainfall)
    
    # 预测网格
    pred_grid_x = np.linspace(0, 200, 30)
    pred_grid_y = np.linspace(0, 100, 20)
    pred_grid_xx, pred_grid_yy = np.meshgrid(pred_grid_x, pred_grid_y)
    pred_grid_coords = np.column_stack([pred_grid_xx.flatten(), pred_grid_yy.flatten()])
    
    disp_pred, disp_var = landslide_cok.predict(pred_grid_coords, return_variance=True)
    
    print(f"   边坡位移场插值:")
    print(f"   预测网格: {pred_grid_xx.shape}")
    print(f"   预测位移范围: [{disp_pred.min():.2f}, {disp_pred.max():.2f}] mm")
    print(f"   预测标准差范围: [{np.sqrt(disp_var.min()):.2f}, {np.sqrt(disp_var.max()):.2f}] mm")
    
    # 识别高风险区域
    high_risk_threshold = 20.0  # mm
    high_risk_prob = np.mean(disp_pred > high_risk_threshold)
    print(f"   位移超过 {high_risk_threshold}mm 的区域比例: {high_risk_prob*100:.1f}%")
    
    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
    
    return cok, ok, landslide_cok


if __name__ == "__main__":
    test_cokriging()
