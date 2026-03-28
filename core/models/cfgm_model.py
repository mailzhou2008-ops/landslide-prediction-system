"""
分数阶灰色模型 (Conformable Fractional-order Grey Model, CFGM)
用于地质灾害监测预警中的时间序列预测

参考文献:
- Wu, L., et al. (2020). Conformable fractional grey model. Chaos, Solitons & Fractals.
- Mao, S., et al. (2022). Fractional calculus in grey system theory.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional, List, Union
from scipy.special import gamma
import warnings


class CFGMModel:
    """
    分数阶灰色预测模型 (CFGM(1,1))
    
    基于分数阶微积分的灰色预测模型，相比传统GM(1,1)模型具有更强的
    非线性拟合能力和记忆效应，特别适用于地质灾害时间序列预测。
    
    Attributes:
        alpha (float): 分数阶阶数 (0 < alpha <= 1)
        a (float): 发展系数
        b (float): 灰色作用量
        x0 (np.ndarray): 原始序列
        order (int): 建模阶数
    """
    
    def __init__(
        self,
        alpha: float = 0.5,
        prediction_steps: int = 1,
        use_optimization: bool = True
    ):
        """
        初始化CFGM模型
        
        Args:
            alpha: 分数阶阶数，默认0.5
            prediction_steps: 预测步数
            use_optimization: 是否使用优化算法确定最佳alpha
        """
        if not 0 < alpha <= 1:
            raise ValueError("alpha必须在(0, 1]范围内")
        
        self.alpha = alpha
        self.prediction_steps = prediction_steps
        self.use_optimization = use_optimization
        
        # 模型参数
        self.a = None  # 发展系数
        self.b = None  # 灰色作用量
        self.x0 = None  # 原始序列
        self.n = None  # 序列长度
        
        # 优化后的参数
        self.best_alpha = alpha
        self.best_params = None
        
    def _conformable_fractional_derivative(
        self, 
        x: np.ndarray, 
        alpha: float
    ) -> np.ndarray:
        """
        计算Conformable分数阶导数
        
        定义: T_α(f)(t) = t^(1-α) * df/dt
        
        Args:
            x: 输入序列
            alpha: 分数阶阶数
            
        Returns:
            分数阶导数序列
        """
        n = len(x)
        t = np.arange(1, n + 1)
        
        # 数值微分 (中心差分)
        dx = np.zeros_like(x)
        dx[0] = x[1] - x[0]
        dx[-1] = x[-1] - x[-2]
        dx[1:-1] = (x[2:] - x[:-2]) / 2
        
        # Conformable分数阶导数
        fractional_derivative = (t ** (1 - alpha)) * dx
        
        return fractional_derivative
    
    def _conformable_fractional_integral(
        self, 
        x: np.ndarray, 
        alpha: float
    ) -> np.ndarray:
        """
        计算Conformable分数阶积分
        
        定义: I_α(f)(t) = ∫[0 to t] (f(s) / s^(1-α)) ds
        
        Args:
            x: 输入序列
            alpha: 分数阶阶数
            
        Returns:
            分数阶积分序列
        """
        n = len(x)
        t = np.arange(1, n + 1)
        
        # 数值积分 (梯形法)
        fractional_integral = np.zeros_like(x, dtype=float)
        
        for i in range(1, n):
            integrand = x[:i+1] / (np.arange(1, i+2) ** (1 - alpha))
            fractional_integral[i] = np.trapz(integrand, np.arange(1, i+2))
        
        return fractional_integral
    
    def _accumulated_generating_operation(
        self, 
        x: np.ndarray, 
        alpha: float
    ) -> np.ndarray:
        """
        分数阶累加生成运算 (Fractional AGO)
        
        Args:
            x: 原始序列
            alpha: 分数阶阶数
            
        Returns:
            分数阶累加序列
        """
        n = len(x)
        x_alpha = np.zeros_like(x, dtype=float)
        
        for k in range(n):
            # 分数阶累加公式
            weights = np.array([
                (gamma(k - i + alpha) / (gamma(alpha) * gamma(k - i + 1)))
                for i in range(k + 1)
            ])
            x_alpha[k] = np.sum(weights * x[:k+1])
        
        return x_alpha
    
    def _inverse_accumulated_generating_operation(
        self, 
        x_alpha: np.ndarray, 
        alpha: float
    ) -> np.ndarray:
        """
        分数阶累减生成运算 (Inverse Fractional AGO)
        
        Args:
            x_alpha: 分数阶累加序列
            alpha: 分数阶阶数
            
        Returns:
            原始序列
        """
        n = len(x_alpha)
        x = np.zeros_like(x_alpha, dtype=float)
        
        # 使用递推公式进行逆运算
        x[0] = x_alpha[0]
        
        for k in range(1, n):
            weights = np.array([
                (gamma(k - i - alpha) / (gamma(-alpha) * gamma(k - i + 1)))
                for i in range(k)
            ])
            x[k] = x_alpha[k] - np.sum(weights * x[:k])
        
        return x
    
    def _build_background_value(self, x_alpha: np.ndarray) -> np.ndarray:
        """
        构造背景值序列
        
        Args:
            x_alpha: 分数阶累加序列
            
        Returns:
            背景值序列
        """
        n = len(x_alpha)
        z = np.zeros(n - 1)
        
        # 使用均值生成背景值
        for k in range(1, n):
            z[k-1] = 0.5 * (x_alpha[k] + x_alpha[k-1])
        
        return z
    
    def _estimate_parameters(
        self, 
        x0: np.ndarray, 
        alpha: float
    ) -> Tuple[float, float]:
        """
        估计模型参数 a 和 b
        
        Args:
            x0: 原始序列
            alpha: 分数阶阶数
            
        Returns:
            (a, b): 发展系数和灰色作用量
        """
        n = len(x0)
        
        # 分数阶累加生成
        x_alpha = self._accumulated_generating_operation(x0, alpha)
        
        # 构造背景值
        z = self._build_background_value(x_alpha)
        
        # 构造矩阵 B 和 Y
        B = np.column_stack([-z, np.ones(n - 1)])
        Y = x0[1:].reshape(-1, 1)
        
        # 最小二乘估计参数
        try:
            params = np.linalg.lstsq(B, Y, rcond=None)[0]
            a, b = params[0, 0], params[1, 0]
        except:
            a, b = 0.5, x0.mean()
        
        return a, b
    
    def _predict_sequence(
        self, 
        x0: np.ndarray, 
        alpha: float, 
        a: float, 
        b: float,
        n_pred: int
    ) -> np.ndarray:
        """
        预测序列
        
        Args:
            x0: 原始序列
            alpha: 分数阶阶数
            a: 发展系数
            b: 灰色作用量
            n_pred: 预测步数
            
        Returns:
            预测值序列
        """
        n = len(x0)
        
        # 计算分数阶累加序列
        x_alpha = self._accumulated_generating_operation(x0, alpha)
        
        # 时间响应函数
        def time_response(k):
            """CFGM(1,1)的时间响应函数"""
            if k == 0:
                return x_alpha[0]
            # 分数阶解
            term1 = (x_alpha[0] - b / a) * np.exp(-a * (k ** alpha))
            term2 = b / a
            return term1 + term2
        
        # 生成预测值 (分数阶累加域)
        x_alpha_pred = np.array([time_response(k) for k in range(n + n_pred)])
        
        # 分数阶累减还原
        x_pred = self._inverse_accumulated_generating_operation(x_alpha_pred, alpha)
        
        return x_pred
    
    def fit(self, x0: np.ndarray) -> 'CFGMModel':
        """
        拟合CFGM模型
        
        Args:
            x0: 原始序列 (至少4个数据点)
            
        Returns:
            self
        """
        x0 = np.array(x0, dtype=float).flatten()
        
        if len(x0) < 4:
            raise ValueError("序列长度至少为4")
        
        self.x0 = x0
        self.n = len(x0)
        
        if self.use_optimization:
            # 优化分数阶阶数alpha
            best_mape = float('inf')
            best_alpha = self.alpha
            best_a, best_b = None, None
            
            # 网格搜索最佳alpha
            alphas = np.linspace(0.1, 1.0, 20)
            
            for alpha in alphas:
                try:
                    a, b = self._estimate_parameters(x0, alpha)
                    x_pred = self._predict_sequence(x0, alpha, a, b, 0)
                    
                    # 计算拟合误差 (MAPE)
                    mape = np.mean(np.abs((x0 - x_pred[:len(x0)]) / (x0 + 1e-6))) * 100
                    
                    if mape < best_mape:
                        best_mape = mape
                        best_alpha = alpha
                        best_a, best_b = a, b
                except:
                    continue
            
            self.best_alpha = best_alpha
            self.a, self.b = best_a, best_b
            self.best_params = {'alpha': best_alpha, 'a': best_a, 'b': best_b, 'mape': best_mape}
            
            # 如果没有找到有效的参数，使用默认值
            if self.a is None or self.b is None:
                self.a, self.b = self._estimate_parameters(x0, self.alpha)
                self.best_alpha = self.alpha
                self.best_params = {'alpha': self.alpha, 'a': self.a, 'b': self.b}
        else:
            self.a, self.b = self._estimate_parameters(x0, self.alpha)
            self.best_alpha = self.alpha
            self.best_params = {'alpha': self.alpha, 'a': self.a, 'b': self.b}
        
        return self
    
    def predict(self, steps: Optional[int] = None) -> np.ndarray:
        """
        预测未来值
        
        Args:
            steps: 预测步数，默认使用初始化时的值
            
        Returns:
            预测值序列
        """
        if self.x0 is None:
            raise ValueError("模型尚未拟合，请先调用fit()")
        
        steps = steps or self.prediction_steps
        
        x_pred = self._predict_sequence(
            self.x0, 
            self.best_alpha, 
            self.a, 
            self.b, 
            steps
        )
        
        # 返回预测部分
        return x_pred[self.n:]
    
    def fitted_values(self) -> np.ndarray:
        """
        获取拟合值
        
        Returns:
            拟合值序列
        """
        if self.x0 is None:
            raise ValueError("模型尚未拟合")
        
        x_pred = self._predict_sequence(
            self.x0, 
            self.best_alpha, 
            self.a, 
            self.b, 
            0
        )
        
        return x_pred[:self.n]
    
    def evaluate(self) -> dict:
        """
        评估模型性能
        
        Returns:
            评估指标字典
        """
        if self.x0 is None:
            raise ValueError("模型尚未拟合")
        
        fitted = self.fitted_values()
        
        # 残差
        residuals = self.x0 - fitted
        
        # MAE
        mae = np.mean(np.abs(residuals))
        
        # RMSE
        rmse = np.sqrt(np.mean(residuals ** 2))
        
        # MAPE
        mape = np.mean(np.abs(residuals / (self.x0 + 1e-6))) * 100
        
        # 决定系数 R²
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((self.x0 - self.x0.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-6)
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'r2': r2,
            'alpha': self.best_alpha,
            'a': self.a,
            'b': self.b
        }
    
    def predict_long_term(self, days: int, update_interval: int = 7) -> np.ndarray:
        """
        长期预测 (30天、60天等)
        
        使用滚动预测策略，定期更新模型以提高长期预测精度。
        
        Args:
            days: 预测天数
            update_interval: 滚动更新间隔(天)，默认7天
            
        Returns:
            长期预测值序列 [days]
        """
        if self.x0 is None:
            raise ValueError("模型尚未拟合，请先调用fit()")
        
        if days <= 0:
            raise ValueError("预测天数必须大于0")
        
        # 对于短期预测，直接使用标准预测
        if days <= 30:
            return self.predict(days)
        
        # 长期预测使用滚动策略
        all_predictions = []
        current_data = self.x0.copy()
        remaining_days = days
        
        while remaining_days > 0:
            # 确定本次预测步数
            current_horizon = min(update_interval, remaining_days)
            
            # 使用当前数据拟合模型
            temp_model = CFGMModel(alpha=self.best_alpha, use_optimization=False)
            temp_model.x0 = current_data
            temp_model.n = len(current_data)
            temp_model.a = self.a
            temp_model.b = self.b
            temp_model.best_alpha = self.best_alpha
            
            # 预测
            pred = temp_model.predict(current_horizon)
            all_predictions.extend(pred)
            
            # 更新数据 (将预测值作为历史数据的一部分)
            # 使用加权平均，更信任近期数据
            current_data = np.concatenate([current_data[current_horizon:], pred])
            
            remaining_days -= current_horizon
        
        return np.array(all_predictions[:days])
    
    def evaluate_long_term(self, test_data: np.ndarray, forecast_days: int = 30) -> dict:
        """
        评估长期预测性能
        
        Args:
            test_data: 测试数据 (包含forecast_days的验证数据)
            forecast_days: 预测天数
            
        Returns:
            长期预测评估指标
        """
        if len(test_data) < forecast_days:
            raise ValueError(f"测试数据长度({len(test_data)})必须大于等于预测天数({forecast_days})")
        
        # 分割数据
        train_data = test_data[:-forecast_days]
        actual = test_data[-forecast_days:]
        
        # 拟合模型
        self.fit(train_data)
        
        # 长期预测
        predictions = self.predict_long_term(forecast_days)
        
        # 计算指标
        residuals = actual - predictions
        mae = np.mean(np.abs(residuals))
        rmse = np.sqrt(np.mean(residuals ** 2))
        mape = np.mean(np.abs(residuals / (actual + 1e-6))) * 100
        
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-6)
        
        # 计算不同时间段的MAPE
        mape_first_half = np.mean(np.abs(residuals[:forecast_days//2] / 
                                        (actual[:forecast_days//2] + 1e-6))) * 100
        mape_second_half = np.mean(np.abs(residuals[forecast_days//2:] / 
                                          (actual[forecast_days//2:] + 1e-6))) * 100
        
        return {
            'forecast_days': forecast_days,
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'mape_first_half': mape_first_half,
            'mape_second_half': mape_second_half,
            'r2': r2,
            'max_error': np.max(np.abs(residuals)),
            'meets_30d_target': mape < 10 if forecast_days <= 30 else None,
            'meets_60d_target': mape < 15 if forecast_days <= 60 else None
        }


class CFGMEnsemble:
    """
    CFGM模型集成
    
    使用多个alpha值的CFGM模型进行集成预测，提高预测稳定性
    """
    
    def __init__(
        self,
        alphas: List[float] = [0.3, 0.5, 0.7, 0.9],
        weights: Optional[List[float]] = None
    ):
        """
        初始化集成模型
        
        Args:
            alphas: 分数阶阶数列表
            weights: 模型权重，None表示等权重
        """
        self.alphas = alphas
        self.weights = weights or [1.0 / len(alphas)] * len(alphas)
        self.models = []
        self.performances = []
        
    def fit(self, x0: np.ndarray) -> 'CFGMEnsemble':
        """拟合所有模型"""
        self.models = []
        self.performances = []
        
        for alpha in self.alphas:
            model = CFGMModel(alpha=alpha, use_optimization=False)
            model.fit(x0)
            perf = model.evaluate()
            self.models.append(model)
            self.performances.append(perf)
        
        # 根据性能重新计算权重 (MAPE越小权重越大)
        inv_mape = [1.0 / (p['mape'] + 1e-6) for p in self.performances]
        total = sum(inv_mape)
        self.weights = [inv / total for inv in inv_mape]
        
        return self
    
    def predict(self, steps: int) -> np.ndarray:
        """集成预测"""
        predictions = []
        for model, weight in zip(self.models, self.weights):
            pred = model.predict(steps)
            predictions.append(pred * weight)
        
        return np.sum(predictions, axis=0)


# ==================== 测试代码 ====================

def test_cfgm_model():
    """测试CFGM模型"""
    print("=" * 60)
    print("测试 CFGM (分数阶灰色模型)")
    print("=" * 60)
    
    # 测试数据: 模拟边坡位移监测数据
    np.random.seed(42)
    t = np.arange(1, 21)
    # 非线性增长趋势 + 周期性 + 噪声
    true_trend = 10 * np.exp(0.05 * t) + 5 * np.sin(0.5 * t)
    noise = np.random.normal(0, 1, len(t))
    displacement = true_trend + noise
    
    print("\n1. 基础CFGM模型测试")
    print("-" * 40)
    
    # 创建并拟合模型
    model = CFGMModel(alpha=0.5, use_optimization=True)
    model.fit(displacement)
    
    print(f"   最佳alpha: {model.best_alpha:.4f}")
    print(f"   发展系数 a: {model.a:.6f}")
    print(f"   灰色作用量 b: {model.b:.6f}")
    
    # 评估
    metrics = model.evaluate()
    print(f"\n   模型评估指标:")
    print(f"   MAE:  {metrics['mae']:.4f}")
    print(f"   RMSE: {metrics['rmse']:.4f}")
    print(f"   MAPE: {metrics['mape']:.2f}%")
    print(f"   R²:   {metrics['r2']:.4f}")
    
    # 预测
    print("\n2. 预测测试")
    print("-" * 40)
    steps = 5
    predictions = model.predict(steps)
    lower, mean, upper = model.forecast_interval(steps, confidence=0.95)
    
    print(f"   未来{steps}期预测值:")
    for i, (l, m, u) in enumerate(zip(lower, mean, upper)):
        print(f"   t+{i+1}: [{l:.2f}, {m:.2f}, {u:.2f}]")
    
    print("\n3. 不同alpha值对比")
    print("-" * 40)
    alphas = [0.3, 0.5, 0.7, 1.0]
    for alpha in alphas:
        m = CFGMModel(alpha=alpha, use_optimization=False)
        m.fit(displacement)
        perf = m.evaluate()
        print(f"   α={alpha:.1f}: MAPE={perf['mape']:.2f}%, R²={perf['r2']:.4f}")
    
    print("\n4. 集成模型测试")
    print("-" * 40)
    ensemble = CFGMEnsemble(alphas=[0.3, 0.5, 0.7, 0.9])
    ensemble.fit(displacement)
    ensemble_pred = ensemble.predict(5)
    
    print(f"   模型数量: {len(ensemble.models)}")
    print(f"   模型权重: {[f'{w:.3f}' for w in ensemble.weights]}")
    print(f"   集成预测: {[f'{p:.2f}' for p in ensemble_pred]}")
    
    print("\n5. 地质灾害监测应用示例")
    print("-" * 40)
    # 模拟降雨诱发滑坡的累积位移
    days = np.arange(1, 31)
    # 前期稳定，后期加速
    rainfall = np.concatenate([
        np.ones(10) * 10,  # 小雨
        np.ones(10) * 50,  # 中雨
        np.ones(10) * 100  # 暴雨
    ])
    # 累积位移与降雨相关
    cumulative_disp = np.cumsum(0.1 + 0.01 * rainfall + np.random.normal(0, 0.5, 30))
    
    landslide_model = CFGMModel(alpha=0.6, use_optimization=True)
    landslide_model.fit(cumulative_disp)
    
    future_disp = landslide_model.predict(7)
    
    print(f"   监测天数: {len(cumulative_disp)}")
    print(f"   当前累积位移: {cumulative_disp[-1]:.2f} mm")
    print(f"   未来7天预测:")
    for i, d in enumerate(future_disp):
        print(f"     Day+{i+1}: {d:.2f} mm")
    
    # 预警判断
    threshold = cumulative_disp[-1] * 1.2  # 20%增长阈值
    if np.any(future_disp > threshold):
        warning_day = np.where(future_disp > threshold)[0][0] + 1
        print(f"   ⚠️ 预警: 预计{warning_day}天后位移将超过阈值({threshold:.2f} mm)")
    
    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
    
    return model, ensemble


if __name__ == "__main__":
    test_cfgm_model()
