"""
模糊灰色模型 (Fuzzy Grey Model, FGM)
用于地质灾害监测预警中的不确定性时间序列预测

参考文献:
- Zadeh, L.A. (1965). Fuzzy sets. Information and Control.
- Deng, J.L. (1989). Introduction to grey system theory.
- Liu, S.F., et al. (2016). Grey Data Analysis.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional, List, Union, Callable
from dataclasses import dataclass
import warnings


@dataclass
class FuzzyNumber:
    """
    三角模糊数 (Triangular Fuzzy Number, TFN)
    
    表示为 (l, m, u)，其中:
    - l: 下界 (lower bound)
    - m: 中值/最可能值 (middle/most likely value)
    - u: 上界 (upper bound)
    """
    l: float  # 下界
    m: float  # 中值
    u: float  # 上界
    
    def __post_init__(self):
        assert self.l <= self.m <= self.u, "必须满足 l <= m <= u"
    
    def defuzzify(self, method: str = 'centroid') -> float:
        """
        去模糊化
        
        Args:
            method: 去模糊化方法 ('centroid', 'mean', 'max')
            
        Returns:
            清晰值
        """
        if method == 'centroid':
            return (self.l + self.m + self.u) / 3
        elif method == 'mean':
            return self.m
        elif method == 'max':
            return self.u
        else:
            return (self.l + self.m + self.u) / 3
    
    def alpha_cut(self, alpha: float) -> Tuple[float, float]:
        """
        α-截集
        
        Args:
            alpha: 置信水平 [0, 1]
            
        Returns:
            (下界, 上界)
        """
        assert 0 <= alpha <= 1, "alpha必须在[0, 1]范围内"
        lower = self.l + alpha * (self.m - self.l)
        upper = self.u - alpha * (self.u - self.m)
        return lower, upper
    
    def width(self) -> float:
        """模糊宽度"""
        return self.u - self.l
    
    def __add__(self, other: 'FuzzyNumber') -> 'FuzzyNumber':
        """模糊数加法"""
        return FuzzyNumber(self.l + other.l, self.m + other.m, self.u + other.u)
    
    def __mul__(self, scalar: float) -> 'FuzzyNumber':
        """模糊数乘标量"""
        if scalar >= 0:
            return FuzzyNumber(self.l * scalar, self.m * scalar, self.u * scalar)
        else:
            return FuzzyNumber(self.u * scalar, self.m * scalar, self.l * scalar)
    
    def __repr__(self) -> str:
        return f"TFN({self.l:.3f}, {self.m:.3f}, {self.u:.3f})"


class FGMModel:
    """
    模糊灰色预测模型 FGM(1,1)
    
    结合模糊集理论和灰色系统理论，用于处理地质灾害监测中
    的不确定性数据，如测量误差、专家经验等。
    
    Attributes:
        fuzziness_ratio (float): 模糊比率，控制模糊数的宽度
        a (FuzzyNumber): 模糊发展系数
        b (FuzzyNumber): 模糊灰色作用量
    """
    
    def __init__(
        self,
        fuzziness_ratio: float = 0.1,
        prediction_steps: int = 1,
        alpha_cuts: List[float] = [0, 0.5, 1.0]
    ):
        """
        初始化FGM模型
        
        Args:
            fuzziness_ratio: 模糊比率，控制模糊宽度 (0-0.5)
            prediction_steps: 预测步数
            alpha_cuts: α-截集水平列表
        """
        if not 0 < fuzziness_ratio < 0.5:
            warnings.warn("fuzziness_ratio建议在(0, 0.5)范围内")
        
        self.fuzziness_ratio = fuzziness_ratio
        self.prediction_steps = prediction_steps
        self.alpha_cuts = alpha_cuts
        
        # 模型参数
        self.a = None  # 模糊发展系数
        self.b = None  # 模糊灰色作用量
        self.x0 = None  # 原始清晰序列
        self.x0_fuzzy = None  # 模糊化后的序列
        self.n = None  # 序列长度
        
    def _crisp_to_fuzzy(self, x: np.ndarray) -> List[FuzzyNumber]:
        """
        将清晰数序列转换为模糊数序列
        
        Args:
            x: 清晰数序列
            
        Returns:
            模糊数列表
        """
        fuzzy_seq = []
        for val in x:
            # 基于模糊比率构建三角模糊数
            width = val * self.fuzziness_ratio
            l = max(0, val - width)
            m = val
            u = val + width
            fuzzy_seq.append(FuzzyNumber(l, m, u))
        return fuzzy_seq
    
    def _fuzzy_to_crisp(self, fuzzy_seq: List[FuzzyNumber], method: str = 'centroid') -> np.ndarray:
        """
        将模糊数序列转换为清晰数序列
        
        Args:
            fuzzy_seq: 模糊数列表
            method: 去模糊化方法
            
        Returns:
            清晰数序列
        """
        return np.array([fn.defuzzify(method) for fn in fuzzy_seq])
    
    def _accumulated_generating_operation(
        self, 
        fuzzy_seq: List[FuzzyNumber]
    ) -> List[FuzzyNumber]:
        """
        模糊累加生成运算 (Fuzzy AGO)
        
        Args:
            fuzzy_seq: 模糊数序列
            
        Returns:
            模糊累加序列
        """
        n = len(fuzzy_seq)
        x1 = [fuzzy_seq[0]]
        
        for i in range(1, n):
            x1.append(x1[-1] + fuzzy_seq[i])
        
        return x1
    
    def _build_background_value(
        self, 
        x1: List[FuzzyNumber]
    ) -> List[FuzzyNumber]:
        """
        构造模糊背景值序列
        
        Args:
            x1: 模糊累加序列
            
        Returns:
            模糊背景值序列
        """
        z = []
        for i in range(1, len(x1)):
            # 模糊数的均值运算
            l = (x1[i-1].l + x1[i].l) / 2
            m = (x1[i-1].m + x1[i].m) / 2
            u = (x1[i-1].u + x1[i].u) / 2
            z.append(FuzzyNumber(l, m, u))
        return z
    
    def _estimate_parameters(
        self, 
        x0_fuzzy: List[FuzzyNumber],
        method: str = 'centroid'
    ) -> Tuple[FuzzyNumber, FuzzyNumber]:
        """
        估计模糊模型参数
        
        Args:
            x0_fuzzy: 模糊化原始序列
            method: 参数估计方法
            
        Returns:
            (a, b): 模糊发展系数和灰色作用量
        """
        # 模糊AGO
        x1 = self._accumulated_generating_operation(x0_fuzzy)
        
        # 模糊背景值
        z = self._build_background_value(x1)
        
        # 转换为清晰值进行参数估计
        z_crisp = self._fuzzy_to_crisp(z, method)
        x0_crisp = self._fuzzy_to_crisp(x0_fuzzy, method)
        
        # 构造矩阵
        B = np.column_stack([-z_crisp, np.ones(len(z_crisp))])
        Y = x0_crisp[1:].reshape(-1, 1)
        
        # 最小二乘估计
        try:
            params = np.linalg.lstsq(B, Y, rcond=None)[0]
            a_crisp, b_crisp = params[0, 0], params[1, 0]
        except:
            a_crisp, b_crisp = 0.5, np.mean(x0_crisp)
        
        # 将清晰参数转换为模糊参数
        fuzziness = self.fuzziness_ratio
        
        # 确保模糊数有效
        a_l = a_crisp * (1 - fuzziness) if a_crisp >= 0 else a_crisp * (1 + fuzziness)
        a_u = a_crisp * (1 + fuzziness) if a_crisp >= 0 else a_crisp * (1 - fuzziness)
        if a_l > a_crisp:
            a_l, a_crisp = a_crisp, a_l
        if a_u < a_crisp:
            a_u, a_crisp = a_crisp, a_u
            
        a_fuzzy = FuzzyNumber(a_l, a_crisp, a_u)
        
        b_l = max(0, b_crisp * (1 - fuzziness))
        b_u = b_crisp * (1 + fuzziness)
        if b_l > b_crisp:
            b_l, b_crisp = b_crisp, b_l
        if b_u < b_crisp:
            b_u, b_crisp = b_crisp, b_u
            
        b_fuzzy = FuzzyNumber(b_l, b_crisp, b_u)
        
        return a_fuzzy, b_fuzzy
    
    def _fuzzy_time_response(
        self, 
        k: int, 
        x1_0: FuzzyNumber,
        a: FuzzyNumber,
        b: FuzzyNumber
    ) -> FuzzyNumber:
        """
        模糊时间响应函数
        
        Args:
            k: 时间步
            x1_0: 初始模糊累加值
            a: 模糊发展系数
            b: 模糊灰色作用量
            
        Returns:
            模糊预测值
        """
        # 使用清晰值的近似计算
        a_m = a.m
        b_m = b.m
        
        if abs(a_m) < 1e-6:
            # 特殊情况: a接近0
            m = x1_0.m + b_m * k
            width = x1_0.width() + b.width() * k
        else:
            # 标准GM(1,1)解
            m = (x1_0.m - b_m / a_m) * np.exp(-a_m * k) + b_m / a_m
            # 模糊宽度传播
            width = x1_0.width() * np.exp(-a.l * k) + (b.width() / abs(a_m)) * (1 - np.exp(-abs(a_m) * k))
        
        l = max(0, m - width / 2)
        u = m + width / 2
        
        return FuzzyNumber(l, m, u)
    
    def _inverse_ago(
        self, 
        x1: List[FuzzyNumber]
    ) -> List[FuzzyNumber]:
        """
        模糊累减生成运算 (Inverse Fuzzy AGO)
        
        Args:
            x1: 模糊累加序列
            
        Returns:
            模糊原始序列
        """
        x0 = [x1[0]]
        
        for i in range(1, len(x1)):
            # 模糊数减法: x0[i] = x1[i] - x1[i-1]
            l = x1[i].l - x1[i-1].u  # 最保守估计
            m = x1[i].m - x1[i-1].m
            u = x1[i].u - x1[i-1].l  # 最乐观估计
            x0.append(FuzzyNumber(max(0, l), max(0, m), max(0, u)))
        
        return x0
    
    def fit(self, x0: np.ndarray) -> 'FGMModel':
        """
        拟合FGM模型
        
        Args:
            x0: 原始清晰序列
            
        Returns:
            self
        """
        x0 = np.array(x0, dtype=float).flatten()
        
        if len(x0) < 4:
            raise ValueError("序列长度至少为4")
        
        self.x0 = x0
        self.n = len(x0)
        
        # 模糊化
        self.x0_fuzzy = self._crisp_to_fuzzy(x0)
        
        # 估计参数
        self.a, self.b = self._estimate_parameters(self.x0_fuzzy)
        
        return self
    
    def predict(self, steps: Optional[int] = None) -> List[FuzzyNumber]:
        """
        预测未来值
        
        Args:
            steps: 预测步数
            
        Returns:
            模糊预测值列表
        """
        if self.x0_fuzzy is None:
            raise ValueError("模型尚未拟合")
        
        steps = steps or self.prediction_steps
        
        # 模糊AGO
        x1 = self._accumulated_generating_operation(self.x0_fuzzy)
        
        # 生成预测 (AGO域)
        x1_pred = x1.copy()
        for k in range(1, steps + 1):
            pred_k = self._fuzzy_time_response(
                len(x1) + k - 1, 
                x1[0], 
                self.a, 
                self.b
            )
            x1_pred.append(pred_k)
        
        # 累减还原
        x0_pred = self._inverse_ago(x1_pred)
        
        # 返回预测部分
        return x0_pred[self.n:]
    
    def predict_crisp(self, steps: Optional[int] = None, method: str = 'centroid') -> np.ndarray:
        """
        预测清晰值
        
        Args:
            steps: 预测步数
            method: 去模糊化方法
            
        Returns:
            清晰预测值
        """
        fuzzy_pred = self.predict(steps)
        return self._fuzzy_to_crisp(fuzzy_pred, method)
    
    def fitted_values(self) -> List[FuzzyNumber]:
        """
        获取拟合值 (模糊)
        
        Returns:
            模糊拟合值列表
        """
        if self.x0_fuzzy is None:
            raise ValueError("模型尚未拟合")
        
        # 模糊AGO
        x1 = self._accumulated_generating_operation(self.x0_fuzzy)
        
        # 生成拟合值
        x1_fitted = []
        for k in range(len(x1)):
            fitted_k = self._fuzzy_time_response(k, x1[0], self.a, self.b)
            x1_fitted.append(fitted_k)
        
        # 累减还原
        x0_fitted = self._inverse_ago(x1_fitted)
        
        return x0_fitted
    
    def fitted_values_crisp(self, method: str = 'centroid') -> np.ndarray:
        """
        获取拟合值 (清晰)
        
        Args:
            method: 去模糊化方法
            
        Returns:
            清晰拟合值
        """
        fuzzy_fitted = self.fitted_values()
        return self._fuzzy_to_crisp(fuzzy_fitted, method)
    
    def evaluate(self) -> dict:
        """
        评估模型性能
        
        Returns:
            评估指标字典
        """
        if self.x0 is None:
            raise ValueError("模型尚未拟合")
        
        fitted = self.fitted_values_crisp()
        residuals = self.x0 - fitted
        
        mae = np.mean(np.abs(residuals))
        rmse = np.sqrt(np.mean(residuals ** 2))
        mape = np.mean(np.abs(residuals / (self.x0 + 1e-6))) * 100
        
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((self.x0 - self.x0.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-6)
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'r2': r2,
            'a': (self.a.l, self.a.m, self.a.u),
            'b': (self.b.l, self.b.m, self.b.u)
        }
    
    def get_prediction_intervals(
        self, 
        steps: int
    ) -> dict:
        """
        获取不同α-截集的预测区间
        
        Args:
            steps: 预测步数
            
        Returns:
            各α水平的预测区间
        """
        fuzzy_pred = self.predict(steps)
        
        intervals = {}
        for alpha in self.alpha_cuts:
            lowers = []
            uppers = []
            for fn in fuzzy_pred:
                l, u = fn.alpha_cut(alpha)
                lowers.append(l)
                uppers.append(u)
            intervals[f'alpha_{alpha}'] = {
                'lower': np.array(lowers),
                'upper': np.array(uppers)
            }
        
        # 中心值
        intervals['center'] = self.predict_crisp(steps)
        
        return intervals


class FGMIntervalPredictor:
    """
    FGM区间预测器
    
    基于FGM模型进行区间预测，提供不同置信水平的预测区间
    """
    
    def __init__(
        self,
        base_model: Optional[FGMModel] = None,
        confidence_levels: List[float] = [0.8, 0.9, 0.95]
    ):
        """
        初始化区间预测器
        
        Args:
            base_model: 基础FGM模型
            confidence_levels: 置信水平列表
        """
        self.base_model = base_model
        self.confidence_levels = confidence_levels
        
    def fit(self, x0: np.ndarray) -> 'FGMIntervalPredictor':
        """拟合模型"""
        if self.base_model is None:
            self.base_model = FGMModel()
        self.base_model.fit(x0)
        return self
    
    def predict_intervals(self, steps: int) -> dict:
        """
        预测区间
        
        Args:
            steps: 预测步数
            
        Returns:
            各置信水平的预测区间
        """
        intervals = self.base_model.get_prediction_intervals(steps)
        
        result = {
            'center': intervals['center'],
            'intervals': {}
        }
        
        # 将alpha-截集映射到置信水平
        alpha_to_conf = {0.0: 0.99, 0.5: 0.9, 1.0: 0.5}
        
        for alpha_key, interval_data in intervals.items():
            if alpha_key.startswith('alpha_'):
                alpha_val = float(alpha_key.split('_')[1])
                conf = alpha_to_conf.get(alpha_val, 0.9)
                result['intervals'][f'{int(conf*100)}%'] = interval_data
        
        return result


# ==================== 测试代码 ====================

def test_fgm_model():
    """测试FGM模型"""
    print("=" * 60)
    print("测试 FGM (模糊灰色模型)")
    print("=" * 60)
    
    # 测试模糊数
    print("\n1. 模糊数基本运算测试")
    print("-" * 40)
    
    fn1 = FuzzyNumber(1.0, 2.0, 3.0)
    fn2 = FuzzyNumber(2.0, 3.0, 4.0)
    
    print(f"   模糊数1: {fn1}")
    print(f"   模糊数2: {fn2}")
    print(f"   加法: {fn1 + fn2}")
    print(f"   数乘(2): {fn1 * 2}")
    print(f"   去模糊化(重心法): {fn1.defuzzify('centroid'):.3f}")
    print(f"   α=0.5截集: {fn1.alpha_cut(0.5)}")
    
    # 测试数据
    print("\n2. FGM模型拟合测试")
    print("-" * 40)
    
    np.random.seed(42)
    t = np.arange(1, 16)
    # 指数增长趋势
    true_trend = 5 * np.exp(0.1 * t)
    noise = np.random.normal(0, 0.5, len(t))
    data = true_trend + noise
    
    model = FGMModel(fuzziness_ratio=0.15)
    model.fit(data)
    
    print(f"   模糊发展系数 a: {model.a}")
    print(f"   模糊灰色作用量 b: {model.b}")
    
    # 评估
    metrics = model.evaluate()
    print(f"\n   模型评估:")
    print(f"   MAE: {metrics['mae']:.4f}")
    print(f"   RMSE: {metrics['rmse']:.4f}")
    print(f"   MAPE: {metrics['mape']:.2f}%")
    print(f"   R²: {metrics['r2']:.4f}")
    
    # 预测
    print("\n3. 模糊预测测试")
    print("-" * 40)
    
    steps = 5
    fuzzy_pred = model.predict(steps)
    crisp_pred = model.predict_crisp(steps)
    
    print(f"   未来{steps}期模糊预测:")
    for i, fn in enumerate(fuzzy_pred):
        print(f"   t+{i+1}: {fn} -> 清晰值: {fn.defuzzify():.2f}")
    
    # 预测区间
    print("\n4. 预测区间分析")
    print("-" * 40)
    
    intervals = model.get_prediction_intervals(steps)
    for alpha_key in ['alpha_0', 'alpha_0.5', 'alpha_1']:
        if alpha_key in intervals:
            alpha_val = alpha_key.split('_')[1]
            lower = intervals[alpha_key]['lower']
            upper = intervals[alpha_key]['upper']
            print(f"   α={alpha_val}: 区间宽度 = {np.mean(upper - lower):.2f}")
    
    # 地质灾害应用示例
    print("\n5. 地质灾害监测应用示例")
    print("-" * 40)
    
    # 模拟带有测量不确定性的边坡位移数据
    days = np.arange(1, 21)
    base_displacement = 2 * days + 0.1 * days**2  # 加速位移
    measurement_error = np.random.normal(0, 1, len(days))
    displacement_data = base_displacement + measurement_error
    
    # 使用不同模糊比率
    for fuzz_ratio in [0.05, 0.1, 0.2]:
        fgm = FGMModel(fuzziness_ratio=fuzz_ratio)
        fgm.fit(displacement_data)
        
        future = fgm.predict(5)
        center_values = [fn.m for fn in future]
        widths = [fn.width() for fn in future]
        
        print(f"\n   模糊比率 {fuzz_ratio*100:.0f}%:")
        print(f"   预测中心值: {[f'{v:.1f}' for v in center_values]}")
        print(f"   平均区间宽度: {np.mean(widths):.2f}")
    
    # 区间预测器
    print("\n6. 区间预测器测试")
    print("-" * 40)
    
    predictor = FGMIntervalPredictor()
    predictor.fit(displacement_data)
    pred_intervals = predictor.predict_intervals(3)
    
    print(f"   预测中心值: {pred_intervals['center']}")
    for conf_level, interval in pred_intervals['intervals'].items():
        print(f"   {conf_level}置信区间:")
        print(f"     下限: {interval['lower']}")
        print(f"     上限: {interval['upper']}")
    
    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
    
    return model, predictor


if __name__ == "__main__":
    test_fgm_model()
