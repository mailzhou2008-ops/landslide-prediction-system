"""
精度验证器 (Accuracy Validator)
地质灾害监测预警系统的精度验证模块

核心功能:
- 时间序列预测精度验证 (MAPE < 10%)
- 空间预测精度验证 (空间误差 < 15%)
- 多模型性能对比
- 交叉验证
- 置信区间验证

验证指标:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Square Error)
- MAPE (Mean Absolute Percentage Error) < 10%
- R² (Coefficient of Determination)
- 空间误差百分比 < 15%

作者: Phase 2 集成预测系统
日期: 2026-03-28
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Union, Callable
from dataclasses import dataclass
from scipy import stats
import warnings
from datetime import datetime


@dataclass
class ValidationResult:
    """验证结果数据类"""
    metric_name: str
    value: float
    threshold: Optional[float]
    passed: bool
    details: Dict


@dataclass
class ModelComparison:
    """模型比较结果"""
    model_name: str
    mae: float
    rmse: float
    mape: float
    r2: float
    rank: int


class TemporalValidator:
    """
    时序预测精度验证器
    
    验证时间序列预测的精度指标
    """
    
    def __init__(
        self,
        mape_threshold: float = 10.0,  # MAPE < 10%
        r2_threshold: float = 0.8,
        confidence_level: float = 0.95
    ):
        """
        初始化时序验证器
        
        Args:
            mape_threshold: MAPE阈值 (%)
            r2_threshold: R²阈值
            confidence_level: 置信水平
        """
        self.mape_threshold = mape_threshold
        self.r2_threshold = r2_threshold
        self.confidence_level = confidence_level
        
        self.validation_history = []
    
    def calculate_metrics(
        self,
        predictions: np.ndarray,
        actual_values: np.ndarray
    ) -> Dict[str, float]:
        """
        计算精度指标
        
        Args:
            predictions: 预测值
            actual_values: 实际值
            
        Returns:
            指标字典
        """
        # 确保数组形状一致
        predictions = np.array(predictions).flatten()
        actual_values = np.array(actual_values).flatten()
        
        if len(predictions) != len(actual_values):
            raise ValueError("预测值和实际值长度不一致")
        
        # 过滤无效值
        mask = (actual_values != 0) & (~np.isnan(actual_values)) & (~np.isnan(predictions))
        predictions = predictions[mask]
        actual_values = actual_values[mask]
        
        if len(predictions) == 0:
            return {
                'mae': float('inf'),
                'rmse': float('inf'),
                'mape': float('inf'),
                'r2': -float('inf'),
                'max_error': float('inf'),
                'bias': float('inf')
            }
        
        residuals = actual_values - predictions
        
        # MAE
        mae = np.mean(np.abs(residuals))
        
        # RMSE
        rmse = np.sqrt(np.mean(residuals ** 2))
        
        # MAPE
        mape = np.mean(np.abs(residuals / actual_values)) * 100
        
        # R²
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((actual_values - np.mean(actual_values)) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-10)
        
        # 最大误差
        max_error = np.max(np.abs(residuals))
        
        # 偏差 (系统误差)
        bias = np.mean(residuals)
        
        # 标准差
        std = np.std(residuals)
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'r2': r2,
            'max_error': max_error,
            'bias': bias,
            'std': std,
            'n_samples': len(predictions)
        }
    
    def validate(
        self,
        predictions: np.ndarray,
        actual_values: np.ndarray,
        model_name: str = "unknown"
    ) -> List[ValidationResult]:
        """
        验证预测精度
        
        Args:
            predictions: 预测值
            actual_values: 实际值
            model_name: 模型名称
            
        Returns:
            验证结果列表
        """
        metrics = self.calculate_metrics(predictions, actual_values)
        
        results = []
        
        # MAPE验证
        mape_passed = metrics['mape'] < self.mape_threshold
        results.append(ValidationResult(
            metric_name='MAPE',
            value=metrics['mape'],
            threshold=self.mape_threshold,
            passed=mape_passed,
            details={'unit': '%', 'interpretation': 'Mean Absolute Percentage Error'}
        ))
        
        # R²验证
        r2_passed = metrics['r2'] > self.r2_threshold
        results.append(ValidationResult(
            metric_name='R²',
            value=metrics['r2'],
            threshold=self.r2_threshold,
            passed=r2_passed,
            details={'unit': '', 'interpretation': 'Coefficient of Determination'}
        ))
        
        # MAE (信息性指标，无阈值)
        results.append(ValidationResult(
            metric_name='MAE',
            value=metrics['mae'],
            threshold=None,
            passed=True,
            details={'unit': '', 'interpretation': 'Mean Absolute Error'}
        ))
        
        # RMSE (信息性指标，无阈值)
        results.append(ValidationResult(
            metric_name='RMSE',
            value=metrics['rmse'],
            threshold=None,
            passed=True,
            details={'unit': '', 'interpretation': 'Root Mean Square Error'}
        ))
        
        # 记录验证历史
        self.validation_history.append({
            'timestamp': datetime.now(),
            'model_name': model_name,
            'metrics': metrics,
            'passed': mape_passed and r2_passed
        })
        
        return results
    
    def cross_validate(
        self,
        model: Callable,
        data: np.ndarray,
        n_folds: int = 5,
        forecast_horizon: int = 12
    ) -> Dict:
        """
        交叉验证
        
        Args:
            model: 预测模型 (需要实现fit和predict方法)
            data: 时间序列数据
            n_folds: 折数
            forecast_horizon: 预测步数
            
        Returns:
            交叉验证结果
        """
        n = len(data)
        fold_size = n // n_folds
        
        fold_metrics = []
        
        for fold in range(n_folds):
            # 划分训练集和验证集
            start_idx = fold * fold_size
            end_idx = start_idx + fold_size if fold < n_folds - 1 else n
            
            # 训练集
            train_data = np.concatenate([data[:start_idx], data[end_idx:]])
            
            # 验证集
            val_data = data[start_idx:end_idx]
            
            if len(val_data) < forecast_horizon:
                continue
            
            # 训练模型
            try:
                model.fit(train_data)
                predictions = model.predict(forecast_horizon)
                
                # 计算指标
                actual = val_data[:forecast_horizon]
                metrics = self.calculate_metrics(predictions, actual)
                fold_metrics.append(metrics)
            except Exception as e:
                warnings.warn(f"Fold {fold} failed: {e}")
                continue
        
        if not fold_metrics:
            return {'error': 'All folds failed'}
        
        # 汇总结果
        summary = {}
        for key in fold_metrics[0].keys():
            if key != 'n_samples':
                values = [m[key] for m in fold_metrics]
                summary[f'{key}_mean'] = np.mean(values)
                summary[f'{key}_std'] = np.std(values)
                summary[f'{key}_min'] = np.min(values)
                summary[f'{key}_max'] = np.max(values)
        
        summary['n_folds'] = len(fold_metrics)
        summary['mape_mean'] = summary.get('mape_mean', float('inf'))
        summary['meets_target'] = summary['mape_mean'] < self.mape_threshold
        
        return summary
    
    def validate_confidence_intervals(
        self,
        predictions: np.ndarray,
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray,
        actual_values: np.ndarray
    ) -> Dict:
        """
        验证置信区间覆盖率
        
        Args:
            predictions: 预测值
            lower_bounds: 置信区间下限
            upper_bounds: 置信区间上限
            actual_values: 实际值
            
        Returns:
            覆盖率统计
        """
        # 计算覆盖率
        within_interval = (actual_values >= lower_bounds) & (actual_values <= upper_bounds)
        coverage = np.mean(within_interval) * 100
        
        # 区间宽度
        interval_width = np.mean(upper_bounds - lower_bounds)
        relative_width = interval_width / (np.mean(np.abs(predictions)) + 1e-10) * 100
        
        return {
            'coverage_pct': coverage,
            'target_coverage_pct': self.confidence_level * 100,
            'interval_width': interval_width,
            'relative_width_pct': relative_width,
            'within_interval': within_interval,
            'meets_target': coverage >= self.confidence_level * 100 - 5  # 允许5%误差
        }


class SpatialValidator:
    """
    空间预测精度验证器
    
    验证空间预测的精度指标
    """
    
    def __init__(
        self,
        spatial_error_threshold: float = 15.0,  # 空间误差 < 15%
        confidence_level: float = 0.95
    ):
        """
        初始化空间验证器
        
        Args:
            spatial_error_threshold: 空间误差阈值 (%)
            confidence_level: 置信水平
        """
        self.spatial_error_threshold = spatial_error_threshold
        self.confidence_level = confidence_level
        
        self.validation_history = []
    
    def calculate_spatial_metrics(
        self,
        predicted_values: np.ndarray,
        actual_values: np.ndarray,
        coords: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        计算空间精度指标
        
        Args:
            predicted_values: 预测值
            actual_values: 实际值
            coords: 空间坐标 [N, ndim]
            
        Returns:
            指标字典
        """
        predicted_values = np.array(predicted_values).flatten()
        actual_values = np.array(actual_values).flatten()
        
        residuals = actual_values - predicted_values
        
        # MAE
        mae = np.mean(np.abs(residuals))
        
        # RMSE
        rmse = np.sqrt(np.mean(residuals ** 2))
        
        # 平均相对误差 (空间误差)
        relative_errors = np.abs(residuals) / (np.abs(actual_values) + 1e-10)
        spatial_error_pct = np.mean(relative_errors) * 100
        
        # 最大相对误差
        max_relative_error = np.max(relative_errors) * 100
        
        # R²
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((actual_values - np.mean(actual_values)) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-10)
        
        # 空间相关性 (如果提供坐标)
        spatial_correlation = None
        if coords is not None and len(coords) == len(predicted_values):
            # 计算预测误差的空间相关性
            from scipy.spatial.distance import pdist, squareform
            
            # 距离矩阵
            dist_matrix = squareform(pdist(coords))
            
            # 误差
            error_matrix = np.subtract.outer(residuals, residuals)
            
            # 半方差
            semivariance = error_matrix ** 2 / 2
            
            # 简化：计算误差与距离的相关系数
            mask = dist_matrix > 0
            if np.sum(mask) > 0:
                spatial_correlation = np.corrcoef(
                    dist_matrix[mask].flatten(),
                    semivariance[mask].flatten()
                )[0, 1]
        
        return {
            'mae': mae,
            'rmse': rmse,
            'spatial_error_pct': spatial_error_pct,
            'max_relative_error_pct': max_relative_error,
            'r2': r2,
            'spatial_correlation': spatial_correlation,
            'n_samples': len(predicted_values)
        }
    
    def validate(
        self,
        predicted_values: np.ndarray,
        actual_values: np.ndarray,
        coords: Optional[np.ndarray] = None,
        model_name: str = "unknown"
    ) -> List[ValidationResult]:
        """
        验证空间预测精度
        
        Args:
            predicted_values: 预测值
            actual_values: 实际值
            coords: 空间坐标
            model_name: 模型名称
            
        Returns:
            验证结果列表
        """
        metrics = self.calculate_spatial_metrics(predicted_values, actual_values, coords)
        
        results = []
        
        # 空间误差验证
        spatial_error_passed = metrics['spatial_error_pct'] < self.spatial_error_threshold
        results.append(ValidationResult(
            metric_name='Spatial Error',
            value=metrics['spatial_error_pct'],
            threshold=self.spatial_error_threshold,
            passed=spatial_error_passed,
            details={'unit': '%', 'interpretation': 'Mean relative spatial error'}
        ))
        
        # R²验证
        r2_passed = metrics['r2'] > 0.5  # 空间预测R²要求较低
        results.append(ValidationResult(
            metric_name='R² (Spatial)',
            value=metrics['r2'],
            threshold=0.5,
            passed=r2_passed,
            details={'unit': '', 'interpretation': 'Spatial coefficient of determination'}
        ))
        
        # MAE (信息性指标)
        results.append(ValidationResult(
            metric_name='MAE (Spatial)',
            value=metrics['mae'],
            threshold=None,
            passed=True,
            details={'unit': '', 'interpretation': 'Spatial Mean Absolute Error'}
        ))
        
        # 记录验证历史
        self.validation_history.append({
            'timestamp': datetime.now(),
            'model_name': model_name,
            'metrics': metrics,
            'passed': spatial_error_passed
        })
        
        return results
    
    def leave_one_out_validation(
        self,
        interpolator: Callable,
        coords: np.ndarray,
        values: np.ndarray
    ) -> Dict:
        """
        留一法交叉验证
        
        Args:
            interpolator: 插值器 (需要fit和predict方法)
            coords: 坐标 [N, ndim]
            values: 值 [N]
            
        Returns:
            验证结果
        """
        n = len(values)
        predictions = []
        actuals = []
        
        for i in range(n):
            # 留出一个点
            train_coords = np.delete(coords, i, axis=0)
            train_values = np.delete(values, i)
            
            val_coord = coords[i:i+1]
            val_value = values[i]
            
            # 训练并预测
            try:
                interpolator.fit(train_coords, train_values)
                pred = interpolator.predict(val_coord)
                predictions.append(pred[0] if hasattr(pred, '__len__') else pred)
                actuals.append(val_value)
            except Exception as e:
                warnings.warn(f"LOOCV iteration {i} failed: {e}")
                continue
        
        if not predictions:
            return {'error': 'All LOOCV iterations failed'}
        
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        # 计算指标
        metrics = self.calculate_spatial_metrics(predictions, actuals, coords)
        
        return {
            'n_validations': len(predictions),
            'spatial_error_pct': metrics['spatial_error_pct'],
            'mae': metrics['mae'],
            'rmse': metrics['rmse'],
            'r2': metrics['r2'],
            'meets_target': metrics['spatial_error_pct'] < self.spatial_error_threshold
        }


class AccuracyValidator:
    """
    精度验证器主类
    
    整合时序和空间精度验证
    """
    
    def __init__(
        self,
        mape_threshold: float = 10.0,
        spatial_error_threshold: float = 15.0,
        r2_threshold: float = 0.8
    ):
        """
        初始化精度验证器
        
        Args:
            mape_threshold: MAPE阈值 (%)
            spatial_error_threshold: 空间误差阈值 (%)
            r2_threshold: R²阈值
        """
        self.temporal_validator = TemporalValidator(
            mape_threshold=mape_threshold,
            r2_threshold=r2_threshold
        )
        self.spatial_validator = SpatialValidator(
            spatial_error_threshold=spatial_error_threshold
        )
        
        self.mape_threshold = mape_threshold
        self.spatial_error_threshold = spatial_error_threshold
        
        # 验证报告
        self.validation_reports = []
    
    def validate_temporal_prediction(
        self,
        predictions: np.ndarray,
        actual_values: np.ndarray,
        model_name: str = "unknown"
    ) -> Dict:
        """
        验证时序预测
        
        Args:
            predictions: 预测值
            actual_values: 实际值
            model_name: 模型名称
            
        Returns:
            验证报告
        """
        results = self.temporal_validator.validate(predictions, actual_values, model_name)
        
        # 生成报告
        report = {
            'model_name': model_name,
            'validation_type': 'temporal',
            'timestamp': datetime.now(),
            'results': {
                r.metric_name: {
                    'value': r.value,
                    'threshold': r.threshold,
                    'passed': r.passed
                } for r in results
            },
            'overall_passed': all(r.passed for r in results if r.threshold is not None),
            'metrics': self.temporal_validator.calculate_metrics(predictions, actual_values)
        }
        
        self.validation_reports.append(report)
        return report
    
    def validate_spatial_prediction(
        self,
        predicted_values: np.ndarray,
        actual_values: np.ndarray,
        coords: Optional[np.ndarray] = None,
        model_name: str = "unknown"
    ) -> Dict:
        """
        验证空间预测
        
        Args:
            predicted_values: 预测值
            actual_values: 实际值
            coords: 空间坐标
            model_name: 模型名称
            
        Returns:
            验证报告
        """
        results = self.spatial_validator.validate(
            predicted_values, actual_values, coords, model_name
        )
        
        # 生成报告
        report = {
            'model_name': model_name,
            'validation_type': 'spatial',
            'timestamp': datetime.now(),
            'results': {
                r.metric_name: {
                    'value': r.value,
                    'threshold': r.threshold,
                    'passed': r.passed
                } for r in results
            },
            'overall_passed': all(r.passed for r in results if r.threshold is not None),
            'metrics': self.spatial_validator.calculate_spatial_metrics(
                predicted_values, actual_values, coords
            )
        }
        
        self.validation_reports.append(report)
        return report
    
    def compare_models(
        self,
        models_predictions: Dict[str, np.ndarray],
        actual_values: np.ndarray,
        validation_type: str = 'temporal'
    ) -> List[ModelComparison]:
        """
        比较多个模型的性能
        
        Args:
            models_predictions: {模型名: 预测值}
            actual_values: 实际值
            validation_type: 验证类型 ('temporal' 或 'spatial')
            
        Returns:
            模型比较结果列表
        """
        comparisons = []
        
        for model_name, predictions in models_predictions.items():
            if validation_type == 'temporal':
                metrics = self.temporal_validator.calculate_metrics(predictions, actual_values)
            else:
                metrics = self.spatial_validator.calculate_spatial_metrics(predictions, actual_values)
            
            comparison = ModelComparison(
                model_name=model_name,
                mae=metrics['mae'],
                rmse=metrics['rmse'],
                mape=metrics.get('mape', metrics.get('spatial_error_pct', 0)),
                r2=metrics['r2'],
                rank=0  # 稍后计算
            )
            comparisons.append(comparison)
        
        # 按MAPE排序计算排名
        comparisons.sort(key=lambda x: x.mape)
        for i, comp in enumerate(comparisons):
            comp.rank = i + 1
        
        return comparisons
    
    def generate_summary_report(self) -> Dict:
        """
        生成验证摘要报告
        
        Returns:
            摘要报告
        """
        if not self.validation_reports:
            return {'message': 'No validation reports available'}
        
        temporal_reports = [r for r in self.validation_reports if r['validation_type'] == 'temporal']
        spatial_reports = [r for r in self.validation_reports if r['validation_type'] == 'spatial']
        
        summary = {
            'total_validations': len(self.validation_reports),
            'temporal_validations': len(temporal_reports),
            'spatial_validations': len(spatial_reports),
            'temporal_pass_rate': np.mean([r['overall_passed'] for r in temporal_reports]) if temporal_reports else 0,
            'spatial_pass_rate': np.mean([r['overall_passed'] for r in spatial_reports]) if spatial_reports else 0,
            'mape_threshold': self.mape_threshold,
            'spatial_error_threshold': self.spatial_error_threshold,
            'meets_all_targets': (
                (np.mean([r['overall_passed'] for r in temporal_reports]) if temporal_reports else 1) >= 0.9 and
                (np.mean([r['overall_passed'] for r in spatial_reports]) if spatial_reports else 1) >= 0.9
            )
        }
        
        return summary
    
    def print_validation_report(self, report: Dict):
        """打印验证报告"""
        print("\n" + "=" * 60)
        print(f"验证报告 - {report['model_name']} ({report['validation_type']})")
        print("=" * 60)
        
        for metric_name, result in report['results'].items():
            status = "✓" if result['passed'] else "✗"
            threshold_str = f" (阈值: {result['threshold']:.2f})" if result['threshold'] else ""
            print(f"  {status} {metric_name}: {result['value']:.4f}{threshold_str}")
        
        print("-" * 60)
        overall = "通过" if report['overall_passed'] else "未通过"
        print(f"  总体结果: {overall}")
        print("=" * 60)


# ==================== 测试代码 ====================

def test_accuracy_validator():
    """测试精度验证器"""
    print("=" * 70)
    print("测试 精度验证器")
    print("=" * 70)
    
    # 创建验证器
    validator = AccuracyValidator(
        mape_threshold=10.0,
        spatial_error_threshold=15.0
    )
    
    print("\n1. 时序预测精度验证")
    print("-" * 50)
    
    np.random.seed(42)
    
    # 生成测试数据
    n_samples = 100
    actual_temporal = np.cumsum(np.random.normal(0, 1, n_samples)) + 50
    
    # 模型1: 高精度预测 (MAPE < 10%)
    predictions_good = actual_temporal + np.random.normal(0, 2, n_samples)
    
    # 模型2: 低精度预测 (MAPE > 10%)
    predictions_poor = actual_temporal + np.random.normal(0, 10, n_samples)
    
    # 验证高精度模型
    report_good = validator.validate_temporal_prediction(
        predictions_good, actual_temporal, "高精度模型"
    )
    validator.print_validation_report(report_good)
    
    # 验证低精度模型
    report_poor = validator.validate_temporal_prediction(
        predictions_poor, actual_temporal, "低精度模型"
    )
    validator.print_validation_report(report_poor)
    
    print("\n2. 空间预测精度验证")
    print("-" * 50)
    
    # 生成空间测试数据
    n_points = 50
    coords = np.random.rand(n_points, 2) * 100
    actual_spatial = 10 + 0.5 * coords[:, 0] + 0.3 * coords[:, 1] + np.random.normal(0, 2, n_points)
    
    # 高精度空间预测
    spatial_pred_good = actual_spatial + np.random.normal(0, 1, n_points)
    
    # 低精度空间预测
    spatial_pred_poor = actual_spatial + np.random.normal(0, 15, n_points)
    
    # 验证
    report_spatial_good = validator.validate_spatial_prediction(
        spatial_pred_good, actual_spatial, coords, "高精度空间模型"
    )
    validator.print_validation_report(report_spatial_good)
    
    report_spatial_poor = validator.validate_spatial_prediction(
        spatial_pred_poor, actual_spatial, coords, "低精度空间模型"
    )
    validator.print_validation_report(report_spatial_poor)
    
    print("\n3. 模型对比")
    print("-" * 50)
    
    models_preds = {
        'TCN': predictions_good + np.random.normal(0, 1, n_samples),
        'CFGM': predictions_good + np.random.normal(0, 2, n_samples),
        'FGM': predictions_good + np.random.normal(0, 1.5, n_samples),
        'VBMC': predictions_poor  # 故意较差的模型
    }
    
    comparisons = validator.compare_models(models_preds, actual_temporal, 'temporal')
    
    print("  模型性能排名:")
    for comp in comparisons:
        print(f"    排名 {comp.rank}: {comp.model_name}")
        print(f"      MAPE: {comp.mape:.2f}%, MAE: {comp.mae:.4f}, R²: {comp.r2:.4f}")
    
    print("\n4. 置信区间验证")
    print("-" * 50)
    
    # 生成带置信区间的预测
    predictions = predictions_good[:50]
    actual = actual_temporal[:50]
    uncertainty = np.abs(np.random.normal(2, 0.5, 50))
    
    lower = predictions - 1.96 * uncertainty
    upper = predictions + 1.96 * uncertainty
    
    ci_validation = validator.temporal_validator.validate_confidence_intervals(
        predictions, lower, upper, actual
    )
    
    print(f"  置信区间覆盖率: {ci_validation['coverage_pct']:.1f}%")
    print(f"  目标覆盖率: {ci_validation['target_coverage_pct']:.1f}%")
    print(f"  平均区间宽度: {ci_validation['interval_width']:.4f}")
    print(f"  相对宽度: {ci_validation['relative_width_pct']:.2f}%")
    print(f"  满足目标: {'✓' if ci_validation['meets_target'] else '✗'}")
    
    print("\n5. 摘要报告")
    print("-" * 50)
    
    summary = validator.generate_summary_report()
    
    print(f"  总验证次数: {summary['total_validations']}")
    print(f"  时序验证通过率: {summary['temporal_pass_rate']*100:.1f}%")
    print(f"  空间验证通过率: {summary['spatial_pass_rate']*100:.1f}%")
    print(f"  MAPE阈值: {summary['mape_threshold']}%")
    print(f"  空间误差阈值: {summary['spatial_error_threshold']}%")
    print(f"  满足所有目标: {'✓' if summary['meets_all_targets'] else '✗'}")
    
    print("\n" + "=" * 70)
    print("精度验证器测试完成!")
    print("=" * 70)
    
    return validator, comparisons, summary


if __name__ == "__main__":
    test_accuracy_validator()
