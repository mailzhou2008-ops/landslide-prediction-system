"""
系统配置 (System Configuration)
地质灾害监测预警系统配置模块

核心功能:
- 全局系统参数配置
- 模型参数配置
- 预警阈值配置
- 数据路径配置
- 日志和监控配置

作者: Phase 2 集成预测系统
日期: 2026-03-28
"""

import os
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    """模型配置"""
    
    # TCN配置
    tcn_input_size: int = 5
    tcn_output_size: int = 5
    tcn_num_channels: List[int] = field(default_factory=lambda: [32, 64, 128])
    tcn_kernel_size: int = 3
    tcn_dropout: float = 0.1
    tcn_horizon: int = 60
    tcn_model_path: Optional[str] = None
    
    # CFGM配置
    cfgm_alpha: float = 0.5
    cfgm_use_optimization: bool = True
    cfgm_prediction_steps: int = 12
    
    # FGM配置
    fgm_fuzziness_ratio: float = 0.1
    fgm_alpha_cuts: List[float] = field(default_factory=lambda: [0, 0.5, 1.0])
    
    # VBMC配置
    vbmc_n_init: int = 10
    vbmc_n_iter: int = 50
    vbmc_noise_std: float = 1e-3


@dataclass
class ValidationConfig:
    """验证配置"""
    
    # 精度阈值
    mape_threshold: float = 10.0  # MAPE < 10%
    spatial_error_threshold: float = 15.0  # 空间误差 < 15%
    r2_threshold: float = 0.8
    
    # 验证参数
    confidence_level: float = 0.95
    n_folds: int = 5
    min_samples: int = 10


@dataclass
class SpatialConfig:
    """空间配置"""
    
    # 插值配置
    interpolation_method: str = 'cokriging'  # 'cokriging', 'kriging', 'idw'
    variogram_model: str = 'spherical'  # 'spherical', 'exponential', 'gaussian'
    variogram_nugget: float = 0.0
    variogram_sill: float = 1.0
    variogram_range: float = 100.0
    
    # 网格配置
    grid_resolution: float = 10.0  # 米
    grid_bounds: Tuple[float, float, float, float] = (0, 200, 0, 100)  # (xmin, xmax, ymin, ymax)
    
    # 异常检测配置
    anomaly_threshold_factor: float = 2.0
    neighborhood_size: int = 5
    max_neighbor_distance: float = 100.0  # 米


@dataclass
class WarningConfig:
    """预警配置"""
    
    # 风险等级阈值
    risk_thresholds: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        'safe': (0, 10),
        'attention': (10, 30),
        'warning': (30, 50),
        'danger': (50, float('inf'))
    })
    
    # 预警触发条件
    warning_velocity_threshold: float = 10.0  # mm/day
    warning_acceleration_threshold: float = 1.0  # mm/day²
    warning_displacement_threshold: float = 50.0  # mm
    
    # 预警置信度
    min_warning_confidence: float = 0.6


@dataclass
class DataConfig:
    """数据配置"""
    
    # 数据路径
    base_path: str = '/root/.openclaw/workspace/landslide_prediction_system'
    data_dir: str = 'data'
    model_dir: str = 'models'
    output_dir: str = 'output'
    log_dir: str = 'logs'
    
    # 数据参数
    history_length: int = 120  # 历史数据长度
    forecast_horizon: int = 60  # 预测步数
    sampling_interval: int = 3600  # 采样间隔 (秒)
    
    # 特征配置
    feature_columns: List[str] = field(default_factory=lambda: [
        'displacement', 'velocity', 'rainfall', 'groundwater', 'inclinometer'
    ])
    
    # 数据质量
    max_missing_ratio: float = 0.2
    outlier_threshold: float = 3.0


@dataclass
class EnsembleConfig:
    """集成配置"""
    
    # 模型权重
    ensemble_weights: Dict[str, float] = field(default_factory=lambda: {
        'tcn': 0.35,
        'cfgm': 0.25,
        'fgm': 0.25,
        'vbmc': 0.15
    })
    
    # 自适应权重
    adaptive_weighting: bool = True
    weight_update_rate: float = 0.1
    min_weight: float = 0.05
    max_weight: float = 0.6
    
    # D-S证据融合配置
    ds_combination_method: str = 'murphy'  # 'dempster', 'yager', 'murphy'
    ds_conflict_threshold: float = 0.8


@dataclass
class LoggingConfig:
    """日志配置"""
    
    log_level: str = 'INFO'  # 'DEBUG', 'INFO', 'WARNING', 'ERROR'
    log_to_file: bool = True
    log_to_console: bool = True
    max_log_size: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5
    
    # 监控配置
    enable_monitoring: bool = True
    monitoring_interval: int = 300  # 秒
    alert_on_error: bool = True


class SystemConfig:
    """
    系统配置主类
    
    整合所有配置项，提供统一的配置管理接口
    """
    
    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        validation_config: Optional[ValidationConfig] = None,
        spatial_config: Optional[SpatialConfig] = None,
        warning_config: Optional[WarningConfig] = None,
        data_config: Optional[DataConfig] = None,
        ensemble_config: Optional[EnsembleConfig] = None,
        logging_config: Optional[LoggingConfig] = None
    ):
        """
        初始化系统配置
        
        Args:
            model_config: 模型配置
            validation_config: 验证配置
            spatial_config: 空间配置
            warning_config: 预警配置
            data_config: 数据配置
            ensemble_config: 集成配置
            logging_config: 日志配置
        """
        self.model = model_config or ModelConfig()
        self.validation = validation_config or ValidationConfig()
        self.spatial = spatial_config or SpatialConfig()
        self.warning = warning_config or WarningConfig()
        self.data = data_config or DataConfig()
        self.ensemble = ensemble_config or EnsembleConfig()
        self.logging = logging_config or LoggingConfig()
        
        # 创建必要的目录
        self._create_directories()
    
    def _create_directories(self):
        """创建必要的目录"""
        dirs_to_create = [
            self.data.base_path,
            os.path.join(self.data.base_path, self.data.data_dir),
            os.path.join(self.data.base_path, self.data.model_dir),
            os.path.join(self.data.base_path, self.data.output_dir),
            os.path.join(self.data.base_path, self.data.log_dir),
        ]
        
        for dir_path in dirs_to_create:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    def get_data_path(self, filename: str) -> str:
        """获取数据文件路径"""
        return os.path.join(self.data.base_path, self.data.data_dir, filename)
    
    def get_model_path(self, filename: str) -> str:
        """获取模型文件路径"""
        return os.path.join(self.data.base_path, self.data.model_dir, filename)
    
    def get_output_path(self, filename: str) -> str:
        """获取输出文件路径"""
        return os.path.join(self.data.base_path, self.data.output_dir, filename)
    
    def get_log_path(self, filename: str) -> str:
        """获取日志文件路径"""
        return os.path.join(self.data.base_path, self.data.log_dir, filename)
    
    def update_ensemble_weights(self, weights: Dict[str, float]):
        """更新集成权重"""
        # 验证权重
        total = sum(weights.values())
        if abs(total - 1.0) > 1e-6:
            # 归一化
            weights = {k: v / total for k, v in weights.items()}
        
        # 应用限制
        for key in weights:
            weights[key] = max(self.ensemble.min_weight, 
                             min(self.ensemble.max_weight, weights[key]))
        
        # 重新归一化
        total = sum(weights.values())
        self.ensemble.ensemble_weights = {k: v / total for k, v in weights.items()}
    
    def get_risk_level(self, value: float) -> str:
        """
        根据数值获取风险等级
        
        Args:
            value: 监测值
            
        Returns:
            风险等级 ('safe', 'attention', 'warning', 'danger')
        """
        for level, (low, high) in self.warning.risk_thresholds.items():
            if low <= value < high:
                return level
        return 'danger'
    
    def to_dict(self) -> Dict:
        """将配置转换为字典"""
        return {
            'model': self.model.__dict__,
            'validation': self.validation.__dict__,
            'spatial': self.spatial.__dict__,
            'warning': self.warning.__dict__,
            'data': self.data.__dict__,
            'ensemble': self.ensemble.__dict__,
            'logging': self.logging.__dict__
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'SystemConfig':
        """从字典创建配置"""
        return cls(
            model_config=ModelConfig(**config_dict.get('model', {})),
            validation_config=ValidationConfig(**config_dict.get('validation', {})),
            spatial_config=SpatialConfig(**config_dict.get('spatial', {})),
            warning_config=WarningConfig(**config_dict.get('warning', {})),
            data_config=DataConfig(**config_dict.get('data', {})),
            ensemble_config=EnsembleConfig(**config_dict.get('ensemble', {})),
            logging_config=LoggingConfig(**config_dict.get('logging', {}))
        )
    
    def print_config(self):
        """打印配置信息"""
        print("=" * 70)
        print("地质灾害监测预警系统配置")
        print("=" * 70)
        
        print("\n【模型配置】")
        print(f"  TCN输入维度: {self.model.tcn_input_size}")
        print(f"  TCN输出维度: {self.model.tcn_output_size}")
        print(f"  TCN预测步数: {self.model.tcn_horizon}")
        print(f"  CFGM分数阶: {self.model.cfgm_alpha}")
        print(f"  FGM模糊比率: {self.model.fgm_fuzziness_ratio}")
        
        print("\n【验证配置】")
        print(f"  MAPE阈值: {self.validation.mape_threshold}%")
        print(f"  空间误差阈值: {self.validation.spatial_error_threshold}%")
        print(f"  R²阈值: {self.validation.r2_threshold}")
        print(f"  置信水平: {self.validation.confidence_level}")
        
        print("\n【空间配置】")
        print(f"  插值方法: {self.spatial.interpolation_method}")
        print(f"  变差函数: {self.spatial.variogram_model}")
        print(f"  网格分辨率: {self.spatial.grid_resolution}m")
        print(f"  异常检测阈值: {self.spatial.anomaly_threshold_factor}σ")
        
        print("\n【预警配置】")
        print(f"  风险阈值: {self.warning.risk_thresholds}")
        print(f"  速度阈值: {self.warning.warning_velocity_threshold} mm/day")
        print(f"  最小预警置信度: {self.warning.min_warning_confidence}")
        
        print("\n【集成配置】")
        print(f"  模型权重: {self.ensemble.ensemble_weights}")
        print(f"  自适应权重: {'启用' if self.ensemble.adaptive_weighting else '禁用'}")
        print(f"  D-S融合方法: {self.ensemble.ds_combination_method}")
        
        print("\n【数据配置】")
        print(f"  基础路径: {self.data.base_path}")
        print(f"  历史长度: {self.data.history_length}")
        print(f"  预测步数: {self.data.forecast_horizon}")
        print(f"  特征列: {self.data.feature_columns}")
        
        print("\n" + "=" * 70)


# 默认配置实例
DEFAULT_CONFIG = SystemConfig()


def get_config(config_dict: Optional[Dict] = None) -> SystemConfig:
    """
    获取配置实例
    
    Args:
        config_dict: 可选的配置字典，用于覆盖默认配置
        
    Returns:
        SystemConfig实例
    """
    if config_dict is None:
        return DEFAULT_CONFIG
    
    return SystemConfig.from_dict(config_dict)


# ==================== 测试代码 ====================

def test_system_config():
    """测试系统配置"""
    print("=" * 70)
    print("测试 系统配置模块")
    print("=" * 70)
    
    # 使用默认配置
    print("\n1. 默认配置")
    print("-" * 50)
    config = SystemConfig()
    config.print_config()
    
    # 自定义配置
    print("\n2. 自定义配置")
    print("-" * 50)
    
    custom_model_config = ModelConfig(
        tcn_horizon=120,
        cfgm_alpha=0.7,
        fgm_fuzziness_ratio=0.15
    )
    
    custom_validation_config = ValidationConfig(
        mape_threshold=8.0,
        spatial_error_threshold=12.0
    )
    
    custom_config = SystemConfig(
        model_config=custom_model_config,
        validation_config=custom_validation_config
    )
    
    print(f"  自定义TCN预测步数: {custom_config.model.tcn_horizon}")
    print(f"  自定义MAPE阈值: {custom_config.validation.mape_threshold}%")
    print(f"  自定义空间误差阈值: {custom_config.validation.spatial_error_threshold}%")
    
    # 路径测试
    print("\n3. 路径管理")
    print("-" * 50)
    
    print(f"  数据路径: {config.get_data_path('test.csv')}")
    print(f"  模型路径: {config.get_model_path('model.pth')}")
    print(f"  输出路径: {config.get_output_path('result.json')}")
    print(f"  日志路径: {config.get_log_path('app.log')}")
    
    # 风险等级测试
    print("\n4. 风险等级判断")
    print("-" * 50)
    
    test_values = [5, 20, 40, 60]
    for value in test_values:
        level = config.get_risk_level(value)
        print(f"  值 {value} -> 风险等级: {level}")
    
    # 权重更新测试
    print("\n5. 集成权重更新")
    print("-" * 50)
    
    print(f"  初始权重: {config.ensemble.ensemble_weights}")
    
    new_weights = {
        'tcn': 0.4,
        'cfgm': 0.3,
        'fgm': 0.2,
        'vbmc': 0.1
    }
    config.update_ensemble_weights(new_weights)
    
    print(f"  更新后权重: {config.ensemble.ensemble_weights}")
    
    # 配置序列化测试
    print("\n6. 配置序列化")
    print("-" * 50)
    
    config_dict = config.to_dict()
    restored_config = SystemConfig.from_dict(config_dict)
    
    print(f"  原始MAPE阈值: {config.validation.mape_threshold}")
    print(f"  恢复后MAPE阈值: {restored_config.validation.mape_threshold}")
    print(f"  序列化成功: {config.validation.mape_threshold == restored_config.validation.mape_threshold}")
    
    print("\n" + "=" * 70)
    print("系统配置测试完成!")
    print("=" * 70)
    
    return config, custom_config


if __name__ == "__main__":
    test_system_config()
