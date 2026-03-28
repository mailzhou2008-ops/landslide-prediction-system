# API 参考文档 (API Reference)

## 概述

本文档提供地质灾害监测预警系统的完整API参考。

## 核心模块

### 1. EnsemblePredictor (集成预测器)

位于: `core.ensemble_predictor`

#### 类定义

```python
class EnsemblePredictor:
    def __init__(
        self,
        tcn_model_path: Optional[str] = None,
        cfgm_alpha: float = 0.5,
        fgm_fuzziness: float = 0.1,
        vbmc_bounds: Optional[np.ndarray] = None,
        ensemble_weights: Optional[Dict[str, float]] = None,
        device: str = 'cpu'
    )
```

#### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| tcn_model_path | str | None | TCN模型文件路径 |
| cfgm_alpha | float | 0.5 | CFGM分数阶阶数 |
| fgm_fuzziness | float | 0.1 | FGM模糊比率 |
| vbmc_bounds | np.ndarray | None | VBMC参数边界 |
| ensemble_weights | dict | None | 集成权重 |
| device | str | 'cpu' | 计算设备 |

#### 方法

##### fit_temporal_models

```python
def fit_temporal_models(self, time_series: np.ndarray) -> 'EnsemblePredictor'
```

拟合时序模型(CFGM, FGM)。

**参数:**
- `time_series`: 时间序列数据

**返回:**
- self

**示例:**
```python
predictor = EnsemblePredictor()
predictor.fit_temporal_models(displacement_data)
```

##### predict_temporal

```python
def predict_temporal(
    self,
    input_sequence: np.ndarray,
    forecast_horizon: int = 12,
    update_weights: bool = True
) -> TemporalPrediction
```

执行时序集成预测。

**参数:**
- `input_sequence`: 输入序列 [seq_len, features]
- `forecast_horizon`: 预测步数
- `update_weights`: 是否更新集成权重

**返回:**
- `TemporalPrediction` 对象

**示例:**
```python
result = predictor.predict_temporal(input_seq, forecast_horizon=12)
print(result.values)  # 预测值
print(result.uncertainties)  # 不确定性
```

##### fuse_with_ds_evidence

```python
def fuse_with_ds_evidence(
    self,
    model_predictions: Dict[str, np.ndarray],
    risk_thresholds: Dict[str, Tuple[float, float]] = None
) -> Dict
```

使用D-S证据理论融合多模型预测结果。

**参数:**
- `model_predictions`: 各模型预测值字典
- `risk_thresholds`: 风险等级阈值

**返回:**
- 融合结果字典

**示例:**
```python
model_preds = {
    'tcn': tcn_predictions,
    'cfgm': cfgm_predictions,
    'fgm': fgm_predictions
}
fusion_result = predictor.fuse_with_ds_evidence(model_preds)
print(fusion_result['decision'])  # 融合决策
print(fusion_result['confidence'])  # 置信度
```

##### evaluate_prediction

```python
def evaluate_prediction(
    self,
    predictions: np.ndarray,
    actual_values: np.ndarray
) -> Dict
```

评估预测性能。

**参数:**
- `predictions`: 预测值
- `actual_values`: 实际值

**返回:**
- 评估指标字典

**示例:**
```python
metrics = predictor.evaluate_prediction(predictions, actual)
print(f"MAPE: {metrics['mape']:.2f}%")
print(f"R²: {metrics['r2']:.4f}")
```

### 2. SpatialAwarenessSystem (空间感知系统)

位于: `core.spatial_awareness_system`

#### 类定义

```python
class SpatialAwarenessSystem:
    def __init__(
        self,
        interpolation_method: str = 'cokriging',
        anomaly_threshold: float = 2.0
    )
```

#### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| interpolation_method | str | 'cokriging' | 插值方法 |
| anomaly_threshold | float | 2.0 | 异常检测阈值 |

#### 方法

##### add_monitoring_data

```python
def add_monitoring_data(
    self,
    point_id: str,
    coords: Tuple[float, float, float],
    timestamp: datetime,
    measurements: Dict[str, float],
    uncertainty: float = 0.0
) -> 'SpatialAwarenessSystem'
```

添加监测数据。

**参数:**
- `point_id`: 监测点ID
- `coords`: 坐标 (x, y, z)
- `timestamp`: 时间戳
- `measurements`: 测量值字典
- `uncertainty`: 不确定性

**示例:**
```python
spatial_system.add_monitoring_data(
    point_id='GNSS_01',
    coords=(100.5, 50.3, 25.0),
    timestamp=datetime.now(),
    measurements={'displacement': 15.2, 'rainfall': 45.0}
)
```

##### build_spatial_model

```python
def build_spatial_model(self) -> 'SpatialAwarenessSystem'
```

构建空间模型。

**返回:**
- self

##### spatial_interpolation

```python
def spatial_interpolation(
    self,
    measurement_key: str,
    grid_bounds: Tuple[float, float, float, float],
    resolution: float = 10.0,
    use_cokriging: bool = True,
    auxiliary_key: Optional[str] = None
) -> Dict
```

执行空间插值。

**参数:**
- `measurement_key`: 主变量键
- `grid_bounds`: 网格边界 (xmin, xmax, ymin, ymax)
- `resolution`: 网格分辨率
- `use_cokriging`: 是否使用协克里金
- `auxiliary_key`: 辅助变量键

**返回:**
- 插值结果字典

**示例:**
```python
interp_result = spatial_system.spatial_interpolation(
    measurement_key='displacement',
    grid_bounds=(0, 200, 0, 100),
    resolution=10.0,
    use_cokriging=True,
    auxiliary_key='rainfall'
)
```

##### detect_spatial_anomalies

```python
def detect_spatial_anomalies(self) -> List[Dict]
```

检测空间异常。

**返回:**
- 异常点列表

##### identify_high_risk_regions

```python
def identify_high_risk_regions(
    self,
    measurement_key: str,
    risk_threshold: float,
    grid_bounds: Tuple[float, float, float, float],
    resolution: float = 10.0
) -> List[Dict]
```

识别高风险区域。

**参数:**
- `measurement_key`: 测量值键
- `risk_threshold`: 风险阈值
- `grid_bounds`: 网格边界
- `resolution`: 网格分辨率

**返回:**
- 高风险区域列表

##### calculate_spatial_error

```python
def calculate_spatial_error(
    self,
    validation_points: Dict[str, Tuple[Tuple[float, float], float]],
    measurement_key: str
) -> Dict
```

计算空间预测误差。

**参数:**
- `validation_points`: 验证点字典
- `measurement_key`: 测量值键

**返回:**
- 误差统计字典

### 3. SystemConfig (系统配置)

位于: `core.config`

#### 类定义

```python
class SystemConfig:
    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        validation_config: Optional[ValidationConfig] = None,
        spatial_config: Optional[SpatialConfig] = None,
        warning_config: Optional[WarningConfig] = None,
        data_config: Optional[DataConfig] = None,
        ensemble_config: Optional[EnsembleConfig] = None,
        logging_config: Optional[LoggingConfig] = None
    )
```

#### 配置类

##### ModelConfig

```python
@dataclass
class ModelConfig:
    tcn_input_size: int = 5
    tcn_output_size: int = 5
    tcn_num_channels: List[int] = [32, 64, 128]
    tcn_kernel_size: int = 3
    tcn_dropout: float = 0.1
    tcn_horizon: int = 60
    cfgm_alpha: float = 0.5
    fgm_fuzziness_ratio: float = 0.1
```

##### ValidationConfig

```python
@dataclass
class ValidationConfig:
    mape_threshold: float = 10.0
    spatial_error_threshold: float = 15.0
    r2_threshold: float = 0.8
    confidence_level: float = 0.95
```

##### SpatialConfig

```python
@dataclass
class SpatialConfig:
    interpolation_method: str = 'cokriging'
    variogram_model: str = 'spherical'
    grid_resolution: float = 10.0
    anomaly_threshold_factor: float = 2.0
```

#### 方法

##### get_data_path

```python
def get_data_path(self, filename: str) -> str
```

获取数据文件路径。

##### get_model_path

```python
def get_model_path(self, filename: str) -> str
```

获取模型文件路径。

##### get_risk_level

```python
def get_risk_level(self, value: float) -> str
```

根据数值获取风险等级。

**返回:**
- 'safe', 'attention', 'warning', 或 'danger'

## 数据类

### TemporalPrediction

```python
@dataclass
class TemporalPrediction:
    timestamps: List[datetime]
    values: np.ndarray
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    uncertainties: np.ndarray
    model_weights: Dict[str, np.ndarray]
```

### SpatialPoint

```python
@dataclass
class SpatialPoint:
    point_id: str
    coords: Tuple[float, float, float]
    timestamp: datetime
    measurements: Dict[str, float]
    uncertainty: float = 0.0
```

### PredictionResult

```python
@dataclass
class PredictionResult:
    timestamp: datetime
    spatial_coords: Tuple[float, float, float]
    predicted_value: float
    confidence_interval: Tuple[float, float]
    uncertainty: float
    risk_level: str
    model_contributions: Dict[str, float]
    spatial_context: Dict
```

## 子模块

### CFGMModel

位于: `core.models.cfgm_model`

```python
class CFGMModel:
    def __init__(self, alpha: float = 0.5, use_optimization: bool = True)
    def fit(self, time_series: np.ndarray) -> 'CFGMModel'
    def predict(self, steps: int) -> np.ndarray
    def evaluate(self) -> Dict[str, float]
```

### FGMModel

位于: `core.models.fgm_model`

```python
class FGMModel:
    def __init__(self, fuzziness_ratio: float = 0.1)
    def fit(self, time_series: np.ndarray) -> 'FGMModel'
    def predict_crisp(self, steps: int) -> np.ndarray
    def predict_fuzzy(self, steps: int) -> List[FuzzyNumber]
```

### VBMCModel

位于: `core.models.vbmc_model`

```python
class VBMCModel:
    def __init__(
        self,
        dim: int,
        bounds: np.ndarray,
        n_init: int = 10,
        n_iter: int = 50
    )
    def fit(self, data: np.ndarray)
    def predict(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]
```

### CokrigingInterpolator

位于: `core.spatial.cokriging_interpolator`

```python
class CokrigingInterpolator:
    def __init__(
        self,
        variogram_primary: Variogram,
        variogram_secondary: Variogram,
        variogram_cross: Variogram
    )
    def fit(
        self,
        coords_primary: np.ndarray,
        values_primary: np.ndarray,
        coords_secondary: np.ndarray,
        values_secondary: np.ndarray
    )
    def predict(
        self,
        coords_new: np.ndarray,
        return_variance: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]
```

### DempsterShaferFusion

位于: `core.fusion.ds_evidence_theory`

```python
class DempsterShaferFusion:
    def __init__(self, hypotheses: Optional[Set] = None)
    def add_evidence(self, evidence: Evidence)
    def combine(self) -> Dict
    def decision(self, method: str = 'pignistic', threshold: float = 0.5) -> Dict
```

## 常量

### 默认配置

```python
DEFAULT_CONFIG = SystemConfig()
```

### 风险阈值

```python
RISK_THRESHOLDS = {
    'safe': (0, 10),
    'attention': (10, 30),
    'warning': (30, 50),
    'danger': (50, float('inf'))
}
```

## 异常处理

### 自定义异常

```python
class PredictionError(Exception):
    """预测错误"""
    pass

class SpatialAnalysisError(Exception):
    """空间分析错误"""
    pass

class FusionError(Exception):
    """融合错误"""
    pass
```

## 工具函数

### 数据预处理

```python
def normalize_data(data: np.ndarray, method: str = 'minmax') -> np.ndarray
```

### 评估指标

```python
def calculate_mape(actual: np.ndarray, predicted: np.ndarray) -> float
def calculate_rmse(actual: np.ndarray, predicted: np.ndarray) -> float
def calculate_r2(actual: np.ndarray, predicted: np.ndarray) -> float
```

### 可视化

```python
def plot_temporal_prediction(
    historical_data: pd.DataFrame,
    prediction_result: TemporalPrediction,
    save_path: Optional[str] = None
)

def plot_spatial_interpolation(
    interp_result: Dict,
    monitoring_points: pd.DataFrame,
    save_path: Optional[str] = None
)
```

## 使用示例

### 完整示例

```python
import numpy as np
from datetime import datetime
from core.ensemble_predictor import EnsemblePredictor
from core.spatial_awareness_system import SpatialAwarenessSystem
from core.config import DEFAULT_CONFIG

# 初始化
config = DEFAULT_CONFIG
predictor = EnsemblePredictor(
    cfgm_alpha=config.model.cfgm_alpha,
    fgm_fuzziness=config.model.fgm_fuzziness_ratio
)
spatial_system = SpatialAwarenessSystem()

# 加载数据
time_series = np.load('displacement_data.npy')
input_sequence = np.load('input_sequence.npy')

# 拟合和预测
predictor.fit_temporal_models(time_series)
prediction = predictor.predict_temporal(input_sequence, forecast_horizon=12)

# 空间分析
spatial_system.add_monitoring_data(
    point_id='GNSS_01',
    coords=(100, 50, 25),
    timestamp=datetime.now(),
    measurements={'displacement': 15.2}
)
spatial_system.build_spatial_model()
interp_result = spatial_system.spatial_interpolation(
    measurement_key='displacement',
    grid_bounds=(0, 200, 0, 100),
    resolution=10.0
)

# 风险融合
model_preds = {
    'tcn': prediction.values,
    'cfgm': prediction.values * 0.98,
    'fgm': prediction.values * 1.02
}
fusion_result = predictor.fuse_with_ds_evidence(model_preds)

print(f"风险等级: {fusion_result['decision']}")
print(f"置信度: {fusion_result['confidence']}")
```

---

*文档版本: 1.0*
*最后更新: 2026-03-28*
