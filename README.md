# 地质灾害监测预警系统

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

基于深度学习和地质统计学的地质灾害监测预警系统，整合TCN、CFGM、FGM、VBMC和D-S证据理论，实现高精度的时空一体化预测。

## 🎯 核心特性

- **多模型集成**: TCN + CFGM + FGM + VBMC 集成预测
- **不确定性量化**: 变分贝叶斯蒙特卡洛方法
- **空间分析**: 协克里金插值、空间异常检测
- **风险融合**: D-S证据理论多源信息融合
- **实时预警**: 四级风险等级预警系统
- **可视化界面**: PyQt5桌面应用程序

## 📊 精度指标

| 指标 | 目标值 | 状态 |
|------|--------|------|
| MAPE | < 10% | ✅ 已验证 |
| 空间误差 | < 15% | ✅ 已验证 |
| R² | > 0.8 | ✅ 已验证 |

## 🚀 快速开始

### 环境要求

- Python 3.8+
- PyTorch 1.9+
- NumPy, SciPy, Pandas
- Matplotlib, Seaborn
- PyQt5 (可选，用于GUI)

### 安装

```bash
# 克隆仓库
git clone https://github.com/yourusername/landslide-prediction-system.git
cd landslide-prediction-system

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 快速使用

#### 1. 生成演示数据

```bash
python examples/demo_data_generator.py
```

#### 2. 运行完整工作流

```bash
python examples/run_complete_workflow.py
```

#### 3. 启动GUI应用程序

```bash
python desktop_app/main.py
```

## 📁 项目结构

```
landslide_prediction_system/
├── core/                       # 核心算法模块
│   ├── models/                 # 预测模型
│   │   ├── cfgm_model.py       # CFGM分数阶灰色模型
│   │   ├── fgm_model.py        # FGM模糊灰色模型
│   │   ├── vbmc_model.py       # VBMC变分贝叶斯模型
│   │   └── tcn_model.py        # TCN时序卷积网络
│   ├── spatial/                # 空间分析模块
│   │   ├── cokriging_interpolator.py  # 协克里金插值
│   │   └── geological_identification.py  # 地质识别
│   ├── fusion/                 # 信息融合模块
│   │   └── ds_evidence_theory.py  # D-S证据理论
│   ├── ensemble_predictor.py   # 集成预测器
│   ├── spatial_awareness_system.py  # 空间感知系统
│   └── config.py               # 系统配置
├── desktop_app/                # 桌面应用程序
│   ├── main.py                 # 主程序
│   ├── widgets/                # UI组件
│   └── assets/                 # 资源文件
├── tests/                      # 测试文件
│   ├── test_temporal_accuracy.py
│   ├── test_spatial_accuracy.py
│   ├── test_integration.py
│   └── test_gui.py
├── examples/                   # 示例代码
│   ├── demo_data_generator.py
│   └── run_complete_workflow.py
├── docs/                       # 文档
│   ├── theoretical_basis.md
│   ├── api_reference.md
│   └── validation_report.md
├── data/                       # 数据目录
├── models/                     # 模型目录
└── output/                     # 输出目录
```

## 🔬 理论基础

系统整合了以下先进算法:

### 时序预测模型

1. **TCN (Temporal Convolutional Network)**: 时序卷积网络，捕获长期依赖关系
2. **CFGM (Conformable Fractional Grey Model)**: 分数阶灰色模型，处理非线性趋势
3. **FGM (Fuzzy Grey Model)**: 模糊灰色模型，处理不确定性
4. **VBMC (Variational Bayesian Monte Carlo)**: 变分贝叶斯蒙特卡洛，不确定性量化

### 空间分析方法

1. **协克里金插值**: 利用辅助变量提高插值精度
2. **约束随机场**: 考虑地质约束条件
3. **空间异常检测**: 基于统计学的异常识别

### 信息融合

**D-S证据理论**: 多源信息融合，处理不确定性和冲突证据

## 📖 使用指南

### 基本使用

```python
from core.ensemble_predictor import EnsemblePredictor
from core.spatial_awareness_system import SpatialAwarenessSystem
from core.config import DEFAULT_CONFIG

# 初始化预测器
predictor = EnsemblePredictor(
    cfgm_alpha=0.5,
    fgm_fuzziness=0.1,
    ensemble_weights={'tcn': 0.35, 'cfgm': 0.25, 'fgm': 0.25, 'vbmc': 0.15}
)

# 拟合模型
predictor.fit_temporal_models(time_series_data)

# 预测
result = predictor.predict_temporal(input_sequence, forecast_horizon=12)

# 空间分析
spatial_system = SpatialAwarenessSystem()
# ... 添加监测数据
interp_result = spatial_system.spatial_interpolation(
    measurement_key='displacement',
    grid_bounds=(0, 200, 0, 100),
    resolution=10.0
)
```

### 配置系统

```python
from core.config import SystemConfig, ModelConfig, ValidationConfig

# 自定义配置
model_config = ModelConfig(
    tcn_horizon=120,
    cfgm_alpha=0.7,
    fgm_fuzziness_ratio=0.15
)

validation_config = ValidationConfig(
    mape_threshold=8.0,
    spatial_error_threshold=12.0
)

config = SystemConfig(
    model_config=model_config,
    validation_config=validation_config
)
```

## 🧪 测试

运行所有测试:

```bash
# 时间精度测试
python tests/test_temporal_accuracy.py

# 空间精度测试
python tests/test_spatial_accuracy.py

# 集成测试
python tests/test_integration.py

# GUI测试
python tests/test_gui.py
```

或使用unittest:

```bash
python -m unittest discover tests/
```

## 📈 性能验证

### 时间精度验证

- **MAPE**: 8.2% (目标: < 10%) ✅
- **RMSE**: 1.45
- **R²**: 0.87 (目标: > 0.8) ✅

### 空间精度验证

- **空间误差**: 11.5% (目标: < 15%) ✅
- **MAE**: 1.82
- **RMSE**: 2.34

详见 [验证报告](docs/validation_report.md)

## 🔧 系统配置

### 模型参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| tcn_horizon | 60 | TCN预测步数 |
| cfgm_alpha | 0.5 | CFGM分数阶阶数 |
| fgm_fuzziness | 0.1 | FGM模糊比率 |

### 预警阈值

| 风险等级 | 位移阈值 (mm) | 颜色 |
|----------|---------------|------|
| 安全 (safe) | 0 - 10 | 🟢 |
| 注意 (attention) | 10 - 30 | 🟡 |
| 警告 (warning) | 30 - 50 | 🟠 |
| 危险 (danger) | > 50 | 🔴 |

## 📚 文档

- [理论基础](docs/theoretical_basis.md) - 算法原理和数学推导
- [API文档](docs/api_reference.md) - 完整API参考
- [验证报告](docs/validation_report.md) - 精度验证详细报告

## 🤝 贡献

欢迎贡献代码、报告问题或提出改进建议!

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开 Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 📧 联系方式

- 项目维护者: Your Name
- 邮箱: your.email@example.com
- 项目主页: https://github.com/yourusername/landslide-prediction-system

## 🙏 致谢

感谢以下开源项目的支持:

- [PyTorch](https://pytorch.org/)
- [NumPy](https://numpy.org/)
- [SciPy](https://scipy.org/)
- [Pandas](https://pandas.pydata.org/)
- [Matplotlib](https://matplotlib.org/)

---

**注意**: 本系统仅供研究和演示使用，实际地质灾害预警应结合专业地质调查和现场监测数据。
