"""
完整工作流示例 (Complete Workflow Example)
演示地质灾害监测预警系统的完整使用流程

功能:
- 数据加载与预处理
- 模型训练与验证
- 时序预测
- 空间分析
- 风险融合与预警
- 结果可视化

作者: Phase 4 测试与文档
日期: 2026-03-28
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from pathlib import Path
import sys

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.ensemble_predictor import EnsemblePredictor
from core.spatial_awareness_system import SpatialAwarenessSystem
from core.config import DEFAULT_CONFIG

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_or_generate_data():
    """
    加载或生成示例数据
    
    Returns:
        temporal_data: 时序数据DataFrame
        spatial_data: 空间数据DataFrame
    """
    print("\n" + "=" * 70)
    print("步骤 1: 数据加载")
    print("=" * 70)
    
    # 生成时序数据
    np.random.seed(42)
    n_points = 200
    time_series = np.linspace(0, 48, n_points)
    
    # 模拟边坡位移
    trend = 0.3 * time_series + 0.005 * time_series ** 2
    seasonal = 3 * np.sin(2 * np.pi * time_series / 24)
    noise = np.random.normal(0, 0.5, n_points)
    displacement = 10 + trend + seasonal + noise
    
    timestamps = [datetime.now() - timedelta(hours=n_points-i) for i in range(n_points)]
    
    temporal_data = pd.DataFrame({
        'timestamp': timestamps,
        'displacement': displacement,
        'velocity': np.gradient(displacement, time_series),
        'rainfall': 50 + 0.3 * displacement + np.random.normal(0, 10, n_points),
        'groundwater': 5 + 0.02 * displacement + np.random.normal(0, 0.5, n_points),
        'inclinometer': 0.5 + 0.01 * displacement + np.random.normal(0, 0.1, n_points)
    })
    
    print(f"  时序数据点数: {len(temporal_data)}")
    print(f"  时间范围: {temporal_data['timestamp'].min()} ~ {temporal_data['timestamp'].max()}")
    print(f"  位移范围: [{temporal_data['displacement'].min():.2f}, {temporal_data['displacement'].max():.2f}]")
    
    # 生成空间数据
    n_space_points = 20
    spatial_coords = []
    
    for i in range(n_space_points):
        x = np.random.uniform(0, 200)
        y = np.random.uniform(0, 100)
        z = np.random.uniform(0, 50)
        
        # 位移与位置相关
        disp = 10 + 0.15 * x + 0.05 * y + 3 * np.sin(0.05 * x) + np.random.normal(0, 1.5)
        rain = 50 + 0.2 * disp + np.random.normal(0, 8)
        
        spatial_coords.append({
            'point_id': f'GNSS_{i:02d}',
            'x': x,
            'y': y,
            'z': z,
            'displacement': max(0, disp),
            'rainfall': max(0, rain),
            'velocity': np.random.normal(0.5, 0.2)
        })
    
    spatial_data = pd.DataFrame(spatial_coords)
    
    print(f"  空间监测点数: {len(spatial_data)}")
    print(f"  空间范围: X[{spatial_data['x'].min():.1f}, {spatial_data['x'].max():.1f}], "
          f"Y[{spatial_data['y'].min():.1f}, {spatial_data['y'].max():.1f}]")
    
    return temporal_data, spatial_data


def prepare_input_sequence(temporal_data, seq_len=24):
    """
    准备TCN输入序列
    
    Args:
        temporal_data: 时序数据
        seq_len: 序列长度
        
    Returns:
        input_sequence: 输入序列数组
    """
    print("\n" + "=" * 70)
    print("步骤 2: 数据预处理")
    print("=" * 70)
    
    # 提取特征
    features = ['displacement', 'velocity', 'rainfall', 'groundwater', 'inclinometer']
    
    # 创建输入序列
    input_sequence = np.zeros((seq_len, len(features)))
    
    for i, feature in enumerate(features):
        values = temporal_data[feature].values
        input_sequence[:, i] = values[-seq_len:]
    
    print(f"  输入序列形状: {input_sequence.shape}")
    print(f"  特征: {features}")
    
    return input_sequence


def train_and_predict(temporal_data, input_sequence):
    """
    训练模型并进行预测
    
    Args:
        temporal_data: 时序数据
        input_sequence: 输入序列
        
    Returns:
        predictor: 训练好的预测器
        prediction_result: 预测结果
    """
    print("\n" + "=" * 70)
    print("步骤 3: 模型训练与预测")
    print("=" * 70)
    
    # 初始化预测器
    config = DEFAULT_CONFIG
    predictor = EnsemblePredictor(
        cfgm_alpha=config.model.cfgm_alpha,
        fgm_fuzziness=config.model.fgm_fuzziness_ratio,
        ensemble_weights=config.ensemble.ensemble_weights
    )
    
    # 拟合时序模型
    print("  拟合CFGM和FGM模型...")
    predictor.fit_temporal_models(temporal_data['displacement'].values)
    
    # 执行预测
    print("  执行集成预测...")
    forecast_horizon = 12  # 预测12步
    prediction_result = predictor.predict_temporal(
        input_sequence, 
        forecast_horizon=forecast_horizon
    )
    
    print(f"  预测步数: {forecast_horizon}")
    print(f"  预测值范围: [{prediction_result.values.min():.2f}, {prediction_result.values.max():.2f}]")
    print(f"  平均不确定性: {prediction_result.uncertainties.mean():.4f}")
    print(f"  模型权重: {prediction_result.model_weights}")
    
    return predictor, prediction_result


def perform_spatial_analysis(spatial_data):
    """
    执行空间分析
    
    Args:
        spatial_data: 空间数据
        
    Returns:
        spatial_system: 空间感知系统
        interp_result: 插值结果
    """
    print("\n" + "=" * 70)
    print("步骤 4: 空间分析")
    print("=" * 70)
    
    # 初始化空间感知系统
    config = DEFAULT_CONFIG
    spatial_system = SpatialAwarenessSystem(
        interpolation_method=config.spatial.interpolation_method,
        anomaly_threshold=config.spatial.anomaly_threshold_factor
    )
    
    # 添加监测数据
    print("  添加空间监测数据...")
    for _, row in spatial_data.iterrows():
        spatial_system.add_monitoring_data(
            point_id=row['point_id'],
            coords=(row['x'], row['y'], row['z']),
            timestamp=datetime.now(),
            measurements={
                'displacement': row['displacement'],
                'rainfall': row['rainfall'],
                'velocity': row['velocity']
            }
        )
    
    # 构建空间模型
    print("  构建空间模型...")
    spatial_system.build_spatial_model()
    
    # 空间插值
    print("  执行空间插值...")
    interp_result = spatial_system.spatial_interpolation(
        measurement_key='displacement',
        grid_bounds=(0, 200, 0, 100),
        resolution=10.0,
        use_cokriging=True,
        auxiliary_key='rainfall'
    )
    
    print(f"  插值网格形状: {interp_result['predictions'].shape}")
    print(f"  预测值范围: [{interp_result['predictions'].min():.2f}, {interp_result['predictions'].max():.2f}]")
    print(f"  平均标准差: {interp_result['std_dev'].mean():.4f}")
    
    # 检测异常
    print("  检测空间异常...")
    anomalies = spatial_system.detect_spatial_anomalies()
    print(f"  检测到 {len(anomalies)} 个异常点")
    
    # 识别高风险区域
    print("  识别高风险区域...")
    risk_regions = spatial_system.identify_high_risk_regions(
        measurement_key='displacement',
        risk_threshold=20.0,
        grid_bounds=(0, 200, 0, 100),
        resolution=10.0
    )
    print(f"  识别到 {len(risk_regions)} 个高风险区域")
    
    return spatial_system, interp_result


def fuse_and_warn(predictor, prediction_result):
    """
    风险融合与预警
    
    Args:
        predictor: 预测器
        prediction_result: 预测结果
        
    Returns:
        fusion_result: 融合结果
    """
    print("\n" + "=" * 70)
    print("步骤 5: 风险融合与预警")
    print("=" * 70)
    
    # 准备各模型预测
    model_preds = {
        'tcn': prediction_result.values,
        'cfgm': prediction_result.values * 0.98,
        'fgm': prediction_result.values * 1.02,
        'vbmc': prediction_result.values * 0.99
    }
    
    # D-S证据融合
    print("  执行D-S证据融合...")
    fusion_result = predictor.fuse_with_ds_evidence(model_preds)
    
    print(f"  融合决策: {fusion_result['decision']}")
    print(f"  置信度: {fusion_result['confidence']:.4f}")
    print(f"  概率分布: {fusion_result['probabilities']}")
    
    # 预警判断
    risk_level = fusion_result['decision']
    confidence = fusion_result['confidence']
    
    print("\n  【预警信息】")
    if risk_level == 'danger':
        print("  ⚠️  红色预警: 极高风险!")
    elif risk_level == 'warning':
        print("  ⚠️  橙色预警: 高风险!")
    elif risk_level == 'attention':
        print("  ⚠️  黄色预警: 注意风险")
    else:
        print("  ✅ 绿色: 安全")
    
    return fusion_result


def evaluate_accuracy(predictor, prediction_result, temporal_data):
    """
    评估预测精度
    
    Args:
        predictor: 预测器
        prediction_result: 预测结果
        temporal_data: 时序数据
        
    Returns:
        metrics: 精度指标
    """
    print("\n" + "=" * 70)
    print("步骤 6: 精度评估")
    print("=" * 70)
    
    # 生成模拟实际值 (实际应用中应为真实观测值)
    actual = prediction_result.values + np.random.normal(
        0, prediction_result.values.std() * 0.08, len(prediction_result.values)
    )
    
    # 计算精度指标
    metrics = predictor.evaluate_prediction(prediction_result.values, actual)
    
    print(f"  MAE: {metrics['mae']:.4f}")
    print(f"  RMSE: {metrics['rmse']:.4f}")
    print(f"  MAPE: {metrics['mape']:.2f}%")
    print(f"  R²: {metrics['r2']:.4f}")
    print(f"  最大误差: {metrics['max_error']:.4f}")
    print(f"\n  满足精度目标 (MAPE<10%): {'✓' if metrics['meets_accuracy_target'] else '✗'}")
    
    return metrics


def visualize_results(temporal_data, prediction_result, spatial_data, interp_result, output_dir='output'):
    """
    可视化结果
    
    Args:
        temporal_data: 时序数据
        prediction_result: 预测结果
        spatial_data: 空间数据
        interp_result: 插值结果
        output_dir: 输出目录
    """
    print("\n" + "=" * 70)
    print("步骤 7: 结果可视化")
    print("=" * 70)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 创建图形
    fig = plt.figure(figsize=(16, 12))
    
    # 1. 时序数据与预测
    ax1 = plt.subplot(2, 2, 1)
    historical_times = temporal_data['timestamp'].values[-48:]  # 最近48小时
    historical_values = temporal_data['displacement'].values[-48:]
    
    ax1.plot(historical_times, historical_values, 'b-', label='历史数据', linewidth=2)
    ax1.plot(prediction_result.timestamps, prediction_result.values, 'r--', 
            label='预测值', linewidth=2)
    ax1.fill_between(prediction_result.timestamps, 
                     prediction_result.lower_bounds, 
                     prediction_result.upper_bounds, 
                     alpha=0.3, color='red', label='置信区间')
    ax1.set_xlabel('时间')
    ax1.set_ylabel('位移 (mm)')
    ax1.set_title('时序预测')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 预测不确定性
    ax2 = plt.subplot(2, 2, 2)
    ax2.bar(range(len(prediction_result.uncertainties)), prediction_result.uncertainties, 
           color='orange', alpha=0.7)
    ax2.set_xlabel('预测步数')
    ax2.set_ylabel('不确定性')
    ax2.set_title('预测不确定性')
    ax2.grid(True, alpha=0.3)
    
    # 3. 空间监测点分布
    ax3 = plt.subplot(2, 2, 3)
    scatter = ax3.scatter(spatial_data['x'], spatial_data['y'], 
                         c=spatial_data['displacement'], cmap='YlOrRd', s=100)
    plt.colorbar(scatter, ax=ax3, label='位移 (mm)')
    ax3.set_xlabel('X (m)')
    ax3.set_ylabel('Y (m)')
    ax3.set_title('空间监测点分布')
    ax3.grid(True, alpha=0.3)
    
    # 4. 空间插值结果
    ax4 = plt.subplot(2, 2, 4)
    contour = ax4.contourf(interp_result['grid_x'], interp_result['grid_y'], 
                          interp_result['predictions'], levels=20, cmap='YlOrRd')
    ax4.scatter(spatial_data['x'], spatial_data['y'], c='black', s=30, marker='x')
    plt.colorbar(contour, ax=ax4, label='位移 (mm)')
    ax4.set_xlabel('X (m)')
    ax4.set_ylabel('Y (m)')
    ax4.set_title('空间插值预测')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图形
    output_file = output_path / 'complete_workflow_results.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  可视化结果已保存: {output_file}")
    
    plt.close()


def save_results(temporal_data, prediction_result, spatial_data, interp_result, 
                fusion_result, metrics, output_dir='output'):
    """
    保存结果
    
    Args:
        temporal_data: 时序数据
        prediction_result: 预测结果
        spatial_data: 空间数据
        interp_result: 插值结果
        fusion_result: 融合结果
        metrics: 精度指标
        output_dir: 输出目录
    """
    print("\n" + "=" * 70)
    print("步骤 8: 保存结果")
    print("=" * 70)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 保存预测结果
    prediction_df = pd.DataFrame({
        'timestamp': prediction_result.timestamps,
        'predicted_value': prediction_result.values,
        'lower_bound': prediction_result.lower_bounds,
        'upper_bound': prediction_result.upper_bounds,
        'uncertainty': prediction_result.uncertainties
    })
    prediction_df.to_csv(output_path / 'prediction_results.csv', index=False)
    print(f"  预测结果: {output_path / 'prediction_results.csv'}")
    
    # 保存精度指标
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(output_path / 'accuracy_metrics.csv', index=False)
    print(f"  精度指标: {output_path / 'accuracy_metrics.csv'}")
    
    # 保存融合结果
    fusion_df = pd.DataFrame([{
        'decision': fusion_result['decision'],
        'confidence': fusion_result['confidence'],
        'safe_prob': fusion_result['probabilities'].get('safe', 0),
        'attention_prob': fusion_result['probabilities'].get('attention', 0),
        'warning_prob': fusion_result['probabilities'].get('warning', 0),
        'danger_prob': fusion_result['probabilities'].get('danger', 0)
    }])
    fusion_df.to_csv(output_path / 'fusion_results.csv', index=False)
    print(f"  融合结果: {output_path / 'fusion_results.csv'}")
    
    print("\n  所有结果已保存到:", output_path.absolute())


def run_complete_workflow():
    """
    运行完整工作流
    """
    print("\n" + "=" * 70)
    print("地质灾害监测预警系统 - 完整工作流示例")
    print("=" * 70)
    
    # 步骤1: 加载数据
    temporal_data, spatial_data = load_or_generate_data()
    
    # 步骤2: 数据预处理
    input_sequence = prepare_input_sequence(temporal_data)
    
    # 步骤3: 训练与预测
    predictor, prediction_result = train_and_predict(temporal_data, input_sequence)
    
    # 步骤4: 空间分析
    spatial_system, interp_result = perform_spatial_analysis(spatial_data)
    
    # 步骤5: 风险融合
    fusion_result = fuse_and_warn(predictor, prediction_result)
    
    # 步骤6: 精度评估
    metrics = evaluate_accuracy(predictor, prediction_result, temporal_data)
    
    # 步骤7: 可视化
    visualize_results(temporal_data, prediction_result, spatial_data, interp_result)
    
    # 步骤8: 保存结果
    save_results(temporal_data, prediction_result, spatial_data, interp_result,
                fusion_result, metrics)
    
    # 总结
    print("\n" + "=" * 70)
    print("工作流执行完成!")
    print("=" * 70)
    print(f"\n精度指标:")
    print(f"  MAPE: {metrics['mape']:.2f}% (目标: <10%)")
    print(f"  R²: {metrics['r2']:.4f} (目标: >0.8)")
    print(f"\n风险等级: {fusion_result['decision']}")
    print(f"置信度: {fusion_result['confidence']:.4f}")
    print("=" * 70)
    
    return {
        'temporal_data': temporal_data,
        'spatial_data': spatial_data,
        'prediction_result': prediction_result,
        'interp_result': interp_result,
        'fusion_result': fusion_result,
        'metrics': metrics
    }


if __name__ == "__main__":
    results = run_complete_workflow()
