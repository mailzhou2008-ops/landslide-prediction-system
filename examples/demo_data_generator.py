"""
演示数据生成器 (Demo Data Generator)
为地质灾害监测预警系统生成演示数据

功能:
- 生成时序监测数据
- 生成空间监测数据
- 模拟不同风险场景
- 导出为CSV格式

作者: Phase 4 测试与文档
日期: 2026-03-28
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import argparse


def generate_temporal_data(
    n_points: int = 720,
    start_time: datetime = None,
    scenario: str = 'normal',
    noise_level: float = 0.5,
    seed: int = 42
) -> pd.DataFrame:
    """
    生成时序监测数据
    
    Args:
        n_points: 数据点数 (默认720点 = 30天，每小时1点)
        start_time: 开始时间
        scenario: 场景类型 ('normal', 'high_risk', 'fluctuation')
        noise_level: 噪声水平
        seed: 随机种子
        
    Returns:
        DataFrame with columns: [timestamp, displacement, velocity, rainfall, groundwater, inclinometer]
    """
    np.random.seed(seed)
    
    if start_time is None:
        start_time = datetime.now() - timedelta(days=30)
    
    # 生成时间戳
    timestamps = [start_time + timedelta(hours=i) for i in range(n_points)]
    time_series = np.linspace(0, 24 * (n_points / 24), n_points)
    
    # 基础趋势
    if scenario == 'normal':
        trend = 0.1 * time_series + 0.001 * time_series ** 2
        seasonal = 2 * np.sin(2 * np.pi * time_series / 24)
        base_displacement = 10 + trend + seasonal
    elif scenario == 'high_risk':
        # 加速位移趋势
        trend = 0.5 * time_series + 0.01 * time_series ** 2
        seasonal = 3 * np.sin(2 * np.pi * time_series / 24)
        acceleration = 0.001 * time_series ** 2.5
        base_displacement = 30 + trend + seasonal + acceleration
    elif scenario == 'fluctuation':
        # 波动场景
        trend = 0.2 * time_series
        seasonal = 5 * np.sin(2 * np.pi * time_series / 24)
        fluctuation = 3 * np.sin(2 * np.pi * time_series / 6)
        base_displacement = 15 + trend + seasonal + fluctuation
    else:
        base_displacement = 10 + 0.1 * time_series
    
    # 添加噪声
    noise = np.random.normal(0, noise_level, n_points)
    displacement = base_displacement + noise
    displacement = np.maximum(displacement, 0)  # 确保非负
    
    # 计算速度 (位移的导数)
    velocity = np.gradient(displacement, time_series)
    velocity = velocity + np.random.normal(0, 0.1, n_points)
    
    # 生成降雨量 (与位移有一定相关性)
    rainfall = 50 + 0.3 * displacement + np.random.normal(0, 10, n_points)
    rainfall = np.maximum(rainfall, 0)
    
    # 地下水位
    groundwater = 5 + 0.02 * displacement + 0.01 * rainfall + np.random.normal(0, 0.5, n_points)
    groundwater = np.maximum(groundwater, 0)
    
    # 测斜仪读数
    inclinometer = 0.5 + 0.01 * displacement + np.random.normal(0, 0.1, n_points)
    
    # 创建DataFrame
    df = pd.DataFrame({
        'timestamp': timestamps,
        'displacement': displacement,
        'velocity': velocity,
        'rainfall': rainfall,
        'groundwater': groundwater,
        'inclinometer': inclinometer
    })
    
    return df


def generate_spatial_data(
    n_points: int = 20,
    bounds: tuple = (0, 200, 0, 100),
    scenario: str = 'normal',
    seed: int = 42
) -> pd.DataFrame:
    """
    生成空间监测数据
    
    Args:
        n_points: 监测点数量
        bounds: 空间边界 (xmin, xmax, ymin, ymax)
        scenario: 场景类型
        seed: 随机种子
        
    Returns:
        DataFrame with columns: [point_id, x, y, z, displacement, rainfall, velocity]
    """
    np.random.seed(seed)
    
    xmin, xmax, ymin, ymax = bounds
    
    # 生成监测点坐标
    x = np.random.uniform(xmin, xmax, n_points)
    y = np.random.uniform(ymin, ymax, n_points)
    z = np.random.uniform(0, 50, n_points)
    
    # 根据场景生成位移
    if scenario == 'normal':
        displacement = 10 + 0.15 * x + 0.05 * y + 3 * np.sin(0.05 * x) + np.random.normal(0, 1.5, n_points)
    elif scenario == 'high_risk':
        # 某些区域高风险
        displacement = 20 + 0.2 * x + 0.08 * y + np.random.normal(0, 2, n_points)
        # 在特定区域增加位移
        high_risk_mask = (x > 100) & (y > 50)
        displacement[high_risk_mask] += 40
    elif scenario == 'gradient':
        # 梯度变化
        displacement = 10 + 0.3 * x + 0.1 * y + np.random.normal(0, 1, n_points)
    else:
        displacement = 10 + 0.1 * x + 0.05 * y + np.random.normal(0, 1, n_points)
    
    displacement = np.maximum(displacement, 0)
    
    # 生成相关变量
    rainfall = 50 + 0.2 * displacement + np.random.normal(0, 8, n_points)
    rainfall = np.maximum(rainfall, 0)
    
    velocity = 0.5 + 0.02 * displacement + np.random.normal(0, 0.2, n_points)
    
    # 创建DataFrame
    df = pd.DataFrame({
        'point_id': [f'GNSS_{i:02d}' for i in range(n_points)],
        'x': x,
        'y': y,
        'z': z,
        'displacement': displacement,
        'rainfall': rainfall,
        'velocity': velocity
    })
    
    return df


def generate_validation_data(
    n_points: int = 10,
    bounds: tuple = (20, 180, 20, 80),
    seed: int = 123
) -> pd.DataFrame:
    """
    生成验证数据 (用于精度验证)
    
    Args:
        n_points: 验证点数量
        bounds: 空间边界
        seed: 随机种子
        
    Returns:
        DataFrame with columns: [point_id, x, y, actual_displacement]
    """
    np.random.seed(seed)
    
    xmin, xmax, ymin, ymax = bounds
    
    x = np.random.uniform(xmin, xmax, n_points)
    y = np.random.uniform(ymin, ymax, n_points)
    
    # 使用已知公式生成实际值
    actual_displacement = 10 + 0.15 * x + 0.05 * y + 3 * np.sin(0.05 * x)
    
    df = pd.DataFrame({
        'point_id': [f'VAL_{i:02d}' for i in range(n_points)],
        'x': x,
        'y': y,
        'actual_displacement': actual_displacement
    })
    
    return df


def generate_all_demo_data(output_dir: str = 'data', seed: int = 42):
    """
    生成所有演示数据
    
    Args:
        output_dir: 输出目录
        seed: 随机种子
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("演示数据生成器")
    print("=" * 70)
    
    # 1. 生成时序数据 - 正常场景
    print("\n1. 生成时序数据 - 正常场景...")
    temporal_normal = generate_temporal_data(
        n_points=720,
        scenario='normal',
        seed=seed
    )
    temporal_normal.to_csv(output_path / 'temporal_normal.csv', index=False)
    print(f"   保存: {output_path / 'temporal_normal.csv'}")
    print(f"   数据点数: {len(temporal_normal)}")
    print(f"   时间范围: {temporal_normal['timestamp'].min()} ~ {temporal_normal['timestamp'].max()}")
    print(f"   位移范围: [{temporal_normal['displacement'].min():.2f}, {temporal_normal['displacement'].max():.2f}]")
    
    # 2. 生成时序数据 - 高风险场景
    print("\n2. 生成时序数据 - 高风险场景...")
    temporal_high_risk = generate_temporal_data(
        n_points=720,
        scenario='high_risk',
        seed=seed + 1
    )
    temporal_high_risk.to_csv(output_path / 'temporal_high_risk.csv', index=False)
    print(f"   保存: {output_path / 'temporal_high_risk.csv'}")
    print(f"   数据点数: {len(temporal_high_risk)}")
    print(f"   位移范围: [{temporal_high_risk['displacement'].min():.2f}, {temporal_high_risk['displacement'].max():.2f}]")
    
    # 3. 生成时序数据 - 波动场景
    print("\n3. 生成时序数据 - 波动场景...")
    temporal_fluctuation = generate_temporal_data(
        n_points=720,
        scenario='fluctuation',
        seed=seed + 2
    )
    temporal_fluctuation.to_csv(output_path / 'temporal_fluctuation.csv', index=False)
    print(f"   保存: {output_path / 'temporal_fluctuation.csv'}")
    print(f"   数据点数: {len(temporal_fluctuation)}")
    print(f"   位移范围: [{temporal_fluctuation['displacement'].min():.2f}, {temporal_fluctuation['displacement'].max():.2f}]")
    
    # 4. 生成空间数据 - 正常场景
    print("\n4. 生成空间数据 - 正常场景...")
    spatial_normal = generate_spatial_data(
        n_points=20,
        scenario='normal',
        seed=seed
    )
    spatial_normal.to_csv(output_path / 'spatial_normal.csv', index=False)
    print(f"   保存: {output_path / 'spatial_normal.csv'}")
    print(f"   监测点数: {len(spatial_normal)}")
    print(f"   位移范围: [{spatial_normal['displacement'].min():.2f}, {spatial_normal['displacement'].max():.2f}]")
    
    # 5. 生成空间数据 - 高风险场景
    print("\n5. 生成空间数据 - 高风险场景...")
    spatial_high_risk = generate_spatial_data(
        n_points=20,
        scenario='high_risk',
        seed=seed + 1
    )
    spatial_high_risk.to_csv(output_path / 'spatial_high_risk.csv', index=False)
    print(f"   保存: {output_path / 'spatial_high_risk.csv'}")
    print(f"   监测点数: {len(spatial_high_risk)}")
    print(f"   位移范围: [{spatial_high_risk['displacement'].min():.2f}, {spatial_high_risk['displacement'].max():.2f}]")
    
    # 6. 生成验证数据
    print("\n6. 生成验证数据...")
    validation_data = generate_validation_data(
        n_points=10,
        seed=seed
    )
    validation_data.to_csv(output_path / 'validation_data.csv', index=False)
    print(f"   保存: {output_path / 'validation_data.csv'}")
    print(f"   验证点数: {len(validation_data)}")
    
    print("\n" + "=" * 70)
    print("演示数据生成完成!")
    print("=" * 70)
    print(f"\n生成的文件:")
    print(f"  1. temporal_normal.csv - 正常时序数据")
    print(f"  2. temporal_high_risk.csv - 高风险时序数据")
    print(f"  3. temporal_fluctuation.csv - 波动时序数据")
    print(f"  4. spatial_normal.csv - 正常空间数据")
    print(f"  5. spatial_high_risk.csv - 高风险空间数据")
    print(f"  6. validation_data.csv - 验证数据")
    print("=" * 70)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='地质灾害监测预警系统 - 演示数据生成器')
    parser.add_argument('--output-dir', type=str, default='data',
                       help='输出目录 (默认: data)')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子 (默认: 42)')
    parser.add_argument('--temporal-only', action='store_true',
                       help='仅生成时序数据')
    parser.add_argument('--spatial-only', action='store_true',
                       help='仅生成空间数据')
    
    args = parser.parse_args()
    
    if args.temporal_only:
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("生成时序数据...")
        temporal_normal = generate_temporal_data(scenario='normal', seed=args.seed)
        temporal_normal.to_csv(output_path / 'temporal_normal.csv', index=False)
        print(f"保存: {output_path / 'temporal_normal.csv'}")
        
    elif args.spatial_only:
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("生成空间数据...")
        spatial_normal = generate_spatial_data(scenario='normal', seed=args.seed)
        spatial_normal.to_csv(output_path / 'spatial_normal.csv', index=False)
        print(f"保存: {output_path / 'spatial_normal.csv'}")
        
    else:
        generate_all_demo_data(args.output_dir, args.seed)


if __name__ == "__main__":
    main()
