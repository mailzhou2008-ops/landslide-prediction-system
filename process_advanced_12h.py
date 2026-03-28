import pandas as pd
import numpy as np
import os

def calculate_slope(series):
    """
    计算窗口内的线性斜率（物理意义：位移速率/受力变化率）
    """
    if len(series) < 2:
        return 0.0
    try:
        y = series.values
        x = np.arange(len(y))
        # 使用最小二乘法拟合斜率
        slope, _ = np.polyfit(x, y, 1)
        return slope
    except:
        return 0.0

def run_advanced_compression(input_file="data_xuni.csv", output_file="data_12h_advanced.csv"):
    # 1. 读取文件
    print(f"正在读取原始数据: {input_file}...")
    if not os.path.exists(input_file):
        print(f"错误：找不到文件 {input_file}")
        return

    df = None
    # 尝试多种编码格式，防止中文乱码
    for enc in ['utf-8-sig', 'gbk', 'utf-8']:
        try:
            df = pd.read_csv(input_file, encoding=enc)
            print(f"成功以 {enc} 编码读取数据。")
            break
        except:
            continue
    
    if df is None:
        print("无法读取 CSV 文件，请检查编码格式。")
        return

    # 2. 转换时间格式并排序
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(['point_id', 'timestamp'])

    # 3. 定义高级聚合逻辑
    # 我们不仅要均值，还要最大值（突变）、标准差（稳定性）和斜率（速率）
    agg_logic = {
        'gnss_east': ['mean', 'std'],      
        'gnss_north': ['mean', 'std'],
        'gnss_height': ['mean', 'std'],
        'force': ['mean', 'max', 'std'],   
        'displacement': ['mean', 'max', 'std', calculate_slope], 
        'x_axis': ['mean'],                
        'y_axis': ['mean'],
        'z_axis': ['mean']
    }

    print("开始按 12 小时窗口提取高级特征...")

    # 4. 执行分组重采样
    # 按点位编号分组，每 12 小时聚合一次
    resampled = df.groupby('point_id').apply(
        lambda x: x.set_index('timestamp').resample('12H').agg(agg_logic)
    )

    # 5. 清理列名（将多级索引转换为单级，如 displacement_slope）
    resampled.columns = [
        f"{col[0]}_{col[1]}" if col[1] != 'calculate_slope' else f"{col[0]}_slope" 
        for col in resampled.columns
    ]
    resampled = resampled.reset_index()

    # 6. 处理缺失值（插值补全）
    # 如果某个 12 小时段完全没数据，使用线性插值补全，确保 TCN 训练序列不中断
    resampled = resampled.groupby('point_id').apply(
        lambda x: x.interpolate(method='linear').bfill().ffill()
    ).reset_index(drop=True)

    # 7. 生成并保存文件
    print(f"正在保存结果至: {output_file}...")
    resampled.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print("-" * 30)
    print("【处理完成】")
    print(f"输出特征数：{len(resampled.columns) - 2} (包含均值、最大值、标准差、斜率等)")
    print(f"压缩比例：约 24:1 (30min -> 12H)")
    print(f"前5行结果预览：")
    print(resampled.head())

if __name__ == "__main__":
    run_advanced_compression()