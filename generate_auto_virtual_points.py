import pandas as pd
import numpy as np
import os

def run_auto_virtual_generation(input_file='data.csv', output_file='data_with_virtual.csv'):
    print(f"--- 启动算法：自动二级点位推演 (30min 尺度) ---")
    
    # 1. 读取原始数据
    if not os.path.exists(input_file):
        print(f"错误：未找到 {input_file}，请确保该文件在同一目录下。")
        return

    # 尝试读取数据
    df = pd.read_csv(input_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # 获取现有各点的平均位置作为锚点
    print("正在分析传感器空间布局...")
    points_coords = df.groupby('point_id')[['gnss_east', 'gnss_north']].mean().reset_index()
    coords_array = points_coords[['gnss_east', 'gnss_north']].values
    p_ids = points_coords['point_id'].values

    # 2. 算法自动决定二级点位置
    secondary_locs = []
    
    # 逻辑 A: 生成两两点之间的中点 (针对 4 个点，会生成 6 个中点)
    for i in range(len(coords_array)):
        for j in range(i + 1, len(coords_array)):
            p1, p2 = coords_array[i], coords_array[j]
            mid = (p1 + p2) / 2
            secondary_locs.append({
                'id': f"V_{p_ids[i]}_{p_ids[j]}", 
                'e': mid[0], 'n': mid[1]
            })

    # 逻辑 B: 生成几何重心
    centroid = coords_array.mean(axis=0)
    secondary_locs.append({'id': "V_Centroid", 'e': centroid[0], 'n': centroid[1]})

    print(f"算法已决定生成 {len(secondary_locs)} 个虚拟监测点以覆盖盲区。")

    # 3. 准备插值所需的列
    # 排除时间、ID和风险等级，只对物理数值进行插值
    val_cols = [
        'gnss_east', 'gnss_north', 'gnss_height', 
        'force', 'displacement', 
        'x_axis', 'y_axis', 'z_axis'
    ]
    
    # 确保列名匹配
    val_cols = [c for c in val_cols if c in df.columns]

    # 4. 逐时间步执行空间插值 (IDW 算法)
    timestamps = df['timestamp'].unique()
    all_new_data = []

    print("开始执行全量时间序列推演 (可能需要一点时间)...")

    # 为了提速，我们将原始数据按时间分组
    for ts in timestamps:
        current_batch = df[df['timestamp'] == ts]
        if current_batch.empty: continue
        
        for loc in secondary_locs:
            # 计算距离和权重
            dists = np.sqrt(np.sum((coords_array - [loc['e'], loc['n']])**2, axis=1))
            weights = 1.0 / (np.maximum(dists, 0.1)**2) # 反距离平方
            weights_norm = weights / weights.sum()

            # 生成新行
            new_row = {'timestamp': ts, 'point_id': loc['id']}
            
            # 对每个物理指标进行加权合成
            for col in val_cols:
                actual_vals = []
                for pid in p_ids:
                    v = current_batch[current_batch['point_id'] == pid][col]
                    actual_vals.append(v.values[0] if not v.empty else 0)
                
                new_row[col] = np.sum(np.array(actual_vals) * weights_norm)
            
            # 标记为二级点，方便系统识别
            new_row['risk_level'] = '待判定' # 稍后通过算法判定
            all_new_data.append(new_row)

    # 5. 合并并保存结果
    virtual_df = pd.DataFrame(all_new_data)
    final_df = pd.concat([df, virtual_df], ignore_index=True)
    final_df = final_df.sort_values(['timestamp', 'point_id'])
    
    final_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print("-" * 30)
    print(f"✅ 处理完成！")
    print(f"生成文件: {output_file}")
    print(f"原有实测点: {len(p_ids)} 个")
    print(f"新增虚拟点: {len(secondary_locs)} 个")
    print("-" * 30)

if __name__ == "__main__":
    run_auto_virtual_generation()