import torch
import pandas as pd
import numpy as np
import joblib
import os
from train_tcn import TCNForecaster # 确保模型类定义一致

def get_risk_level(displacement, slope):
    """
    风险判定逻辑：你可以根据实际工程经验修改这里的阈值
    """
    # 示例逻辑：如果斜率过大或总位移超标
    if slope > 0.8 or displacement > 2000:
        return "高风险"
    elif slope > 0.3 or displacement > 1200:
        return "中风险"
    else:
        return "低风险"

def run_batch_prediction(csv_path='data_12h_advanced.csv', model_path='tcn_model_30d.pth', scaler_path='tcn_scaler.pkl'):
    print("--- 启动全自动未来风险计算任务 ---")
    
    # 1. 加载模型与工具
    if not all(os.path.exists(f) for f in [model_path, scaler_path]):
        print("错误：模型文件或缩放器文件不存在，请先运行训练脚本。")
        return

    scaler = joblib.load(scaler_path)
    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c not in ['point_id', 'timestamp']]
    input_dim = len(feature_cols)
    
    model = TCNForecaster(input_size=input_dim, output_size=input_dim, horizon=60)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    all_future_risks = []

    # 2. 遍历所有点位进行预测
    point_ids = df['point_id'].unique()
    print(f"检测到点位数量: {len(point_ids)}，正在逐一推演未来30天风险...")

    for pid in point_ids:
        # 获取该点位最后 60 天的数据 (120个12H步长)
        point_data = df[df['point_id'] == pid].tail(120)
        if len(point_data) < 120:
            print(f"点位 {pid} 数据不足，已跳过。")
            continue
        
        # 准备预测输入
        input_data = scaler.transform(point_data[feature_cols])
        input_tensor = torch.FloatTensor(input_data.T).unsqueeze(0)

        # 预测未来 60 个步长 (30天)
        with torch.no_grad():
            pred_scaled = model(input_tensor).squeeze(0).numpy()
        
        # 还原物理数值
        pred_real = scaler.inverse_transform(pred_scaled)
        
        # 生成未来时间轴
        last_time = pd.to_datetime(point_data['timestamp'].iloc[-1])
        
        # 找到位移和斜率的索引 (根据 data_12h_advanced.csv 的列顺序)
        disp_idx = feature_cols.index('displacement_mean')
        slope_idx = feature_cols.index('displacement_slope')

        # 3. 判定每一时刻的风险等级
        for i in range(60):
            future_time = last_time + pd.Timedelta(hours=12 * (i + 1))
            d_val = pred_real[i, disp_idx]
            s_val = pred_real[i, slope_idx]
            
            risk = get_risk_level(d_val, s_val)
            
            all_future_risks.append({
                'point_id': pid,
                'predict_timestamp': future_time,
                'predicted_displacement': round(float(d_val), 2),
                'predicted_slope': round(float(s_val), 4),
                'risk_level': risk
            })

    # 4. 生成并保存最终结果表
    result_df = pd.DataFrame(all_future_risks)
    output_file = 'future_risk_predictions.csv'
    result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print("-" * 30)
    print(f"✅ 处理完成！未来风险数据已写入: {output_file}")
    print(f"系统现在可以读取该文件的 'risk_level' 字段进行页面展示。")

if __name__ == "__main__":
    run_batch_prediction()