import torch
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os
from train_tcn import TCNForecaster 

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False

def run_inference(csv_path='data_12h_advanced.csv', model_path='tcn_model_30d.pth', scaler_path='tcn_scaler.pkl'):
    print("--- 状态检查 ---")
    
    # 1. 检查必要文件是否存在
    for f in [csv_path, model_path, scaler_path]:
        if not os.path.exists(f):
            print(f"错误：找不到必要文件 {f}")
            return
    
    # 2. 加载工具
    scaler = joblib.load(scaler_path)
    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c not in ['point_id', 'timestamp']]
    input_dim = len(feature_cols)
    
    # 3. 检查数据点位
    unique_ids = df['point_id'].unique()
    print(f"数据中包含的点位 ID 有: {unique_ids}")
    target_id = unique_ids[0] # 自动选取第一个可用的 ID，防止 ID 1 不存在
    print(f"正在分析点位: {target_id}")

    # 4. 加载并准备数据
    latest_data = df[df['point_id'] == target_id].tail(120)
    if len(latest_data) < 120:
        print(f"警告：点位 {target_id} 的数据不足 120 行，当前仅有 {len(latest_data)} 行。")
        # 如果数据太少，尝试全量读取
        latest_data = df[df['point_id'] == target_id]
        
    history_times = pd.to_datetime(latest_data['timestamp']).tolist()
    input_data = scaler.transform(latest_data[feature_cols])
    
    # 适配 TCN 输入格式 [batch, features, seq]
    # 如果数据不足 120，需要做填充处理
    if len(input_data) < 120:
        pad = np.zeros((120 - len(input_data), input_dim))
        input_data = np.vstack([pad, input_data])
        
    input_tensor = torch.FloatTensor(input_data.T).unsqueeze(0)

    # 5. 加载模型并预测
    model = TCNForecaster(input_size=input_dim, output_size=input_dim, horizon=60)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    print("正在进行未来 30 天趋势推演...")
    with torch.no_grad():
        prediction_scaled = model(input_tensor).squeeze(0).numpy()
    
    prediction_real = scaler.inverse_transform(prediction_scaled)
    
    # 6. 生成时间轴
    last_time = history_times[-1]
    future_times = [last_time + pd.Timedelta(hours=12*(i+1)) for i in range(60)]

    # --- 7. 绘图与展示 ---
    print("生成可视化图表中...")
    plt.figure(figsize=(12, 6))
    
    # 以位移均值为例
    disp_idx = feature_cols.index('displacement_mean')
    
    plt.plot(history_times, latest_data['displacement_mean'], 'b-', label='历史实测位移')
    plt.plot(future_times, prediction_real[:, disp_idx], 'r--', label='未来预测趋势')
    
    plt.title(f"点位 {target_id}：未来 30 天位移风险预测")
    plt.xlabel("时间")
    plt.ylabel("位移 (mm)")
    plt.legend()
    plt.grid(True, linestyle=':')
    
    # 保存图片
    plt.savefig('prediction_chart.png')
    print("✅ 成功：图表已保存为 prediction_chart.png")
    
    # 强制弹出窗口展示
    print("正在打开图形窗口，请查看...")
    plt.show() 

if __name__ == "__main__":
    run_inference()