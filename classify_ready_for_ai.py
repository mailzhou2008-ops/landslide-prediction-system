import pandas as pd
import numpy as np

def run_final_classification(input_file='data_with_virtual.csv', output_file='data_ready_for_ai.csv'):
    print("--- 启动最终版风险判定 (仅针对虚拟点位) ---")
    
    # 1. 加载数据
    df = pd.read_csv(input_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(['point_id', 'timestamp'])

    # 2. 计算 12 小时滑动位移差 (24 个点)
    df['v_12h'] = df.groupby('point_id')['displacement'].diff(periods=24)

    def optimized_logic(row):
        # 核心原则 1：如果不是“待判定”，原样保留
        if row['risk_level'] != '待判定':
            return row['risk_level']
        
        v = row['v_12h']
        d = row['displacement']

        # 核心原则 2：处理前几个点位 (速率为 NaN 的基准期)
        if pd.isna(v):
            # 默认低风险，除非位移绝对值异常巨大
            if d > 2000: return "高风险"
            elif d > 1000: return "中风险"
            else: return "低风险"

        # 核心原则 3：正常时段的速率+位移判定
        if v > 5.0 or d > 2000:
            return "高风险"
        elif v > 1.0 or d > 1000:
            return "中风险"
        else:
            return "低风险"

    # 3. 执行判定
    df['risk_level'] = df.apply(optimized_logic, axis=1)
    
    # 4. 统计与保存
    print("\n全场 11 个点位（实测+虚拟）风险分布统计：")
    print(df['risk_level'].value_counts())
    
    # 删除临时变量并保存
    df.drop(columns=['v_12h']).to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n✅ 判定完成！已生成 AI 训练就绪文件: {output_file}")

if __name__ == "__main__":
    run_final_classification()