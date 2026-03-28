import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
import joblib # 用于保存缩放器

# --- 1. 定义高级 TCN 架构 ---
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size
    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.utils.weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU(); self.dropout1 = nn.Dropout(dropout)
        self.conv2 = nn.utils.weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU(); self.dropout2 = nn.Dropout(dropout)
        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1, self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TCNForecaster(nn.Module):
    def __init__(self, input_size, output_size, num_channels=[32, 64, 128], kernel_size=3, dropout=0.1, horizon=60):
        super(TCNForecaster, self).__init__()
        layers = []
        for i in range(len(num_channels)):
            dilation_size = 2 ** i
            in_c = input_size if i == 0 else num_channels[i-1]
            layers += [TemporalBlock(in_c, num_channels[i], kernel_size, 1, dilation_size, (kernel_size-1)*dilation_size, dropout)]
        self.tcn = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], output_size * horizon)
        self.horizon = horizon; self.output_size = output_size
    def forward(self, x):
        y = self.tcn(x)
        out = self.linear(y[:, :, -1])
        return out.view(-1, self.horizon, self.output_size)

# --- 2. 数据准备函数 ---
def prepare_data(csv_path, history_len=120, forecast_len=60):
    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c not in ['point_id', 'timestamp']]
    
    # 标准化
    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    joblib.dump(scaler, 'tcn_scaler.pkl') # 保存缩放器，预测时要用

    X, Y = [], []
    # 按点位滑动窗口切分
    for pid in df['point_id'].unique():
        group = df[df['point_id'] == pid][feature_cols].values
        for i in range(len(group) - history_len - forecast_len + 1):
            X.append(group[i : i + history_len].T) # TCN 输入格式: [features, seq]
            Y.append(group[i + history_len : i + history_len + forecast_len])
    
    return torch.FloatTensor(np.array(X)), torch.FloatTensor(np.array(Y)), len(feature_cols)

# --- 3. 训练主程序 ---
def train():
    print("开始加载数据并准备训练集...")
    X, Y, input_dim = prepare_data('data_12h_advanced.csv')
    dataset = TensorDataset(X, Y)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = TCNForecaster(input_size=input_dim, output_size=input_dim, horizon=60)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    print(f"模型开始训练 (输入维度: {input_dim}, 预测步长: 60)...")
    model.train()
    for epoch in range(50): # 建议实际训练时增加轮数
        total_loss = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/50], Loss: {total_loss/len(loader):.6f}")

    torch.save(model.state_dict(), 'tcn_model_30d.pth')
    print("训练完成！模型已保存为 tcn_model_30d.pth")

if __name__ == "__main__":
    train()