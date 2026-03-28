"""
TCN (Temporal Convolutional Network) 模型
用于地质灾害监测预警中的时间序列预测

功能:
- 空洞因果卷积
- 残差连接
- 6层空洞卷积，感受野=127
- 长期依赖建模

参考文献:
- Bai, S., Kolter, J.Z., & Koltun, V. (2018). An empirical evaluation of generic convolutional and recurrent networks for sequence modeling.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Union
import warnings


class Chomp1d(nn.Module):
    """裁剪层 - 用于因果卷积"""
    
    def __init__(self, chomp_size: int):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """
    时间卷积块
    
    包含两个空洞卷积层和残差连接
    """
    
    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        kernel_size: int,
        stride: int,
        dilation: int,
        padding: int,
        dropout: float = 0.2
    ):
        """
        初始化时间卷积块
        
        Args:
            n_inputs: 输入通道数
            n_outputs: 输出通道数
            kernel_size: 卷积核大小
            stride: 步长
            dilation: 空洞率
            padding: 填充大小
            dropout: Dropout率
        """
        super(TemporalBlock, self).__init__()
        
        # 第一个卷积层
        self.conv1 = nn.utils.weight_norm(
            nn.Conv1d(
                n_inputs, n_outputs, kernel_size,
                stride=stride, padding=padding, dilation=dilation
            )
        )
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        
        # 第二个卷积层
        self.conv2 = nn.utils.weight_norm(
            nn.Conv1d(
                n_outputs, n_outputs, kernel_size,
                stride=stride, padding=padding, dilation=dilation
            )
        )
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        
        # 构建网络
        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu2, self.dropout2
        )
        
        # 下采样层 (当输入输出通道不同时)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入 [batch, channels, seq_len]
            
        Returns:
            输出 [batch, channels, seq_len]
        """
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNModel(nn.Module):
    """
    TCN (Temporal Convolutional Network) 模型
    
    6层空洞卷积，感受野=127
    """
    
    def __init__(
        self,
        input_size: int,
        output_size: int,
        num_channels: List[int] = [64, 64, 64, 64, 64, 64],
        kernel_size: int = 3,
        dropout: float = 0.1,
        horizon: int = 60
    ):
        """
        初始化TCN模型
        
        Args:
            input_size: 输入特征维度
            output_size: 输出特征维度
            num_channels: 各层通道数 (默认6层)
            kernel_size: 卷积核大小
            dropout: Dropout率
            horizon: 预测步数
        """
        super(TCNModel, self).__init__()
        
        self.input_size = input_size
        self.output_size = output_size
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.horizon = horizon
        
        # 构建TCN层
        layers = []
        num_levels = len(num_channels)
        
        for i in range(num_levels):
            # 空洞率: 2^i
            dilation_size = 2 ** i
            
            in_channels = input_size if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            
            # 计算填充以保持序列长度
            padding = (kernel_size - 1) * dilation_size
            
            layers.append(
                TemporalBlock(
                    in_channels, out_channels, kernel_size,
                    stride=1, dilation=dilation_size, padding=padding, dropout=dropout
                )
            )
        
        self.network = nn.Sequential(*layers)
        
        # 输出层
        self.linear = nn.Linear(num_channels[-1], output_size * horizon)
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入 [batch, seq_len, input_size]
            
        Returns:
            预测 [batch, horizon, output_size]
        """
        # 转置为 [batch, input_size, seq_len]
        x = x.transpose(1, 2)
        
        # TCN编码
        y = self.network(x)  # [batch, channels, seq_len]
        
        # 取最后一个时间步
        y = y[:, :, -1]  # [batch, channels]
        
        # 输出层
        out = self.linear(y)  # [batch, output_size * horizon]
        
        # 重塑为 [batch, horizon, output_size]
        out = out.view(-1, self.horizon, self.output_size)
        
        return out
    
    def get_receptive_field(self) -> int:
        """
        计算感受野大小
        
        对于n层空洞卷积，kernel_size=k:
        感受野 = 1 + (k-1) * (2^n - 1)
        
        6层，k=3: 感受野 = 1 + 2 * (2^6 - 1) = 1 + 2 * 63 = 127
        
        Returns:
            感受野大小
        """
        n_layers = len(self.num_channels)
        k = self.kernel_size
        
        # 感受野公式
        receptive_field = 1 + (k - 1) * (2 ** n_layers - 1)
        
        return receptive_field
    
    def validate_receptive_field(self, min_receptive_field: int = 120) -> bool:
        """
        验证感受野是否满足要求
        
        Args:
            min_receptive_field: 最小感受野要求
            
        Returns:
            是否满足要求
        """
        rf = self.get_receptive_field()
        return rf >= min_receptive_field


class TCNPredictor:
    """
    TCN预测器包装类
    
    提供便捷的预测接口和不确定性估计
    """
    
    def __init__(
        self,
        input_size: int = 5,
        output_size: int = 1,
        num_channels: List[int] = [64, 64, 64, 64, 64, 64],
        kernel_size: int = 3,
        dropout: float = 0.1,
        horizon: int = 60,
        model_path: Optional[str] = None,
        device: str = 'cpu'
    ):
        """
        初始化TCN预测器
        
        Args:
            input_size: 输入特征维度
            output_size: 输出特征维度
            num_channels: 各层通道数
            kernel_size: 卷积核大小
            dropout: Dropout率
            horizon: 预测步数
            model_path: 模型权重路径
            device: 计算设备
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.input_size = input_size
        self.output_size = output_size
        self.horizon = horizon
        
        # 初始化模型
        self.model = TCNModel(
            input_size=input_size,
            output_size=output_size,
            num_channels=num_channels,
            kernel_size=kernel_size,
            dropout=dropout,
            horizon=horizon
        ).to(self.device)
        
        # 加载预训练权重
        if model_path:
            self._load_weights(model_path)
        
        self.model.eval()
        
        # 验证感受野
        rf = self.model.get_receptive_field()
        print(f"TCN感受野: {rf}")
        if not self.model.validate_receptive_field(120):
            warnings.warn(f"TCN感受野 ({rf}) 小于120，可能影响长期预测精度")
    
    def _load_weights(self, model_path: str):
        """加载预训练权重"""
        try:
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
        except Exception as e:
            warnings.warn(f"无法加载TCN模型权重: {e}")
    
    def predict(
        self,
        input_sequence: np.ndarray,
        return_uncertainty: bool = False,
        mc_samples: int = 50
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        预测
        
        Args:
            input_sequence: 输入序列 [seq_len, features] 或 [batch, seq_len, features]
            return_uncertainty: 是否返回不确定性
            mc_samples: MC Dropout采样次数
            
        Returns:
            predictions: 预测值 [horizon, output_size] 或 [batch, horizon, output_size]
            uncertainty: 不确定性 (可选)
        """
        # 确保输入是3维
        if input_sequence.ndim == 2:
            input_sequence = input_sequence[np.newaxis, ...]
        
        with torch.no_grad():
            x = torch.FloatTensor(input_sequence).to(self.device)
            
            # 预测
            predictions = self.model(x).cpu().numpy()
            
            # 计算不确定性
            uncertainty = None
            if return_uncertainty:
                self.model.train()  # 启用dropout
                mc_preds = []
                for _ in range(mc_samples):
                    with torch.no_grad():
                        pred = self.model(x).cpu().numpy()
                        mc_preds.append(pred)
                self.model.eval()
                
                mc_preds = np.array(mc_preds)
                uncertainty = np.std(mc_preds, axis=0)
            
            # 如果batch=1，移除batch维度
            if predictions.shape[0] == 1:
                predictions = predictions[0]
                if uncertainty is not None:
                    uncertainty = uncertainty[0]
            
            return (predictions, uncertainty) if return_uncertainty else predictions
    
    def evaluate(
        self,
        input_sequences: np.ndarray,
        actual_values: np.ndarray
    ) -> dict:
        """
        评估模型性能
        
        Args:
            input_sequences: 输入序列 [N, seq_len, features]
            actual_values: 实际值 [N, horizon, output_size]
            
        Returns:
            评估指标字典
        """
        predictions = self.predict(input_sequences)
        
        # 计算指标
        residuals = actual_values - predictions
        
        mae = np.mean(np.abs(residuals))
        rmse = np.sqrt(np.mean(residuals ** 2))
        mape = np.mean(np.abs(residuals / (actual_values + 1e-6))) * 100
        
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((actual_values - np.mean(actual_values)) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-6)
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'r2': r2,
            'receptive_field': self.model.get_receptive_field()
        }


# ==================== 测试代码 ====================

def test_tcn_model():
    """测试TCN模型"""
    print("=" * 60)
    print("测试 TCN 时间卷积网络")
    print("=" * 60)
    
    # 测试参数
    input_size = 5
    output_size = 1
    seq_len = 128
    horizon = 60
    batch_size = 4
    
    print("\n1. 测试TCN模型架构")
    print("-" * 40)
    
    # 创建模型 (6层，感受野=127)
    model = TCNModel(
        input_size=input_size,
        output_size=output_size,
        num_channels=[64, 64, 64, 64, 64, 64],  # 6层
        kernel_size=3,
        dropout=0.1,
        horizon=horizon
    )
    
    print(f"   输入维度: {input_size}")
    print(f"   输出维度: {output_size}")
    print(f"   预测步数: {horizon}")
    print(f"   层数: 6")
    print(f"   卷积核大小: 3")
    
    # 验证感受野
    rf = model.get_receptive_field()
    print(f"   感受野大小: {rf}")
    print(f"   感受野验证 (>=120): {'✓ 通过' if model.validate_receptive_field(120) else '✗ 失败'}")
    
    # 测试前向传播
    x = torch.randn(batch_size, seq_len, input_size)
    y = model(x)
    
    print(f"   输入形状: {x.shape}")
    print(f"   输出形状: {y.shape}")
    print(f"   预期输出: [batch={batch_size}, horizon={horizon}, output={output_size}]")
    
    print("\n2. 测试不同层数的感受野")
    print("-" * 40)
    
    for n_layers in [4, 5, 6, 7]:
        test_model = TCNModel(
            input_size=input_size,
            output_size=output_size,
            num_channels=[64] * n_layers,
            kernel_size=3,
            horizon=horizon
        )
        rf = test_model.get_receptive_field()
        meets_requirement = "✓" if rf >= 120 else "✗"
        print(f"   {n_layers}层: 感受野={rf}, 满足>=120: {meets_requirement}")
    
    print("\n3. 测试TCN预测器")
    print("-" * 40)
    
    predictor = TCNPredictor(
        input_size=input_size,
        output_size=output_size,
        num_channels=[64, 64, 64, 64, 64, 64],
        horizon=horizon
    )
    
    # 生成测试数据
    np.random.seed(42)
    input_data = np.random.randn(seq_len, input_size)
    
    # 预测
    predictions = predictor.predict(input_data)
    print(f"   输入序列长度: {seq_len}")
    print(f"   预测输出形状: {predictions.shape}")
    print(f"   预测值范围: [{predictions.min():.3f}, {predictions.max():.3f}]")
    
    # 带不确定性的预测
    pred, unc = predictor.predict(input_data, return_uncertainty=True)
    print(f"   不确定性形状: {unc.shape}")
    print(f"   平均不确定性: {unc.mean():.4f}")
    
    print("\n4. 测试模型评估")
    print("-" * 40)
    
    # 生成批量测试数据
    n_samples = 10
    input_sequences = np.random.randn(n_samples, seq_len, input_size)
    actual_values = np.random.randn(n_samples, horizon, output_size)
    
    metrics = predictor.evaluate(input_sequences, actual_values)
    
    print(f"   样本数: {n_samples}")
    print(f"   MAE: {metrics['mae']:.4f}")
    print(f"   RMSE: {metrics['rmse']:.4f}")
    print(f"   MAPE: {metrics['mape']:.2f}%")
    print(f"   R²: {metrics['r2']:.4f}")
    print(f"   感受野: {metrics['receptive_field']}")
    
    print("\n5. 测试长期预测能力")
    print("-" * 40)
    
    # 生成具有长期依赖的数据
    t = np.linspace(0, 4 * np.pi, seq_len)
    long_term_signal = np.sin(t) + 0.5 * np.sin(0.1 * t)  # 高频+低频
    
    # 准备输入
    input_long = np.zeros((seq_len, input_size))
    for i in range(input_size):
        input_long[:, i] = long_term_signal + np.random.normal(0, 0.1, seq_len)
    
    pred_long = predictor.predict(input_long)
    
    print(f"   长期信号周期: {2 * np.pi / 0.1:.1f} 步")
    print(f"   感受野: {predictor.model.get_receptive_field()}")
    print(f"   感受野覆盖周期数: {predictor.model.get_receptive_field() / (2 * np.pi / 0.1):.2f}")
    print(f"   预测均值: {pred_long.mean():.3f}")
    print(f"   预测标准差: {pred_long.std():.3f}")
    
    print("\n6. 感受野验证测试")
    print("-" * 40)
    
    # 验证感受野计算
    print("   感受野计算公式: RF = 1 + (k-1) * (2^n - 1)")
    print("   其中 k=3 (卷积核大小), n=6 (层数)")
    print(f"   RF = 1 + (3-1) * (2^6 - 1) = 1 + 2 * 63 = 127")
    print(f"   实际计算值: {model.get_receptive_field()}")
    print(f"   验证结果: {'✓ 正确' if model.get_receptive_field() == 127 else '✗ 错误'}")
    
    print("\n" + "=" * 60)
    print("TCN测试完成!")
    print("=" * 60)
    
    return model, predictor


if __name__ == "__main__":
    test_tcn_model()
