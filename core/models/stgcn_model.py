"""
STGCN 时空图卷积网络 (Spatial-Temporal Graph Convolutional Network)
用于地质灾害监测预警中的时空一体化预测

功能:
- 空间图卷积: 捕获监测点间的空间相关性
- 时间卷积: 捕获时间序列特征
- 时空融合: 联合建模时空依赖关系

参考文献:
- Yu, B., Yin, H., & Zhu, Z. (2018). Spatio-temporal graph convolutional networks.
- Zhao, L., et al. (2019). T-GCN: A Temporal Graph Convolutional Network for traffic prediction.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Union
import warnings


class GraphConvolution(nn.Module):
    """
    图卷积层 (GCN Layer)
    
    基于谱图理论的图卷积操作
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        adj_matrix: np.ndarray,
        bias: bool = True
    ):
        """
        初始化图卷积层
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            adj_matrix: 邻接矩阵 [N, N]
            bias: 是否使用偏置
        """
        super(GraphConvolution, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # 归一化邻接矩阵
        self.register_buffer('adj_matrix', self._normalize_adj(torch.FloatTensor(adj_matrix)))
        
        # 可学习参数
        self.weight = nn.Parameter(torch.FloatTensor(in_channels, out_channels))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self._reset_parameters()
    
    def _normalize_adj(self, adj: torch.Tensor) -> torch.Tensor:
        """
        对称归一化邻接矩阵
        
        A_norm = D^(-1/2) * A * D^(-1/2)
        """
        # 添加自环
        adj = adj + torch.eye(adj.size(0), device=adj.device)
        
        # 计算度矩阵
        degree = adj.sum(dim=1)
        degree_inv_sqrt = torch.pow(degree, -0.5)
        degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.
        
        # 归一化
        D_inv_sqrt = torch.diag(degree_inv_sqrt)
        adj_normalized = D_inv_sqrt @ adj @ D_inv_sqrt
        
        return adj_normalized
    
    def _reset_parameters(self):
        """初始化参数"""
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征 [batch, N, in_channels]
            
        Returns:
            输出特征 [batch, N, out_channels]
        """
        # 图卷积: X' = A_norm * X * W
        support = torch.matmul(x, self.weight)  # [batch, N, out_channels]
        output = torch.matmul(self.adj_matrix, support)  # [batch, N, out_channels]
        
        if self.bias is not None:
            output = output + self.bias
        
        return output


class TemporalConvolution(nn.Module):
    """
    时间卷积层 (TCN Layer)
    
    使用空洞因果卷积捕获时间依赖
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1
    ):
        """
        初始化时间卷积层
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小
            dilation: 空洞率
            dropout: Dropout率
        """
        super(TemporalConvolution, self).__init__()
        
        self.kernel_size = kernel_size
        self.dilation = dilation
        
        # 空洞因果卷积
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(1, kernel_size),
            dilation=(1, dilation),
            padding=(0, (kernel_size - 1) * dilation)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入 [batch, channels, N, T]
            
        Returns:
            输出 [batch, channels, N, T]
        """
        # 因果卷积: 移除未来信息
        out = self.conv(x)
        out = out[:, :, :, :-(self.kernel_size - 1) * self.dilation]
        
        out = self.activation(out)
        out = self.dropout(out)
        
        return out


class STConvBlock(nn.Module):
    """
    时空卷积块 (ST-Conv Block)
    
    结合空间图卷积和时间卷积
    """
    
    def __init__(
        self,
        num_nodes: int,
        in_channels: int,
        out_channels: int,
        adj_matrix: np.ndarray,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1
    ):
        """
        初始化时空卷积块
        
        Args:
            num_nodes: 节点数量
            in_channels: 输入通道数
            out_channels: 输出通道数
            adj_matrix: 邻接矩阵
            kernel_size: 时间卷积核大小
            dilation: 空洞率
            dropout: Dropout率
        """
        super(STConvBlock, self).__init__()
        
        # 空间图卷积
        self.spatial_conv = GraphConvolution(
            in_channels, out_channels, adj_matrix
        )
        
        # 时间卷积
        self.temporal_conv = TemporalConvolution(
            out_channels, out_channels, kernel_size, dilation, dropout
        )
        
        # 批归一化
        self.batch_norm = nn.BatchNorm2d(out_channels)
        
        # 残差连接
        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) \
            if in_channels != out_channels else None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入 [batch, channels, N, T]
            
        Returns:
            输出 [batch, channels, N, T]
        """
        # 保存残差
        residual = x if self.residual_conv is None else self.residual_conv(x)
        
        # 空间卷积: [batch, C, N, T] -> [batch, T, N, C] -> [batch*T, N, C]
        batch, C, N, T = x.size()
        x_spatial = x.permute(0, 3, 2, 1).reshape(batch * T, N, C)
        
        # 应用图卷积
        x_spatial = self.spatial_conv(x_spatial)  # [batch*T, N, out_C]
        
        # 恢复形状: [batch*T, N, out_C] -> [batch, T, N, out_C] -> [batch, out_C, N, T]
        x_spatial = x_spatial.reshape(batch, T, N, -1).permute(0, 3, 2, 1)
        
        # 时间卷积
        x_temporal = self.temporal_conv(x_spatial)
        
        # 批归一化
        x_temporal = self.batch_norm(x_temporal)
        
        # 残差连接
        output = F.relu(x_temporal + residual)
        
        return output


class STGCNModel(nn.Module):
    """
    STGCN 时空图卷积网络
    
    用于地质灾害监测点的时空一体化预测
    """
    
    def __init__(
        self,
        num_nodes: int,
        in_channels: int,
        out_channels: int,
        adj_matrix: np.ndarray,
        hidden_channels: List[int] = [64, 64, 64],
        kernel_size: int = 3,
        dropout: float = 0.1,
        horizon: int = 12
    ):
        """
        初始化STGCN模型
        
        Args:
            num_nodes: 监测点数量
            in_channels: 输入特征维度
            out_channels: 输出特征维度
            adj_matrix: 空间邻接矩阵 [N, N]
            hidden_channels: 隐藏层通道数列表
            kernel_size: 时间卷积核大小
            dropout: Dropout率
            horizon: 预测步数
        """
        super(STGCNModel, self).__init__()
        
        self.num_nodes = num_nodes
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.horizon = horizon
        
        # 构建时空卷积块
        self.st_blocks = nn.ModuleList()
        
        # 第一层
        self.st_blocks.append(
            STConvBlock(
                num_nodes, in_channels, hidden_channels[0],
                adj_matrix, kernel_size, dilation=1, dropout=dropout
            )
        )
        
        # 中间层 (使用不同空洞率)
        for i in range(1, len(hidden_channels)):
            self.st_blocks.append(
                STConvBlock(
                    num_nodes, hidden_channels[i-1], hidden_channels[i],
                    adj_matrix, kernel_size, dilation=2**i, dropout=dropout
                )
            )
        
        # 输出层 - 使用全连接层
        self.fc = nn.Linear(hidden_channels[-1], out_channels * horizon)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """初始化参数"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入 [batch, in_channels, N, T]
            
        Returns:
            预测 [batch, horizon, N, out_channels]
        """
        # 应用时空卷积块
        out = x
        for block in self.st_blocks:
            out = block(out)
        
        # 输出层
        # out: [batch, channels, N, T]
        batch_size = out.size(0)
        out = out[:, :, :, -1]  # 取最后一个时间步 [batch, channels, N]
        out = out.permute(0, 2, 1)  # [batch, N, channels]
        
        # 全连接层映射到预测
        out = self.fc(out)  # [batch, N, out_channels * horizon]
        
        # 重塑为 [batch, N, horizon, out_channels]
        out = out.reshape(batch_size, self.num_nodes, self.horizon, self.out_channels)
        
        # 转置为 [batch, horizon, N, out_channels]
        out = out.permute(0, 2, 1, 3)
        
        return out


class STGCNPredictor:
    """
    STGCN预测器包装类
    
    提供便捷的预测接口
    """
    
    def __init__(
        self,
        num_nodes: int,
        in_channels: int,
        out_channels: int,
        adj_matrix: np.ndarray,
        model_path: Optional[str] = None,
        device: str = 'cpu'
    ):
        """
        初始化STGCN预测器
        
        Args:
            num_nodes: 监测点数量
            in_channels: 输入特征维度
            out_channels: 输出特征维度
            adj_matrix: 空间邻接矩阵
            model_path: 模型权重路径
            device: 计算设备
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.num_nodes = num_nodes
        self.in_channels = in_channels
        
        # 初始化模型
        self.model = STGCNModel(
            num_nodes=num_nodes,
            in_channels=in_channels,
            out_channels=out_channels,
            adj_matrix=adj_matrix,
            hidden_channels=[64, 64, 64],
            kernel_size=3,
            dropout=0.1,
            horizon=12
        ).to(self.device)
        
        # 加载预训练权重
        if model_path:
            self._load_weights(model_path)
        
        self.model.eval()
    
    def _load_weights(self, model_path: str):
        """加载预训练权重"""
        try:
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
        except Exception as e:
            warnings.warn(f"无法加载STGCN模型权重: {e}")
    
    def predict(
        self,
        input_data: np.ndarray,
        return_uncertainty: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        时空预测
        
        Args:
            input_data: 输入数据 [batch, T, N, in_channels] 或 [T, N, in_channels]
            return_uncertainty: 是否返回不确定性
            
        Returns:
            predictions: 预测值 [batch, horizon, N, out_channels]
            uncertainty: 不确定性 (可选)
        """
        # 确保输入是4维
        if input_data.ndim == 3:
            input_data = input_data[np.newaxis, ...]
        
        with torch.no_grad():
            # 转换输入格式 [batch, T, N, C] -> [batch, C, N, T]
            x = torch.FloatTensor(input_data).permute(0, 3, 2, 1).to(self.device)
            
            # 预测
            predictions = self.model(x).cpu().numpy()
            
            # 计算不确定性 (使用MC Dropout)
            uncertainty = None
            if return_uncertainty:
                self.model.train()
                mc_samples = []
                for _ in range(30):
                    with torch.no_grad():
                        mc_out = self.model(x)
                        mc_samples.append(mc_out.cpu().numpy())
                self.model.eval()
                uncertainty = np.std(mc_samples, axis=0)
            
            return (predictions, uncertainty) if return_uncertainty else predictions


# ==================== 测试代码 ====================

def test_stgcn_model():
    """测试STGCN模型"""
    print("=" * 60)
    print("测试 STGCN 时空图卷积网络")
    print("=" * 60)
    
    # 测试参数
    num_nodes = 10
    in_channels = 5
    out_channels = 1
    seq_len = 24
    horizon = 12
    batch_size = 4
    
    # 创建邻接矩阵 (模拟监测点间的空间关系)
    print("\n1. 创建空间邻接矩阵")
    print("-" * 40)
    
    adj_matrix = np.zeros((num_nodes, num_nodes))
    # 每个节点与相邻节点连接
    for i in range(num_nodes):
        if i > 0:
            adj_matrix[i, i-1] = 1.0
        if i < num_nodes - 1:
            adj_matrix[i, i+1] = 1.0
        # 添加一些长距离连接
        if i < num_nodes - 3:
            adj_matrix[i, i+3] = 0.5
    
    print(f"   节点数: {num_nodes}")
    print(f"   边数: {np.sum(adj_matrix > 0)}")
    print(f"   邻接矩阵形状: {adj_matrix.shape}")
    
    # 测试图卷积层
    print("\n2. 测试图卷积层")
    print("-" * 40)
    
    gcn = GraphConvolution(in_channels, 32, adj_matrix)
    x = torch.randn(batch_size, num_nodes, in_channels)
    out_gcn = gcn(x)
    print(f"   输入形状: {x.shape}")
    print(f"   输出形状: {out_gcn.shape}")
    
    # 测试时间卷积层
    print("\n3. 测试时间卷积层")
    print("-" * 40)
    
    tcn = TemporalConvolution(32, 32, kernel_size=3, dilation=2)
    x_tcn = torch.randn(batch_size, 32, num_nodes, seq_len)
    out_tcn = tcn(x_tcn)
    print(f"   输入形状: {x_tcn.shape}")
    print(f"   输出形状: {out_tcn.shape}")
    
    # 测试时空卷积块
    print("\n4. 测试时空卷积块")
    print("-" * 40)
    
    st_block = STConvBlock(
        num_nodes, in_channels, 32, adj_matrix, kernel_size=3, dilation=1
    )
    x_st = torch.randn(batch_size, in_channels, num_nodes, seq_len)
    out_st = st_block(x_st)
    print(f"   输入形状: {x_st.shape}")
    print(f"   输出形状: {out_st.shape}")
    
    # 测试完整STGCN模型
    print("\n5. 测试完整STGCN模型")
    print("-" * 40)
    
    model = STGCNModel(
        num_nodes=num_nodes,
        in_channels=in_channels,
        out_channels=out_channels,
        adj_matrix=adj_matrix,
        hidden_channels=[32, 32, 32],
        kernel_size=3,
        dropout=0.1,
        horizon=horizon
    )
    
    x_model = torch.randn(batch_size, in_channels, num_nodes, seq_len)
    out_model = model(x_model)
    print(f"   输入形状: {x_model.shape}")
    print(f"   输出形状: {out_model.shape}")
    print(f"   预期输出: [batch={batch_size}, horizon={horizon}, N={num_nodes}, out={out_channels}]")
    
    # 测试预测器
    print("\n6. 测试STGCN预测器")
    print("-" * 40)
    
    predictor = STGCNPredictor(
        num_nodes=num_nodes,
        in_channels=in_channels,
        out_channels=out_channels,
        adj_matrix=adj_matrix
    )
    
    # 模拟输入数据
    input_data = np.random.randn(batch_size, seq_len, num_nodes, in_channels)
    predictions = predictor.predict(input_data)
    print(f"   输入数据形状: {input_data.shape}")
    print(f"   预测输出形状: {predictions.shape}")
    print(f"   预测值范围: [{predictions.min():.3f}, {predictions.max():.3f}]")
    
    # 测试不确定性估计
    print("\n7. 测试不确定性估计")
    print("-" * 40)
    
    pred, unc = predictor.predict(input_data, return_uncertainty=True)
    print(f"   预测形状: {pred.shape}")
    print(f"   不确定性形状: {unc.shape}")
    print(f"   平均不确定性: {unc.mean():.4f}")
    
    # 测试地质监测场景
    print("\n8. 地质监测场景测试")
    print("-" * 40)
    
    # 模拟10个监测点的位移数据
    np.random.seed(42)
    
    # 生成具有空间相关性的数据
    base_trend = np.linspace(0, 10, seq_len)
    monitoring_data = np.zeros((1, seq_len, num_nodes, in_channels))
    
    for i in range(num_nodes):
        # 相邻监测点具有相似的趋势
        local_trend = base_trend + np.random.normal(0, 0.5, seq_len)
        for c in range(in_channels):
            monitoring_data[0, :, i, c] = local_trend + np.random.normal(0, 0.3, seq_len)
    
    predictions = predictor.predict(monitoring_data)
    
    print(f"   监测点数量: {num_nodes}")
    print(f"   历史时间步: {seq_len}")
    print(f"   预测时间步: {horizon}")
    print(f"   预测均值: {predictions.mean():.3f}")
    print(f"   各监测点预测均值:")
    for i in range(min(5, num_nodes)):
        print(f"     监测点{i+1}: {predictions[0, :, i, 0].mean():.3f}")
    
    print("\n" + "=" * 60)
    print("STGCN测试完成!")
    print("=" * 60)
    
    return model, predictor


if __name__ == "__main__":
    test_stgcn_model()
