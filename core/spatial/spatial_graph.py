"""
空间图构建模块 (Spatial Graph)
用于地质灾害监测预警中的空间邻接矩阵构建

功能:
- 基于距离的邻接矩阵构建
- 基于地质相似性的邻接矩阵构建
- 基于地形连通性的邻接矩阵构建
- 多因素融合的邻接矩阵构建

参考文献:
- Kipf, T.N., & Welling, M. (2016). Semi-supervised classification with graph convolutional networks.
- Wu, Z., et al. (2019). Graph wavenet for deep spatial-temporal graph modeling.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Union
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.spatial import Delaunay
import warnings


class SpatialGraphBuilder:
    """
    空间图构建器
    
    构建监测点间的空间邻接矩阵
    """
    
    def __init__(
        self,
        distance_threshold: float = 100.0,  # 米
        k_nearest: int = 5,
        sigma: float = 50.0  # 高斯核参数
    ):
        """
        初始化空间图构建器
        
        Args:
            distance_threshold: 距离阈值，超过此距离不连接
            k_nearest: K近邻数量
            sigma: 高斯核宽度参数
        """
        self.distance_threshold = distance_threshold
        self.k_nearest = k_nearest
        self.sigma = sigma
        
        self.coordinates = None
        self.adj_matrix = None
    
    def build_from_coordinates(
        self,
        coordinates: np.ndarray,
        method: str = 'gaussian'
    ) -> np.ndarray:
        """
        基于坐标构建邻接矩阵
        
        Args:
            coordinates: 监测点坐标 [N, 2] 或 [N, 3] (x, y, z)
            method: 构建方法 ('gaussian', 'knn', 'threshold', 'delaunay')
            
        Returns:
            邻接矩阵 [N, N]
        """
        self.coordinates = np.array(coordinates)
        n_nodes = len(coordinates)
        
        # 计算距离矩阵
        dist_matrix = cdist(coordinates, coordinates, metric='euclidean')
        
        if method == 'gaussian':
            self.adj_matrix = self._build_gaussian_adjacency(dist_matrix)
        elif method == 'knn':
            self.adj_matrix = self._build_knn_adjacency(dist_matrix)
        elif method == 'threshold':
            self.adj_matrix = self._build_threshold_adjacency(dist_matrix)
        elif method == 'delaunay':
            self.adj_matrix = self._build_delaunay_adjacency(coordinates)
        else:
            raise ValueError(f"未知的构建方法: {method}")
        
        return self.adj_matrix
    
    def _build_gaussian_adjacency(self, dist_matrix: np.ndarray) -> np.ndarray:
        """
        基于高斯核构建邻接矩阵
        
        A[i,j] = exp(-dist[i,j]² / (2 * σ²))
        """
        adj = np.exp(-dist_matrix ** 2 / (2 * self.sigma ** 2))
        
        # 应用距离阈值
        adj[dist_matrix > self.distance_threshold] = 0
        
        # 移除自连接
        np.fill_diagonal(adj, 0)
        
        return adj
    
    def _build_knn_adjacency(self, dist_matrix: np.ndarray) -> np.ndarray:
        """
        基于K近邻构建邻接矩阵
        """
        n_nodes = len(dist_matrix)
        adj = np.zeros((n_nodes, n_nodes))
        
        for i in range(n_nodes):
            # 找到K个最近邻 (排除自己)
            dist_row = dist_matrix[i].copy()
            dist_row[i] = np.inf
            knn_indices = np.argsort(dist_row)[:self.k_nearest]
            
            # 使用高斯权重
            for j in knn_indices:
                if dist_matrix[i, j] <= self.distance_threshold:
                    adj[i, j] = np.exp(-dist_matrix[i, j] ** 2 / (2 * self.sigma ** 2))
        
        # 对称化 (确保无向图)
        adj = np.maximum(adj, adj.T)
        
        return adj
    
    def _build_threshold_adjacency(self, dist_matrix: np.ndarray) -> np.ndarray:
        """
        基于距离阈值构建邻接矩阵
        """
        adj = (dist_matrix <= self.distance_threshold).astype(float)
        
        # 移除自连接
        np.fill_diagonal(adj, 0)
        
        return adj
    
    def _build_delaunay_adjacency(self, coordinates: np.ndarray) -> np.ndarray:
        """
        基于Delaunay三角剖分构建邻接矩阵
        
        适用于2D坐标
        """
        n_nodes = len(coordinates)
        adj = np.zeros((n_nodes, n_nodes))
        
        if coordinates.shape[1] == 2:
            # 2D Delaunay三角剖分
            try:
                tri = Delaunay(coordinates[:, :2])
                
                # 从三角剖分构建邻接关系
                for simplex in tri.simplices:
                    for i in range(len(simplex)):
                        for j in range(i + 1, len(simplex)):
                            u, v = simplex[i], simplex[j]
                            dist = np.linalg.norm(coordinates[u] - coordinates[v])
                            if dist <= self.distance_threshold:
                                weight = np.exp(-dist ** 2 / (2 * self.sigma ** 2))
                                adj[u, v] = weight
                                adj[v, u] = weight
            except Exception as e:
                warnings.warn(f"Delaunay三角剖分失败: {e}，使用KNN替代")
                dist_matrix = cdist(coordinates, coordinates)
                return self._build_knn_adjacency(dist_matrix)
        else:
            # 3D情况下使用KNN
            dist_matrix = cdist(coordinates, coordinates)
            return self._build_knn_adjacency(dist_matrix)
        
        return adj
    
    def build_from_geological_similarity(
        self,
        coordinates: np.ndarray,
        geological_features: np.ndarray,
        coord_weight: float = 0.5,
        feature_weight: float = 0.5
    ) -> np.ndarray:
        """
        基于地质相似性构建邻接矩阵
        
        Args:
            coordinates: 监测点坐标 [N, 2] 或 [N, 3]
            geological_features: 地质特征 [N, F]
            coord_weight: 空间距离权重
            feature_weight: 地质特征权重
            
        Returns:
            邻接矩阵 [N, N]
        """
        self.coordinates = coordinates
        
        # 空间距离相似性
        dist_matrix = cdist(coordinates, coordinates)
        spatial_sim = np.exp(-dist_matrix ** 2 / (2 * self.sigma ** 2))
        spatial_sim[dist_matrix > self.distance_threshold] = 0
        
        # 地质特征相似性 (余弦相似度)
        feature_norm = geological_features / (np.linalg.norm(geological_features, axis=1, keepdims=True) + 1e-6)
        feature_sim = feature_norm @ feature_norm.T
        
        # 加权融合
        adj = coord_weight * spatial_sim + feature_weight * feature_sim
        
        # 应用距离阈值
        adj[dist_matrix > self.distance_threshold] = 0
        
        # 移除自连接
        np.fill_diagonal(adj, 0)
        
        self.adj_matrix = adj
        return adj
    
    def build_from_topography(
        self,
        coordinates: np.ndarray,
        elevations: np.ndarray,
        flow_direction: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        基于地形连通性构建邻接矩阵
        
        考虑水流方向、坡度等地形因素
        
        Args:
            coordinates: 监测点坐标 [N, 2]
            elevations: 高程 [N]
            flow_direction: 水流方向 (可选) [N, 2]
            
        Returns:
            邻接矩阵 [N, N]
        """
        n_nodes = len(coordinates)
        adj = np.zeros((n_nodes, n_nodes))
        
        # 计算距离矩阵
        dist_matrix = cdist(coordinates, coordinates)
        
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if dist_matrix[i, j] > self.distance_threshold:
                    continue
                
                # 基础权重 (距离)
                weight = np.exp(-dist_matrix[i, j] ** 2 / (2 * self.sigma ** 2))
                
                # 高程差惩罚 (高差越大，连接越弱)
                elev_diff = abs(elevations[i] - elevations[j])
                elev_penalty = np.exp(-elev_diff / 10.0)  # 假设10m为特征高差
                
                weight *= elev_penalty
                
                # 如果提供了水流方向，考虑水流连通性
                if flow_direction is not None:
                    # 计算两点间的方向向量
                    direction = coordinates[j] - coordinates[i]
                    direction = direction / (np.linalg.norm(direction) + 1e-6)
                    
                    # 检查是否与水流方向一致
                    flow_i = flow_direction[i] / (np.linalg.norm(flow_direction[i]) + 1e-6)
                    flow_j = flow_direction[j] / (np.linalg.norm(flow_direction[j]) + 1e-6)
                    
                    # 方向一致性
                    alignment = 0.5 * (np.dot(direction, flow_i) + np.dot(-direction, flow_j))
                    alignment = max(0, alignment)  # 只保留正相关
                    
                    weight *= (1 + alignment)  # 增强水流方向的连接
                
                adj[i, j] = weight
                adj[j, i] = weight
        
        self.adj_matrix = adj
        return adj
    
    def normalize(self, method: str = 'symmetric') -> np.ndarray:
        """
        归一化邻接矩阵
        
        Args:
            method: 归一化方法 ('symmetric', 'row', 'column')
            
        Returns:
            归一化后的邻接矩阵
        """
        if self.adj_matrix is None:
            raise ValueError("邻接矩阵尚未构建")
        
        adj = self.adj_matrix.copy()
        
        if method == 'symmetric':
            # 对称归一化: D^(-1/2) * A * D^(-1/2)
            degree = adj.sum(axis=1)
            degree_inv_sqrt = np.power(degree, -0.5)
            degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0
            D_inv_sqrt = np.diag(degree_inv_sqrt)
            adj_normalized = D_inv_sqrt @ adj @ D_inv_sqrt
            
        elif method == 'row':
            # 行归一化: D^(-1) * A
            degree = adj.sum(axis=1)
            degree_inv = np.power(degree, -1)
            degree_inv[np.isinf(degree_inv)] = 0
            D_inv = np.diag(degree_inv)
            adj_normalized = D_inv @ adj
            
        elif method == 'column':
            # 列归一化: A * D^(-1)
            degree = adj.sum(axis=0)
            degree_inv = np.power(degree, -1)
            degree_inv[np.isinf(degree_inv)] = 0
            D_inv = np.diag(degree_inv)
            adj_normalized = adj @ D_inv
            
        else:
            raise ValueError(f"未知的归一化方法: {method}")
        
        return adj_normalized
    
    def add_self_loops(self, weight: float = 1.0) -> np.ndarray:
        """
        添加自环
        
        Args:
            weight: 自环权重
            
        Returns:
            添加自环后的邻接矩阵
        """
        if self.adj_matrix is None:
            raise ValueError("邻接矩阵尚未构建")
        
        adj = self.adj_matrix.copy()
        np.fill_diagonal(adj, weight)
        
        return adj
    
    def get_graph_statistics(self) -> Dict:
        """
        获取图统计信息
        
        Returns:
            统计信息字典
        """
        if self.adj_matrix is None:
            raise ValueError("邻接矩阵尚未构建")
        
        adj = self.adj_matrix
        n_nodes = len(adj)
        
        # 边数 (无向图)
        n_edges = np.sum(adj > 0) / 2
        
        # 平均度数
        degrees = np.sum(adj > 0, axis=1)
        avg_degree = np.mean(degrees)
        max_degree = np.max(degrees)
        min_degree = np.min(degrees)
        
        # 图密度
        density = n_edges / (n_nodes * (n_nodes - 1) / 2)
        
        # 连通分量 (简化估计)
        connected = np.any(adj > 0, axis=1)
        n_isolated = np.sum(~connected)
        
        return {
            'n_nodes': n_nodes,
            'n_edges': int(n_edges),
            'avg_degree': avg_degree,
            'max_degree': int(max_degree),
            'min_degree': int(min_degree),
            'density': density,
            'n_isolated': int(n_isolated),
            'is_connected': n_isolated == 0
        }
    
    def visualize_graph(
        self,
        coordinates: Optional[np.ndarray] = None,
        save_path: Optional[str] = None
    ):
        """
        可视化图结构
        
        Args:
            coordinates: 节点坐标 (如果未在构建时提供)
            save_path: 保存路径
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            warnings.warn("matplotlib未安装，无法可视化")
            return
        
        if coordinates is None:
            coordinates = self.coordinates
        
        if coordinates is None or self.adj_matrix is None:
            raise ValueError("缺少坐标或邻接矩阵")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 绘制节点
        ax.scatter(coordinates[:, 0], coordinates[:, 1], 
                  s=100, c='blue', zorder=3, edgecolors='white', linewidths=2)
        
        # 绘制边
        n_nodes = len(coordinates)
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if self.adj_matrix[i, j] > 0:
                    ax.plot([coordinates[i, 0], coordinates[j, 0]],
                           [coordinates[i, 1], coordinates[j, 1]],
                           'gray', alpha=0.3, linewidth=self.adj_matrix[i, j] * 2)
        
        # 标注节点
        for i, (x, y) in enumerate(coordinates):
            ax.annotate(str(i), (x, y), xytext=(5, 5), textcoords='offset points',
                       fontsize=8, ha='left')
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('Spatial Graph of Monitoring Points')
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()


class MultiScaleSpatialGraph:
    """
    多尺度空间图
    
    构建不同尺度的空间邻接矩阵
    """
    
    def __init__(
        self,
        scales: List[float] = [50.0, 100.0, 200.0],
        sigma_ratios: List[float] = [0.5, 1.0, 2.0]
    ):
        """
        初始化多尺度空间图
        
        Args:
            scales: 距离阈值列表
            sigma_ratios: 高斯核宽度比例
        """
        self.scales = scales
        self.sigma_ratios = sigma_ratios
        self.graphs = []
    
    def build(self, coordinates: np.ndarray) -> List[np.ndarray]:
        """
        构建多尺度邻接矩阵
        
        Args:
            coordinates: 监测点坐标
            
        Returns:
            邻接矩阵列表
        """
        self.graphs = []
        
        for scale, sigma_ratio in zip(self.scales, self.sigma_ratios):
            builder = SpatialGraphBuilder(
                distance_threshold=scale,
                sigma=scale * sigma_ratio
            )
            adj = builder.build_from_coordinates(coordinates, method='gaussian')
            self.graphs.append(adj)
        
        return self.graphs
    
    def get_fused_adjacency(self, weights: Optional[List[float]] = None) -> np.ndarray:
        """
        融合多尺度邻接矩阵
        
        Args:
            weights: 各尺度权重
            
        Returns:
            融合后的邻接矩阵
        """
        if not self.graphs:
            raise ValueError("多尺度图尚未构建")
        
        if weights is None:
            weights = [1.0 / len(self.graphs)] * len(self.graphs)
        
        # 加权融合
        fused = np.zeros_like(self.graphs[0])
        for adj, w in zip(self.graphs, weights):
            fused += w * adj
        
        return fused


# ==================== 测试代码 ====================

def test_spatial_graph():
    """测试空间图构建"""
    print("=" * 60)
    print("测试 空间图构建模块")
    print("=" * 60)
    
    # 生成测试数据: 10个监测点
    np.random.seed(42)
    n_nodes = 10
    
    # 监测点坐标 (模拟边坡上的监测点)
    coordinates = np.array([
        [0, 0], [20, 5], [40, 10], [60, 15], [80, 20],
        [10, 30], [30, 35], [50, 40], [70, 45], [90, 50]
    ])
    
    print("\n1. 基于高斯核构建邻接矩阵")
    print("-" * 40)
    
    builder = SpatialGraphBuilder(distance_threshold=100.0, sigma=30.0)
    adj_gaussian = builder.build_from_coordinates(coordinates, method='gaussian')
    
    print(f"   节点数: {n_nodes}")
    print(f"   邻接矩阵形状: {adj_gaussian.shape}")
    print(f"   非零元素数: {np.sum(adj_gaussian > 0)}")
    print(f"   平均边权重: {adj_gaussian[adj_gaussian > 0].mean():.4f}")
    
    # 打印邻接矩阵
    print(f"   邻接矩阵 (前5x5):")
    print(adj_gaussian[:5, :5].round(3))
    
    print("\n2. 基于KNN构建邻接矩阵")
    print("-" * 40)
    
    builder_knn = SpatialGraphBuilder(distance_threshold=100.0, k_nearest=3)
    adj_knn = builder_knn.build_from_coordinates(coordinates, method='knn')
    
    print(f"   K值: 3")
    print(f"   非零元素数: {np.sum(adj_knn > 0)}")
    print(f"   平均度数: {np.sum(adj_knn > 0, axis=1).mean():.2f}")
    
    print("\n3. 基于Delaunay三角剖分构建邻接矩阵")
    print("-" * 40)
    
    adj_delaunay = builder.build_from_coordinates(coordinates, method='delaunay')
    
    print(f"   非零元素数: {np.sum(adj_delaunay > 0)}")
    stats = builder.get_graph_statistics()
    print(f"   图统计: 节点={stats['n_nodes']}, 边={stats['n_edges']}, "
          f"平均度数={stats['avg_degree']:.2f}")
    
    print("\n4. 基于地质相似性构建邻接矩阵")
    print("-" * 40)
    
    # 模拟地质特征 (岩性、风化程度、坡度等)
    geological_features = np.array([
        [1.0, 0.8, 0.3],  # 监测点1
        [1.0, 0.7, 0.4],  # 监测点2
        [0.9, 0.6, 0.5],  # 监测点3
        [0.8, 0.5, 0.6],  # 监测点4
        [0.7, 0.4, 0.7],  # 监测点5
        [0.6, 0.3, 0.8],  # 监测点6
        [0.5, 0.3, 0.8],  # 监测点7
        [0.4, 0.2, 0.9],  # 监测点8
        [0.3, 0.2, 0.9],  # 监测点9
        [0.2, 0.1, 1.0],  # 监测点10
    ])
    
    adj_geo = builder.build_from_geological_similarity(
        coordinates, geological_features,
        coord_weight=0.5, feature_weight=0.5
    )
    
    print(f"   地质特征维度: {geological_features.shape[1]}")
    print(f"   非零元素数: {np.sum(adj_geo > 0)}")
    print(f"   平均边权重: {adj_geo[adj_geo > 0].mean():.4f}")
    
    print("\n5. 基于地形连通性构建邻接矩阵")
    print("-" * 40)
    
    # 模拟高程
    elevations = np.array([100, 95, 90, 85, 80, 105, 100, 95, 90, 85])
    
    # 模拟水流方向
    flow_direction = np.array([
        [1, 0], [1, 0.2], [1, 0.3], [1, 0.4], [1, 0.5],
        [1, -0.2], [1, 0], [1, 0.1], [1, 0.2], [1, 0.3]
    ])
    
    adj_topo = builder.build_from_topography(
        coordinates, elevations, flow_direction
    )
    
    print(f"   高程范围: [{elevations.min()}, {elevations.max()}]")
    print(f"   非零元素数: {np.sum(adj_topo > 0)}")
    print(f"   平均边权重: {adj_topo[adj_topo > 0].mean():.4f}")
    
    print("\n6. 邻接矩阵归一化")
    print("-" * 40)
    
    adj_norm = builder.normalize(method='symmetric')
    print(f"   对称归一化后形状: {adj_norm.shape}")
    print(f"   行和范围: [{adj_norm.sum(axis=1).min():.3f}, {adj_norm.sum(axis=1).max():.3f}]")
    
    print("\n7. 多尺度空间图")
    print("-" * 40)
    
    multi_scale = MultiScaleSpatialGraph(
        scales=[50.0, 100.0, 200.0],
        sigma_ratios=[0.5, 1.0, 2.0]
    )
    graphs = multi_scale.build(coordinates)
    
    print(f"   尺度数量: {len(graphs)}")
    for i, (scale, adj) in enumerate(zip(multi_scale.scales, graphs)):
        print(f"   尺度 {i+1} (阈值={scale}m): 非零元素={np.sum(adj > 0)}")
    
    # 融合
    fused_adj = multi_scale.get_fused_adjacency(weights=[0.2, 0.5, 0.3])
    print(f"   融合后非零元素: {np.sum(fused_adj > 0)}")
    
    print("\n8. 图统计信息")
    print("-" * 40)
    
    stats = builder.get_graph_statistics()
    print(f"   节点数: {stats['n_nodes']}")
    print(f"   边数: {stats['n_edges']}")
    print(f"   平均度数: {stats['avg_degree']:.2f}")
    print(f"   最大度数: {stats['max_degree']}")
    print(f"   最小度数: {stats['min_degree']}")
    print(f"   图密度: {stats['density']:.4f}")
    print(f"   孤立节点数: {stats['n_isolated']}")
    print(f"   是否连通: {stats['is_connected']}")
    
    print("\n" + "=" * 60)
    print("空间图构建测试完成!")
    print("=" * 60)
    
    return builder, multi_scale


if __name__ == "__main__":
    test_spatial_graph()
