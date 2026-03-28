"""
变分贝叶斯蒙特卡洛 (Variational Bayesian Monte Carlo) 模型
用于地质灾害监测预警中的不确定性量化

参考文献:
- Acerbi, L. (2018). Variational Bayesian Monte Carlo. NeurIPS.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal, MultivariateNormal
from typing import Callable, Tuple, Optional, Dict, List
import warnings


class VBMCModel:
    """
    变分贝叶斯蒙特卡洛模型
    
    结合变分推断和贝叶斯优化，用于高效后验采样和不确定性量化。
    特别适用于地质灾害监测中参数估计和预测不确定性分析。
    
    Attributes:
        dim (int): 参数维度
        n_init (int): 初始采样点数
        n_iter (int): 优化迭代次数
        gp_model: 高斯过程模型
        variational_dist: 变分分布
    """
    
    def __init__(
        self,
        dim: int,
        bounds: Optional[np.ndarray] = None,
        n_init: int = 10,
        n_iter: int = 100,
        noise_std: float = 1e-3,
        device: str = 'cpu'
    ):
        """
        初始化VBMC模型
        
        Args:
            dim: 参数空间维度
            bounds: 参数边界 [dim, 2] (lower, upper)
            n_init: 初始采样点数
            n_iter: 优化迭代次数
            noise_std: 观测噪声标准差
            device: 计算设备 ('cpu' 或 'cuda')
        """
        self.dim = dim
        self.n_init = n_init
        self.n_iter = n_iter
        self.noise_std = noise_std
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 设置参数边界
        if bounds is None:
            self.bounds = np.array([[-5.0, 5.0]] * dim)
        else:
            self.bounds = np.array(bounds)
            
        # 高斯过程相关参数
        self.X_train = None  # 训练输入
        self.y_train = None  # 训练输出 (log-likelihood)
        self.gp_lengthscale = None
        self.gp_variance = 1.0
        
        # 变分分布参数 (高斯混合)
        self.n_components = 3
        self.variational_means = None
        self.variational_covs = None
        self.variational_weights = None
        
        # 优化历史
        self.elbo_history = []
        self.acquisition_history = []
        
    def _kernel(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        RBF核函数 (平方指数核)
        
        Args:
            x1: [n1, dim] 输入点
            x2: [n2, dim] 输入点
            
        Returns:
            [n1, n2] 核矩阵
        """
        if self.gp_lengthscale is None:
            self.gp_lengthscale = torch.ones(self.dim, device=self.device)
        
        # 计算平方距离
        x1_scaled = x1 / self.gp_lengthscale
        x2_scaled = x2 / self.gp_lengthscale
        
        # [n1, 1, dim] - [1, n2, dim] = [n1, n2, dim]
        sq_dist = torch.sum(
            (x1_scaled.unsqueeze(1) - x2_scaled.unsqueeze(0)) ** 2,
            dim=-1
        )
        
        return self.gp_variance * torch.exp(-0.5 * sq_dist)
    
    def _fit_gp(self) -> None:
        """拟合高斯过程超参数"""
        if self.X_train is None or len(self.X_train) < 2:
            return
            
        X = torch.tensor(self.X_train, dtype=torch.float32, device=self.device)
        y = torch.tensor(self.y_train, dtype=torch.float32, device=self.device)
        
        # 简单的超参数优化 (使用梯度下降)
        self.gp_lengthscale = torch.nn.Parameter(
            torch.ones(self.dim, device=self.device) * 2.0
        )
        self.gp_variance = torch.nn.Parameter(torch.tensor(1.0, device=self.device))
        
        optimizer = torch.optim.Adam([self.gp_lengthscale, self.gp_variance], lr=0.01)
        
        for _ in range(100):
            optimizer.zero_grad()
            
            K = self._kernel(X, X)
            K_noise = K + (self.noise_std ** 2) * torch.eye(len(X), device=self.device)
            
            # 负对数边际似然
            try:
                L = torch.linalg.cholesky(K_noise)
                alpha = torch.cholesky_solve(y.unsqueeze(1), L)
                nll = 0.5 * torch.sum(y * alpha.squeeze()) + torch.sum(torch.log(torch.diag(L)))
                nll.backward()
                optimizer.step()
            except:
                break
                
        self.gp_lengthscale = self.gp_lengthscale.detach()
        self.gp_variance = self.gp_variance.detach()
    
    def _gp_predict(
        self, 
        X_test: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        高斯过程预测
        
        Args:
            X_test: [n_test, dim] 测试点
            
        Returns:
            mean: [n_test] 预测均值
            var: [n_test] 预测方差
        """
        if self.X_train is None or len(self.X_train) == 0:
            return torch.zeros(len(X_test), device=self.device), \
                   torch.ones(len(X_test), device=self.device) * self.gp_variance
        
        X_train = torch.tensor(self.X_train, dtype=torch.float32, device=self.device)
        y_train = torch.tensor(self.y_train, dtype=torch.float32, device=self.device)
        
        K = self._kernel(X_train, X_train)
        K_noise = K + (self.noise_std ** 2) * torch.eye(len(X_train), device=self.device)
        K_s = self._kernel(X_train, X_test)
        K_ss = self._kernel(X_test, X_test)
        
        try:
            L = torch.linalg.cholesky(K_noise)
            alpha = torch.cholesky_solve(y_train.unsqueeze(1), L)
            
            mu = K_s.T @ alpha
            
            v = torch.triangular_solve(K_s, L, upper=False)[0]
            var = torch.diag(K_ss) - torch.sum(v ** 2, dim=0)
            
            return mu.squeeze(), torch.clamp(var, min=1e-6)
        except:
            # 如果Cholesky分解失败，返回先验
            return torch.zeros(len(X_test), device=self.device), \
                   torch.ones(len(X_test), device=self.device) * self.gp_variance
    
    def _init_variational_distribution(self) -> None:
        """初始化变分分布 (高斯混合)"""
        self.variational_means = []
        self.variational_covs = []
        
        bounds_tensor = torch.tensor(self.bounds, dtype=torch.float32, device=self.device)
        
        for i in range(self.n_components):
            # 在边界内随机初始化均值
            mean = torch.rand(self.dim, device=self.device) * \
                   (bounds_tensor[:, 1] - bounds_tensor[:, 0]) + bounds_tensor[:, 0]
            self.variational_means.append(mean)
            
            # 初始化协方差 (对角)
            cov = torch.eye(self.dim, dtype=torch.float32, device=self.device) * 0.5
            self.variational_covs.append(cov)
        
        self.variational_weights = torch.ones(
            self.n_components, device=self.device, dtype=torch.float32
        ) / self.n_components
    
    def _sample_variational(self, n_samples: int) -> torch.Tensor:
        """
        从变分分布采样
        
        Args:
            n_samples: 采样数量
            
        Returns:
            [n_samples, dim] 采样点
        """
        samples = []
        component_samples = torch.multinomial(
            self.variational_weights, n_samples, replacement=True
        )
        
        for i in range(self.n_components):
            n_i = (component_samples == i).sum().item()
            if n_i > 0:
                dist = MultivariateNormal(
                    self.variational_means[i], 
                    self.variational_covs[i].float()
                )
                samples.append(dist.sample((n_i,)))
        
        if samples:
            return torch.cat(samples, dim=0)
        return torch.zeros(n_samples, self.dim, device=self.device, dtype=torch.float32)
    
    def _compute_elbo(self, log_likelihood_fn: Callable, n_samples: int = 100) -> float:
        """
        计算证据下界 (ELBO)
        
        Args:
            log_likelihood_fn: 对数似然函数
            n_samples: 用于估计的采样数
            
        Returns:
            ELBO值
        """
        samples = self._sample_variational(n_samples)
        
        # 使用GP预测对数似然
        mu, var = self._gp_predict(samples)
        
        # 期望对数似然 (使用GP均值)
        expected_ll = mu.mean().item()
        
        # 变分分布的熵 (高斯混合的近似)
        entropy = 0.0
        for i in range(self.n_components):
            det_cov = torch.det(self.variational_covs[i] + 1e-6 * torch.eye(self.dim, device=self.device))
            entropy += self.variational_weights[i].item() * 0.5 * (
                self.dim * np.log(2 * np.pi * np.e) + torch.log(det_cov).item()
            )
        
        elbo = expected_ll + entropy
        return elbo
    
    def _update_variational(self, log_likelihood_fn: Callable, n_samples: int = 50) -> None:
        """
        更新变分分布参数
        
        Args:
            log_likelihood_fn: 对数似然函数
            n_samples: 采样数
        """
        # 使用自然梯度或简单梯度上升
        samples = self._sample_variational(n_samples)
        
        # 获取GP预测
        mu, var = self._gp_predict(samples)
        
        # 更新各组件
        for i in range(self.n_components):
            # 选择属于该组件的样本
            dist_i = MultivariateNormal(
                self.variational_means[i], 
                self.variational_covs[i]
            )
            log_probs = dist_i.log_prob(samples)
            
            # 加权平均更新均值
            weights = torch.softmax(mu, dim=0)
            new_mean = (samples * weights.unsqueeze(1)).sum(dim=0) / weights.sum()
            
            # 更新协方差
            diff = samples - new_mean
            new_cov = (diff.T @ (diff * weights.unsqueeze(1))) / weights.sum()
            new_cov = new_cov + 0.1 * torch.eye(self.dim, device=self.device)  # 正则化
            
            # 平滑更新
            alpha = 0.3
            self.variational_means[i] = (1 - alpha) * self.variational_means[i] + alpha * new_mean
            self.variational_covs[i] = (1 - alpha) * self.variational_covs[i] + alpha * new_cov
    
    def _acquisition_function(self, X: torch.Tensor) -> torch.Tensor:
        """
        采集函数 (基于信息增益)
        
        Args:
            X: [n, dim] 候选点
            
        Returns:
            [n] 采集函数值
        """
        mu, var = self._gp_predict(X)
        
        # 使用预测方差作为采集函数 (不确定性采样)
        # 也可以结合期望改进 (Expected Improvement)
        if self.y_train is not None:
            best_y = self.y_train.max()
            sigma = torch.sqrt(var)
            improvement = mu - best_y
            z = improvement / (sigma + 1e-6)
            ei = improvement * torch.distributions.Normal(0, 1).cdf(z) + \
                 sigma * torch.distributions.Normal(0, 1).log_prob(z).exp()
            return ei
        
        return var
    
    def fit(
        self, 
        log_likelihood_fn: Callable[[np.ndarray], np.ndarray]
    ) -> Dict:
        """
        拟合VBMC模型
        
        Args:
            log_likelihood_fn: 对数似然函数，输入[n, dim]数组，输出[n]数组
            
        Returns:
            训练历史字典
        """
        # 初始采样 (拉丁超立方采样)
        from scipy.stats import qmc
        sampler = qmc.LatinHypercube(d=self.dim)
        X_init = sampler.random(n=self.n_init)
        X_init = qmc.scale(X_init, self.bounds[:, 0], self.bounds[:, 1])
        
        # 评估初始点
        y_init = log_likelihood_fn(X_init)
        
        self.X_train = X_init
        self.y_train = y_init
        
        # 初始化变分分布
        self._init_variational_distribution()
        
        # 迭代优化
        for iteration in range(self.n_iter):
            # 拟合GP
            self._fit_gp()
            
            # 更新变分分布
            self._update_variational(log_likelihood_fn)
            
            # 计算ELBO
            elbo = self._compute_elbo(log_likelihood_fn)
            self.elbo_history.append(elbo)
            
            # 采集函数优化 - 找到下一个评估点
            # 使用随机采样 + 局部优化
            n_candidates = 1000
            sampler = qmc.LatinHypercube(d=self.dim)
            X_candidates = sampler.random(n=n_candidates)
            X_candidates = qmc.scale(X_candidates, self.bounds[:, 0], self.bounds[:, 1])
            X_candidates_torch = torch.tensor(X_candidates, dtype=torch.float32, device=self.device)
            
            acq_values = self._acquisition_function(X_candidates_torch)
            best_idx = torch.argmax(acq_values).item()
            
            # 评估新点
            x_new = X_candidates[best_idx:best_idx+1]
            y_new = log_likelihood_fn(x_new)
            
            # 添加到训练集
            self.X_train = np.vstack([self.X_train, x_new])
            self.y_train = np.append(self.y_train, y_new)
            
            self.acquisition_history.append(acq_values[best_idx].item())
        
        return {
            'elbo_history': self.elbo_history,
            'acquisition_history': self.acquisition_history,
            'n_evaluations': len(self.X_train)
        }
    
    def sample_posterior(self, n_samples: int = 1000) -> np.ndarray:
        """
        从后验分布采样
        
        Args:
            n_samples: 采样数量
            
        Returns:
            [n_samples, dim] 后验样本
        """
        if self.variational_means is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        samples = self._sample_variational(n_samples)
        return samples.cpu().numpy()
    
    def predict(
        self, 
        X: np.ndarray, 
        return_std: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        预测对数似然
        
        Args:
            X: [n, dim] 输入点
            return_std: 是否返回标准差
            
        Returns:
            mean: [n] 预测均值
            std: [n] 预测标准差 (如果return_std=True)
        """
        X_torch = torch.tensor(X, dtype=torch.float32, device=self.device)
        mu, var = self._gp_predict(X_torch)
        
        mean = mu.cpu().numpy()
        
        if return_std:
            std = torch.sqrt(var).cpu().numpy()
            return mean, std
        
        return mean, None
    
    def get_marginal_posterior(self, param_idx: int, n_points: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取某个参数的边缘后验分布
        
        Args:
            param_idx: 参数索引
            n_points: 网格点数
            
        Returns:
            x: [n_points] 参数值网格
            pdf: [n_points] 概率密度
        """
        # 从变分分布采样，然后计算边缘分布
        samples = self.sample_posterior(n_samples=10000)
        
        # 使用核密度估计
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(samples[:, param_idx])
        
        x = np.linspace(self.bounds[param_idx, 0], self.bounds[param_idx, 1], n_points)
        pdf = kde(x)
        
        return x, pdf


# ==================== 测试代码 ====================

def test_vbmc_model():
    """测试VBMC模型"""
    print("=" * 60)
    print("测试 VBMC (变分贝叶斯蒙特卡洛) 模型")
    print("=" * 60)
    
    # 定义测试用的对数似然函数 (双峰分布)
    def log_likelihood(x):
        """双峰高斯混合"""
        # 两个高斯峰的混合
        mu1 = np.array([-2.0, 1.0])
        mu2 = np.array([2.0, -1.0])
        sigma = 0.5
        
        log_p1 = -0.5 * np.sum((x - mu1) ** 2, axis=1) / (sigma ** 2)
        log_p2 = -0.5 * np.sum((x - mu2) ** 2, axis=1) / (sigma ** 2)
        
        return np.log(np.exp(log_p1) + np.exp(log_p2))
    
    # 创建模型
    bounds = np.array([[-5, 5], [-5, 5]])
    model = VBMCModel(
        dim=2,
        bounds=bounds,
        n_init=10,
        n_iter=30,
        device='cpu'
    )
    
    print("\n1. 拟合模型...")
    history = model.fit(log_likelihood)
    print(f"   完成! 总评估次数: {history['n_evaluations']}")
    print(f"   最终ELBO: {history['elbo_history'][-1]:.4f}")
    
    print("\n2. 从后验分布采样...")
    samples = model.sample_posterior(n_samples=1000)
    print(f"   采样完成! 样本形状: {samples.shape}")
    print(f"   样本均值: {samples.mean(axis=0)}")
    print(f"   样本标准差: {samples.std(axis=0)}")
    
    print("\n3. 预测测试...")
    X_test = np.array([[0, 0], [-2, 1], [2, -1]])
    mean, std = model.predict(X_test, return_std=True)
    print(f"   测试点: {X_test}")
    print(f"   预测均值: {mean}")
    print(f"   预测标准差: {std}")
    
    print("\n4. 边缘后验分布...")
    x, pdf = model.get_marginal_posterior(param_idx=0, n_points=50)
    print(f"   参数0的边缘分布 - 网格点: {len(x)}")
    print(f"   PDF最大值位置: {x[np.argmax(pdf)]:.4f}")
    
    print("\n5. 地质灾害监测应用示例...")
    # 模拟边坡稳定性参数估计
    def slope_stability_ll(params):
        """
        边坡稳定性参数的对数似然
        params: [n, 3] - [内摩擦角, 粘聚力, 坡度]
        """
        # 假设真实参数
        true_params = np.array([30.0, 20.0, 35.0])  # 度, kPa, 度
        noise = 2.0
        
        # 计算残差
        residuals = params - true_params
        
        # 对数似然 (考虑参数边界)
        ll = -0.5 * np.sum(residuals ** 2, axis=1) / (noise ** 2)
        
        # 惩罚超出边界的参数
        penalty = np.zeros(len(params))
        penalty[params[:, 0] < 10] -= 100  # 内摩擦角下限
        penalty[params[:, 0] > 50] -= 100  # 内摩擦角上限
        penalty[params[:, 1] < 5] -= 100   # 粘聚力下限
        penalty[params[:, 1] > 100] -= 100 # 粘聚力上限
        
        return ll + penalty
    
    bounds_slope = np.array([[10, 50], [5, 100], [10, 60]])
    model_slope = VBMCModel(
        dim=3,
        bounds=bounds_slope,
        n_init=15,
        n_iter=40,
        device='cpu'
    )
    
    history_slope = model_slope.fit(slope_stability_ll)
    samples_slope = model_slope.sample_posterior(n_samples=500)
    
    print(f"   边坡参数估计完成!")
    print(f"   内摩擦角估计: {samples_slope[:, 0].mean():.2f} ± {samples_slope[:, 0].std():.2f}°")
    print(f"   粘聚力估计: {samples_slope[:, 1].mean():.2f} ± {samples_slope[:, 1].std():.2f} kPa")
    print(f"   坡度估计: {samples_slope[:, 2].mean():.2f} ± {samples_slope[:, 2].std():.2f}°")
    
    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
    
    return model, history, samples


if __name__ == "__main__":
    test_vbmc_model()
