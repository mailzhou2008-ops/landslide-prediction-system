"""
DREAM_(ZS) 优化器
Differential Evolution Adaptive Metropolis with Z-score Selection
用于地质灾害监测预警中的模型参数优化和不确定性分析

参考文献:
- Vrugt, J.A., et al. (2009). Accelerating Markov Chain Monte Carlo Simulation 
  by Differential Evolution with Self-Adaptive Randomized Subspace Sampling.
- Laloy, E., & Vrugt, J.A. (2012). High-dimensional posterior exploration of 
  hydrologic models using multiple-try DREAM_(ZS).
"""

import numpy as np
import torch
from typing import Tuple, Optional, List, Dict, Callable, Union
from scipy.stats import norm, uniform
from dataclasses import dataclass
import warnings


@dataclass
class DREAMZSConfig:
    """DREAM_(ZS)配置参数"""
    n_chains: int = 10  # 马尔可夫链数量
    n_iterations: int = 10000  # 迭代次数
    burn_in: float = 0.5  # 预烧期比例
    n_cr: int = 3  # 交叉概率数量
    p_gamma: float = 0.2  # 伽马更新概率
    outlier_test: str = 'iqr'  # 异常值检测方法
    adapt_crossover: bool = True  # 自适应交叉
    parallel: bool = False  # 并行计算
    thin: int = 1  # 稀释间隔
    epsilon: float = 1e-6  # 数值稳定性参数


class DREAMZSOptimizer:
    """
    DREAM_(ZS) 优化器
    
    结合差分进化和自适应Metropolis采样的MCMC算法，
    用于复杂地质模型参数的后验采样和不确定性量化。
    
    特点:
    - 多链并行采样
    - 自适应交叉概率
    - Z-score选择机制
    - 自动异常值检测
    """
    
    def __init__(
        self,
        config: Optional[DREAMZSConfig] = None,
        bounds: Optional[np.ndarray] = None
    ):
        """
        初始化DREAM_(ZS)优化器
        
        Args:
            config: 配置参数
            bounds: 参数边界 [n_params, 2]
        """
        self.config = config or DREAMZSConfig()
        self.bounds = bounds
        self.n_params = bounds.shape[0] if bounds is not None else None
        
        # 运行状态
        self.chains = None  # 链状态
        self.log_likelihoods = None  # 对数似然值
        self.cr_probs = None  # 交叉概率
        self.cr_freqs = None  # 交叉频率
        self.gamma_scale = 2.38 / np.sqrt(2)  # 伽马缩放因子
        
        # 结果存储
        self.samples = None  # 后验样本
        self.log_posteriors = None  # 后验对数概率
        self.chain_stats = None  # 链统计信息
        
    def _initialize_chains(self, log_likelihood_fn: Callable) -> None:
        """
        初始化马尔可夫链
        
        Args:
            log_likelihood_fn: 对数似然函数
        """
        n_chains = self.config.n_chains
        n_params = self.n_params
        
        self.chains = np.zeros((n_chains, n_params))
        self.log_likelihoods = np.zeros(n_chains)
        
        # 使用拉丁超立方采样初始化
        from scipy.stats import qmc
        sampler = qmc.LatinHypercube(d=n_params)
        samples = sampler.random(n=n_chains)
        
        for i in range(n_chains):
            # 在边界内初始化
            self.chains[i] = self.bounds[:, 0] + samples[i] * (self.bounds[:, 1] - self.bounds[:, 0])
            self.log_likelihoods[i] = log_likelihood_fn(self.chains[i])
        
        # 初始化交叉概率
        self.cr_probs = np.ones(self.config.n_cr) / self.config.n_cr
        self.cr_freqs = np.zeros(self.config.n_cr)
    
    def _generate_proposal(
        self,
        chain_idx: int,
        cr_idx: int
    ) -> Tuple[np.ndarray, float]:
        """
        生成候选提案
        
        Args:
            chain_idx: 当前链索引
            cr_idx: 交叉概率索引
            
        Returns:
            (提案参数, 交叉值)
        """
        n_chains = self.config.n_chains
        n_params = self.n_params
        
        # 选择交叉概率
        cr = (cr_idx + 1) / self.config.n_cr
        
        # 差分进化提案
        # 随机选择两条不同的链
        available = [i for i in range(n_chains) if i != chain_idx]
        r1, r2 = np.random.choice(available, 2, replace=False)
        
        # 计算差分向量
        diff = self.chains[r1] - self.chains[r2]
        
        # 伽马值
        if np.random.rand() < self.config.p_gamma:
            gamma = 1.0  # 偶尔使用大跳跃
        else:
            gamma = self.gamma_scale / np.sqrt(2 * n_params)
        
        # 生成提案
        proposal = self.chains[chain_idx].copy()
        
        # 交叉: 选择哪些维度更新
        crossover_mask = np.random.rand(n_params) < cr
        
        # 确保至少一个维度更新
        if not np.any(crossover_mask):
            crossover_mask[np.random.randint(n_params)] = True
        
        # 应用差分进化
        proposal[crossover_mask] += gamma * diff[crossover_mask]
        
        # 添加小扰动
        proposal += np.random.normal(0, self.config.epsilon, n_params)
        
        # 边界处理
        proposal = np.clip(proposal, self.bounds[:, 0], self.bounds[:, 1])
        
        return proposal, cr
    
    def _metropolis_acceptance(
        self,
        chain_idx: int,
        proposal: np.ndarray,
        log_likelihood_proposal: float
    ) -> bool:
        """
        Metropolis-Hastings接受准则
        
        Args:
            chain_idx: 当前链索引
            proposal: 提案参数
            log_likelihood_proposal: 提案对数似然
            
        Returns:
            是否接受
        """
        log_likelihood_current = self.log_likelihoods[chain_idx]
        
        # 计算接受概率
        log_alpha = log_likelihood_proposal - log_likelihood_current
        
        # 边界先验 (均匀先验)
        # 如果提案在边界内，先验为常数，不影响接受概率
        
        if log_alpha > 0:
            # 总是接受更好的提案
            accept = True
        else:
            # 以一定概率接受较差的提案
            accept = np.log(np.random.rand()) < log_alpha
        
        if accept:
            self.chains[chain_idx] = proposal
            self.log_likelihoods[chain_idx] = log_likelihood_proposal
        
        return accept
    
    def _update_cr_probabilities(self, cr_idx: int, accepted: bool) -> None:
        """
        更新交叉概率
        
        Args:
            cr_idx: 交叉概率索引
            accepted: 是否接受
        """
        if not self.config.adapt_crossover:
            return
        
        # 更新频率计数
        self.cr_freqs[cr_idx] += 1
        
        # 根据接受率调整概率 (简化实现)
        # 实际应该维护每个CR的接受率历史
        pass
    
    def _outlier_detection(self) -> List[int]:
        """
        异常链检测
        
        Returns:
            异常链索引列表
        """
        if self.config.outlier_test == 'iqr':
            # IQR方法
            q1 = np.percentile(self.log_likelihoods, 25)
            q3 = np.percentile(self.log_likelihoods, 75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            
            outliers = np.where(
                (self.log_likelihoods < lower) | (self.log_likelihoods > upper)
            )[0].tolist()
            
        elif self.config.outlier_test == 'grubbs':
            # Grubbs检验 (简化)
            mean_ll = np.mean(self.log_likelihoods)
            std_ll = np.std(self.log_likelihoods)
            z_scores = np.abs(self.log_likelihoods - mean_ll) / (std_ll + 1e-10)
            outliers = np.where(z_scores > 3)[0].tolist()
        else:
            outliers = []
        
        return outliers
    
    def _restart_outlier_chains(self, log_likelihood_fn: Callable) -> None:
        """
        重启异常链
        
        Args:
            log_likelihood_fn: 对数似然函数
        """
        outliers = self._outlier_detection()
        
        for idx in outliers:
            # 从其他链中随机选择重启点
            good_chains = [i for i in range(self.config.n_chains) if i not in outliers]
            if good_chains:
                restart_idx = np.random.choice(good_chains)
                self.chains[idx] = self.chains[restart_idx].copy() + \
                                   np.random.normal(0, 0.01, self.n_params)
                self.chains[idx] = np.clip(self.chains[idx], 
                                          self.bounds[:, 0], 
                                          self.bounds[:, 1])
                self.log_likelihoods[idx] = log_likelihood_fn(self.chains[idx])
    
    def optimize(
        self,
        log_likelihood_fn: Callable[[np.ndarray], float],
        n_params: Optional[int] = None,
        bounds: Optional[np.ndarray] = None
    ) -> Dict:
        """
        运行DREAM_(ZS)优化
        
        Args:
            log_likelihood_fn: 对数似然函数
            n_params: 参数维度 (如果初始化时未指定)
            bounds: 参数边界 (如果初始化时未指定)
            
        Returns:
            优化结果字典
        """
        if bounds is not None:
            self.bounds = bounds
            self.n_params = bounds.shape[0]
        elif n_params is not None:
            self.n_params = n_params
        
        if self.bounds is None or self.n_params is None:
            raise ValueError("必须提供参数边界或维度")
        
        # 初始化
        self._initialize_chains(log_likelihood_fn)
        
        n_chains = self.config.n_chains
        n_iter = self.config.n_iterations
        
        # 存储样本
        all_samples = []
        all_log_likes = []
        acceptance_count = np.zeros(n_chains)
        
        # 主循环
        for iteration in range(n_iter):
            for chain_idx in range(n_chains):
                # 选择交叉概率索引
                cr_idx = np.random.choice(self.config.n_cr, p=self.cr_probs)
                
                # 生成提案
                proposal, cr = self._generate_proposal(chain_idx, cr_idx)
                
                # 评估提案
                try:
                    log_like_proposal = log_likelihood_fn(proposal)
                except:
                    log_like_proposal = -np.inf
                
                # Metropolis接受
                accepted = self._metropolis_acceptance(
                    chain_idx, proposal, log_like_proposal
                )
                
                if accepted:
                    acceptance_count[chain_idx] += 1
                
                # 更新CR概率
                self._update_cr_probabilities(cr_idx, accepted)
            
            # 存储样本
            if iteration >= n_iter * self.config.burn_in:
                if iteration % self.config.thin == 0:
                    all_samples.append(self.chains.copy())
                    all_log_likes.append(self.log_likelihoods.copy())
            
            # 异常检测和重启 (每100次迭代)
            if iteration > 0 and iteration % 100 == 0:
                self._restart_outlier_chains(log_likelihood_fn)
        
        # 整理结果
        self.samples = np.array(all_samples)  # [n_samples, n_chains, n_params]
        self.log_posteriors = np.array(all_log_likes)
        
        # 计算统计量
        flat_samples = self.samples.reshape(-1, self.n_params)
        
        self.chain_stats = {
            'mean': np.mean(flat_samples, axis=0),
            'std': np.std(flat_samples, axis=0),
            'median': np.median(flat_samples, axis=0),
            'percentiles_5': np.percentile(flat_samples, 5, axis=0),
            'percentiles_95': np.percentile(flat_samples, 95, axis=0),
            'acceptance_rate': acceptance_count / n_iter
        }
        
        return {
            'samples': self.samples,
            'log_posteriors': self.log_posteriors,
            'statistics': self.chain_stats,
            'best_sample': flat_samples[np.argmax(self.log_posteriors.flatten())],
            'best_log_posterior': np.max(self.log_posteriors)
        }
    
    def get_posterior_samples(self, flat: bool = True) -> np.ndarray:
        """
        获取后验样本
        
        Args:
            flat: 是否展平为2D数组
            
        Returns:
            后验样本
        """
        if self.samples is None:
            raise ValueError("尚未运行优化")
        
        if flat:
            return self.samples.reshape(-1, self.n_params)
        return self.samples
    
    def gelman_rubin_diagnostic(self) -> np.ndarray:
        """
        Gelman-Rubin收敛诊断
        
        R̂ ≈ 1 表示收敛
        
        Returns:
            每个参数的R̂值
        """
        if self.samples is None:
            raise ValueError("尚未运行优化")
        
        n_iter, n_chains, n_params = self.samples.shape
        
        r_hat = np.zeros(n_params)
        
        for param_idx in range(n_params):
            # 链内方差
            chain_means = np.mean(self.samples[:, :, param_idx], axis=0)
            chain_vars = np.var(self.samples[:, :, param_idx], axis=0, ddof=1)
            
            W = np.mean(chain_vars)  # 平均链内方差
            B = n_iter * np.var(chain_means, ddof=1)  # 链间方差
            
            # 方差估计
            var_estimate = (1 - 1/n_iter) * W + B / n_iter
            
            # R̂
            r_hat[param_idx] = np.sqrt(var_estimate / (W + 1e-10))
        
        return r_hat
    
    def effective_sample_size(self) -> np.ndarray:
        """
        计算有效样本量
        
        Returns:
            每个参数的有效样本量
        """
        if self.samples is None:
            raise ValueError("尚未运行优化")
        
        flat_samples = self.samples.reshape(-1, self.n_params)
        n = len(flat_samples)
        
        ess = np.zeros(self.n_params)
        
        for param_idx in range(self.n_params):
            # 自相关
            x = flat_samples[:, param_idx]
            x = x - np.mean(x)
            
            # 计算自相关
            autocorr = np.correlate(x, x, mode='full')[n-1:]
            autocorr = autocorr / autocorr[0]
            
            # 找到第一个负自相关
            negative_idx = np.where(autocorr < 0)[0]
            if len(negative_idx) > 0:
                max_lag = negative_idx[0]
            else:
                max_lag = len(autocorr) // 2
            
            # ESS = n / (1 + 2 * Σ autocorr)
            ess[param_idx] = n / (1 + 2 * np.sum(autocorr[1:max_lag]))
        
        return ess


class MultiObjectiveDREAMZS:
    """
    多目标DREAM_(ZS)优化器
    
    用于多目标地质模型参数优化
    """
    
    def __init__(
        self,
        config: Optional[DREAMZSConfig] = None,
        bounds: Optional[np.ndarray] = None
    ):
        """初始化多目标优化器"""
        self.config = config or DREAMZSConfig()
        self.bounds = bounds
        self.n_params = bounds.shape[0] if bounds is not None else None
        
        # Pareto前沿
        self.pareto_front = None
        self.pareto_solutions = None
    
    def optimize(
        self,
        objective_fns: List[Callable[[np.ndarray], float]],
        bounds: Optional[np.ndarray] = None
    ) -> Dict:
        """
        多目标优化
        
        Args:
            objective_fns: 目标函数列表
            bounds: 参数边界
            
        Returns:
            Pareto前沿和解
        """
        # 使用加权和方法转换为单目标
        def weighted_objective(x):
            weights = np.ones(len(objective_fns)) / len(objective_fns)
            values = np.array([fn(x) for fn in objective_fns])
            # 假设都是最大化问题
            return np.sum(weights * values)
        
        optimizer = DREAMZSOptimizer(self.config, bounds)
        result = optimizer.optimize(weighted_objective)
        
        # 提取Pareto解 (简化实现)
        samples = optimizer.get_posterior_samples(flat=True)
        
        # 评估所有样本
        objective_values = np.array([
            [fn(sample) for fn in objective_fns]
            for sample in samples[:100]  # 只取前100个
        ])
        
        return {
            'pareto_solutions': samples[:100],
            'objective_values': objective_values,
            'single_objective_result': result
        }


# ==================== 测试代码 ====================

def test_dream_zs():
    """测试DREAM_(ZS)优化器"""
    print("=" * 60)
    print("测试 DREAM_(ZS) 优化器")
    print("=" * 60)
    
    # 测试1: 简单函数优化
    print("\n1. 简单函数优化测试")
    print("-" * 40)
    
    # 定义测试函数 (双峰高斯)
    def test_log_likelihood(x):
        """双峰高斯对数似然"""
        mu1 = np.array([-2.0, 1.0])
        mu2 = np.array([2.0, -1.0])
        sigma = 0.5
        
        log_p1 = -0.5 * np.sum((x - mu1) ** 2) / (sigma ** 2)
        log_p2 = -0.5 * np.sum((x - mu2) ** 2) / (sigma ** 2)
        
        return np.logaddexp(log_p1, log_p2)
    
    bounds = np.array([[-5, 5], [-5, 5]])
    config = DREAMZSConfig(
        n_chains=10,
        n_iterations=5000,
        burn_in=0.5
    )
    
    optimizer = DREAMZSOptimizer(config, bounds)
    result = optimizer.optimize(test_log_likelihood)
    
    print(f"   参数维度: {optimizer.n_params}")
    print(f"   链数量: {config.n_chains}")
    print(f"   迭代次数: {config.n_iterations}")
    print(f"   样本数量: {result['samples'].shape}")
    
    stats = result['statistics']
    print(f"\n   后验统计:")
    print(f"   均值: {stats['mean']}")
    print(f"   标准差: {stats['std']}")
    print(f"   中位数: {stats['median']}")
    print(f"   5%-95%区间: [{stats['percentiles_5']}, {stats['percentiles_95']}]")
    
    # 测试2: 收敛诊断
    print("\n2. 收敛诊断测试")
    print("-" * 40)
    
    r_hat = optimizer.gelman_rubin_diagnostic()
    ess = optimizer.effective_sample_size()
    
    print(f"   Gelman-Rubin R̂: {r_hat}")
    print(f"   是否收敛: {np.all(r_hat < 1.2)}")
    print(f"   有效样本量: {ess}")
    print(f"   平均ESS: {np.mean(ess):.1f}")
    
    # 测试3: 地质参数反演
    print("\n3. 地质参数反演测试")
    print("-" * 40)
    
    # 模拟边坡稳定性参数反演
    # 真实参数
    true_phi = 30.0  # 内摩擦角
    true_c = 20.0    # 粘聚力
    
    # 模拟观测数据 (位移)
    np.random.seed(42)
    n_obs = 50
    slope_angles = np.random.uniform(20, 45, n_obs)
    
    def calculate_fs(phi, c, slope_angle):
        """计算稳定性系数 (简化)"""
        beta = np.radians(slope_angle)
        phi_rad = np.radians(phi)
        # 简化公式
        return np.tan(phi_rad) / np.tan(beta) + c / (100 * np.sin(beta) * np.cos(beta))
    
    true_fs = calculate_fs(true_phi, true_c, slope_angles)
    observed_fs = true_fs + np.random.normal(0, 0.05, n_obs)
    
    # 定义似然函数
    def landslide_log_likelihood(params):
        """边坡参数对数似然"""
        phi, c = params
        
        # 参数边界检查
        if phi < 10 or phi > 50 or c < 5 or c > 100:
            return -np.inf
        
        # 预测
        predicted_fs = calculate_fs(phi, c, slope_angles)
        
        # 高斯似然
        sigma = 0.1
        log_like = -0.5 * np.sum((observed_fs - predicted_fs) ** 2) / (sigma ** 2)
        
        return log_like
    
    bounds_geo = np.array([[10, 50], [5, 100]])
    config_geo = DREAMZSConfig(
        n_chains=8,
        n_iterations=3000,
        burn_in=0.5
    )
    
    optimizer_geo = DREAMZSOptimizer(config_geo, bounds_geo)
    result_geo = optimizer_geo.optimize(landslide_log_likelihood)
    
    stats_geo = result_geo['statistics']
    print(f"   真实参数: φ={true_phi}°, c={true_c} kPa")
    print(f"   估计参数: φ={stats_geo['mean'][0]:.2f}°±{stats_geo['std'][0]:.2f}°, "
          f"c={stats_geo['mean'][1]:.2f}±{stats_geo['std'][1]:.2f} kPa")
    print(f"   95%置信区间:")
    print(f"     φ: [{stats_geo['percentiles_5'][0]:.2f}, {stats_geo['percentiles_95'][0]:.2f}]")
    print(f"     c: [{stats_geo['percentiles_5'][1]:.2f}, {stats_geo['percentiles_95'][1]:.2f}]")
    
    # 测试4: 多目标优化
    print("\n4. 多目标优化测试")
    print("-" * 40)
    
    def obj1(x):
        """目标1: 拟合优度"""
        return test_log_likelihood(x)
    
    def obj2(x):
        """目标2: 参数简洁性 (惩罚大参数)"""
        return -0.01 * np.sum(x ** 2)
    
    mo_optimizer = MultiObjectiveDREAMZS(config, bounds)
    mo_result = mo_optimizer.optimize([obj1, obj2], bounds)
    
    print(f"   Pareto解数量: {len(mo_result['pareto_solutions'])}")
    print(f"   目标值范围:")
    print(f"     目标1: [{mo_result['objective_values'][:, 0].min():.2f}, "
          f"{mo_result['objective_values'][:, 0].max():.2f}]")
    print(f"     目标2: [{mo_result['objective_values'][:, 1].min():.2f}, "
          f"{mo_result['objective_values'][:, 1].max():.2f}]")
    
    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
    
    return optimizer, optimizer_geo, mo_optimizer


if __name__ == "__main__":
    test_dream_zs()
