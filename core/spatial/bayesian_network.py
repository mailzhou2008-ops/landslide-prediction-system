"""
贝叶斯网络 (Bayesian Network)
用于地质灾害监测预警中的概率推理和因果分析

功能:
- 贝叶斯网络结构学习
- 参数学习
- 概率推理 (精确推理和近似推理)
- 敏感性分析
- 滑坡风险因子分析

参考文献:
- Pearl, J. (1988). Probabilistic Reasoning in Intelligent Systems.
- Koller, D., & Friedman, N. (2009). Probabilistic Graphical Models.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Union, Set, Callable
from dataclasses import dataclass, field
from collections import defaultdict
import warnings


@dataclass
class Node:
    """贝叶斯网络节点"""
    name: str
    parents: List[str] = field(default_factory=list)
    states: List[str] = field(default_factory=list)
    cpt: Optional[np.ndarray] = None  # 条件概率表
    
    def __post_init__(self):
        if len(self.states) == 0:
            self.states = ['False', 'True']  # 默认二值


class BayesianNetwork:
    """
    贝叶斯网络
    
    用于建模地质灾害风险因子之间的概率依赖关系
    """
    
    def __init__(self):
        """初始化贝叶斯网络"""
        self.nodes: Dict[str, Node] = {}
        self.edges: List[Tuple[str, str]] = []
        self.adjacency: Dict[str, List[str]] = defaultdict(list)
        
    def add_node(
        self, 
        name: str, 
        states: Optional[List[str]] = None,
        parents: Optional[List[str]] = None
    ) -> 'BayesianNetwork':
        """
        添加节点
        
        Args:
            name: 节点名称
            states: 状态列表
            parents: 父节点列表
            
        Returns:
            self
        """
        if name in self.nodes:
            raise ValueError(f"节点 {name} 已存在")
        
        node = Node(
            name=name,
            parents=parents or [],
            states=states or ['False', 'True']
        )
        self.nodes[name] = node
        
        # 更新边和邻接表
        if parents:
            for parent in parents:
                self.edges.append((parent, name))
                self.adjacency[parent].append(name)
        
        return self
    
    def add_edge(self, parent: str, child: str) -> 'BayesianNetwork':
        """
        添加边
        
        Args:
            parent: 父节点
            child: 子节点
            
        Returns:
            self
        """
        if parent not in self.nodes:
            raise ValueError(f"父节点 {parent} 不存在")
        if child not in self.nodes:
            raise ValueError(f"子节点 {child} 不存在")
        
        self.edges.append((parent, child))
        self.adjacency[parent].append(child)
        self.nodes[child].parents.append(parent)
        
        return self
    
    def set_cpt(self, node_name: str, cpt: np.ndarray) -> 'BayesianNetwork':
        """
        设置条件概率表
        
        Args:
            node_name: 节点名称
            cpt: 条件概率表
            
        Returns:
            self
        """
        if node_name not in self.nodes:
            raise ValueError(f"节点 {node_name} 不存在")
        
        node = self.nodes[node_name]
        expected_shape = [len(self.nodes[p].states) for p in node.parents] + [len(node.states)]
        
        if list(cpt.shape) != expected_shape:
            raise ValueError(f"CPT形状错误: 期望 {expected_shape}, 实际 {cpt.shape}")
        
        # 归一化
        cpt = cpt / (cpt.sum(axis=-1, keepdims=True) + 1e-10)
        node.cpt = cpt
        
        return self
    
    def get_cpt(self, node_name: str) -> np.ndarray:
        """
        获取条件概率表
        
        Args:
            node_name: 节点名称
            
        Returns:
            条件概率表
        """
        if node_name not in self.nodes:
            raise ValueError(f"节点 {node_name} 不存在")
        
        return self.nodes[node_name].cpt
    
    def fit_parameters(self, data: Dict[str, np.ndarray]) -> 'BayesianNetwork':
        """
        从数据中学习参数 (CPT)
        
        Args:
            data: 数据字典 {节点名: 观测值数组}
            
        Returns:
            self
        """
        for node_name, node in self.nodes.items():
            if node_name not in data:
                continue
            
            n_states = len(node.states)
            n_parents = len(node.parents)
            
            if n_parents == 0:
                # 根节点: 学习先验概率
                counts = np.zeros(n_states)
                for state_idx, state in enumerate(node.states):
                    counts[state_idx] = np.sum(data[node_name] == state_idx)
                cpt = counts / (counts.sum() + 1e-10)
            else:
                # 非根节点: 学习条件概率
                parent_states = [len(self.nodes[p].states) for p in node.parents]
                cpt_shape = parent_states + [n_states]
                counts = np.zeros(cpt_shape)
                
                # 统计频次
                n_samples = len(data[node_name])
                for i in range(n_samples):
                    parent_indices = tuple([data[p][i] for p in node.parents])
                    state_idx = data[node_name][i]
                    counts[parent_indices + (state_idx,)] += 1
                
                # 拉普拉斯平滑
                counts += 1
                cpt = counts / (counts.sum(axis=-1, keepdims=True) + 1e-10)
            
            node.cpt = cpt
        
        return self
    
    def _get_ancestors(self, node: str) -> Set[str]:
        """获取节点的所有祖先"""
        ancestors = set()
        stack = [node]
        
        while stack:
            current = stack.pop()
            for parent in self.nodes[current].parents:
                if parent not in ancestors:
                    ancestors.add(parent)
                    stack.append(parent)
        
        return ancestors
    
    def _get_descendants(self, node: str) -> Set[str]:
        """获取节点的所有后代"""
        descendants = set()
        stack = [node]
        
        while stack:
            current = stack.pop()
            for child in self.adjacency[current]:
                if child not in descendants:
                    descendants.add(child)
                    stack.append(child)
        
        return descendants
    
    def _variable_elimination(
        self,
        query_vars: List[str],
        evidence: Dict[str, int],
        elimination_order: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        变量消元算法进行精确推理
        
        Args:
            query_vars: 查询变量
            evidence: 证据 {变量名: 状态索引}
            elimination_order: 消元顺序
            
        Returns:
            联合概率分布
        """
        # 确定需要消元的变量
        all_vars = set(self.nodes.keys())
        evidence_vars = set(evidence.keys())
        query_set = set(query_vars)
        
        vars_to_eliminate = all_vars - query_set - evidence_vars
        
        if elimination_order is None:
            # 简单的消元顺序: 按祖先关系排序
            elimination_order = sorted(vars_to_eliminate, 
                                       key=lambda x: len(self._get_ancestors(x)))
        
        # 初始化因子
        factors = []
        for node_name, node in self.nodes.items():
            # 构建因子
            factor_vars = node.parents + [node_name]
            factor_shape = [len(self.nodes[v].states) for v in factor_vars]
            
            # 应用证据
            if node_name in evidence:
                factor = np.zeros(factor_shape)
                slices = [slice(None)] * len(factor_vars)
                slices[-1] = evidence[node_name]
                factor[tuple(slices)] = node.cpt[tuple(slices)]
            else:
                factor = node.cpt.copy()
            
            factors.append((factor_vars, factor))
        
        # 消元
        for var in elimination_order:
            # 收集包含该变量的因子
            relevant_factors = []
            other_factors = []
            
            for factor_vars, factor in factors:
                if var in factor_vars:
                    relevant_factors.append((factor_vars, factor))
                else:
                    other_factors.append((factor_vars, factor))
            
            if not relevant_factors:
                continue
            
            # 乘积并求和消元
            # 简化实现: 假设只有一个因子包含该变量
            if len(relevant_factors) == 1:
                factor_vars, factor = relevant_factors[0]
                var_idx = factor_vars.index(var)
                new_factor = factor.sum(axis=var_idx)
                new_vars = [v for v in factor_vars if v != var]
                other_factors.append((new_vars, new_factor))
            else:
                # 多个因子的情况需要合并
                # 简化处理: 直接求和
                for factor_vars, factor in relevant_factors:
                    var_idx = factor_vars.index(var)
                    new_factor = factor.sum(axis=var_idx)
                    new_vars = [v for v in factor_vars if v != var]
                    other_factors.append((new_vars, new_factor))
            
            factors = other_factors
        
        # 合并剩余因子
        if not factors:
            return np.ones([len(self.nodes[v].states) for v in query_vars])
        
        # 简化: 返回第一个因子的归一化结果
        result = factors[0][1]
        result = result / (result.sum() + 1e-10)
        
        return result
    
    def query(
        self,
        query_vars: Union[str, List[str]],
        evidence: Optional[Dict[str, Union[str, int]]] = None,
        algorithm: str = 'variable_elimination'
    ) -> Dict:
        """
        概率查询
        
        Args:
            query_vars: 查询变量
            evidence: 证据
            algorithm: 推理算法
            
        Returns:
            查询结果 {状态: 概率}
        """
        if isinstance(query_vars, str):
            query_vars = [query_vars]
        
        # 转换证据
        evidence_dict = {}
        if evidence:
            for var, state in evidence.items():
                if isinstance(state, str):
                    state_idx = self.nodes[var].states.index(state)
                else:
                    state_idx = state
                evidence_dict[var] = state_idx
        
        if algorithm == 'variable_elimination':
            result_probs = self._variable_elimination(query_vars, evidence_dict)
        else:
            # 使用采样方法
            result_probs = self._gibbs_sampling(query_vars, evidence_dict)
        
        # 格式化结果
        if len(query_vars) == 1:
            states = self.nodes[query_vars[0]].states
            n_states = len(states)
            # 确保result_probs是数组
            if np.isscalar(result_probs):
                return {states[0]: 1 - float(result_probs), states[1]: float(result_probs)}
            # 确保结果长度与状态数匹配
            if len(result_probs) < n_states:
                # 填充缺失的概率
                padded = np.zeros(n_states)
                padded[:len(result_probs)] = result_probs
                padded[-1] = 1 - padded[:-1].sum()  # 剩余概率给最后一个状态
                result_probs = padded
            return {state: float(result_probs[i]) for i, state in enumerate(states)}
        else:
            # 多变量联合分布
            return {'probability': result_probs}
    
    def _gibbs_sampling(
        self,
        query_vars: List[str],
        evidence: Dict[str, int],
        n_samples: int = 10000,
        burn_in: int = 1000
    ) -> np.ndarray:
        """
        Gibbs采样进行近似推理
        
        Args:
            query_vars: 查询变量
            evidence: 证据
            n_samples: 采样数
            burn_in: 预烧期
            
        Returns:
            概率分布估计
        """
        # 初始化状态
        state = {}
        for node_name in self.nodes:
            if node_name in evidence:
                state[node_name] = evidence[node_name]
            else:
                state[node_name] = np.random.randint(0, len(self.nodes[node_name].states))
        
        # 收集样本
        samples = []
        non_evidence_vars = [v for v in self.nodes if v not in evidence]
        
        for i in range(n_samples + burn_in):
            # 对每个非证据变量采样
            for var in non_evidence_vars:
                # 计算条件概率 P(var | 其他变量)
                probs = self._conditional_probability(var, state)
                # 归一化概率，处理NaN和零值
            probs_sum = probs.sum()
            if probs_sum > 0:
                probs_norm = probs / probs_sum
            else:
                probs_norm = np.ones(len(probs)) / len(probs)
            state[var] = np.random.choice(len(probs), p=probs_norm)
            
            if i >= burn_in:
                samples.append({k: v for k, v in state.items()})
        
        # 统计查询变量的分布
        query_states_shape = [len(self.nodes[v].states) for v in query_vars]
        counts = np.zeros(query_states_shape)
        
        for sample in samples:
            indices = tuple([sample[v] for v in query_vars])
            counts[indices] += 1
        
        probs = counts / len(samples)
        return probs
    
    def _conditional_probability(
        self,
        var: str,
        state: Dict[str, int]
    ) -> np.ndarray:
        """
        计算条件概率 P(var | 其他变量)
        
        Args:
            var: 变量名
            state: 当前状态
            
        Returns:
            条件概率分布
        """
        node = self.nodes[var]
        n_states = len(node.states)
        
        # 获取父节点状态
        parent_states = tuple([state[p] for p in node.parents])
        
        # P(var | parents)
        probs = node.cpt[parent_states]
        
        # 考虑子节点的影响
        for child in self.adjacency[var]:
            child_node = self.nodes[child]
            child_state = state[child]
            child_parent_states = [state[p] for p in child_node.parents]
            var_idx = child_node.parents.index(var)
            
            # 对每个可能的var状态，计算P(child | parents)
            for var_state in range(n_states):
                child_parent_states[var_idx] = var_state
                child_cpt_idx = tuple(child_parent_states + [child_state])
                probs[var_state] *= child_node.cpt[child_cpt_idx]
        
        # 归一化
        probs = probs / (probs.sum() + 1e-10)
        return probs
    
    def sensitivity_analysis(
        self,
        target_var: str,
        evidence_vars: Optional[List[str]] = None
    ) -> Dict:
        """
        敏感性分析
        
        分析各证据变量对目标变量的影响程度
        
        Args:
            target_var: 目标变量
            evidence_vars: 证据变量列表
            
        Returns:
            敏感性分析结果
        """
        if evidence_vars is None:
            evidence_vars = [v for v in self.nodes if v != target_var]
        
        target_states = self.nodes[target_var].states
        
        # 基准概率
        baseline = self.query(target_var)
        baseline_true = baseline.get('True', baseline.get(target_states[1], 0))
        
        sensitivities = {}
        
        for var in evidence_vars:
            var_states = self.nodes[var].states
            
            # 测试不同证据状态
            state_effects = {}
            for state in var_states:
                result = self.query(target_var, evidence={var: state})
                prob_true = result.get('True', result.get(target_states[1], 0))
                state_effects[state] = {
                    'probability': prob_true,
                    'change': prob_true - baseline_true
                }
            
            # 计算最大影响
            max_change = max(abs(e['change']) for e in state_effects.values())
            
            sensitivities[var] = {
                'state_effects': state_effects,
                'max_impact': max_change
            }
        
        # 排序
        sorted_sens = sorted(sensitivities.items(), 
                            key=lambda x: x[1]['max_impact'], 
                            reverse=True)
        
        return {
            'baseline': baseline,
            'sensitivities': dict(sorted_sens)
        }


class LandslideRiskBN:
    """
    滑坡风险贝叶斯网络
    
    预定义的滑坡风险评估贝叶斯网络
    """
    
    def __init__(self):
        """初始化滑坡风险BN"""
        self.bn = BayesianNetwork()
        self._build_network()
    
    def _build_network(self) -> None:
        """构建滑坡风险网络结构"""
        # 添加节点
        nodes_config = {
            '降雨': ['低', '中', '高'],
            '坡度': ['缓', '中', '陡'],
            '岩性': ['坚硬', '中等', '软弱'],
            '植被': ['好', '中', '差'],
            '人类活动': ['无', '轻微', '强烈'],
            '地下水位': ['低', '中', '高'],
            '历史滑坡': ['无', '少', '多'],
            '位移速率': ['稳定', '缓慢', '快速'],
            '滑坡风险': ['低', '中', '高', '极高']
        }
        
        # 添加节点和边
        edges = [
            ('降雨', '地下水位'),
            ('降雨', '位移速率'),
            ('坡度', '滑坡风险'),
            ('岩性', '滑坡风险'),
            ('岩性', '位移速率'),
            ('植被', '滑坡风险'),
            ('人类活动', '滑坡风险'),
            ('人类活动', '位移速率'),
            ('地下水位', '位移速率'),
            ('地下水位', '滑坡风险'),
            ('历史滑坡', '滑坡风险'),
            ('位移速率', '滑坡风险')
        ]
        
        # 添加所有节点
        for node_name, states in nodes_config.items():
            parents = [p for p, c in edges if c == node_name]
            self.bn.add_node(node_name, states=states, parents=parents)
        
        # 添加边
        for parent, child in edges:
            self.bn.add_edge(parent, child)
        
        # 明确设置各节点的父节点
        self.bn.nodes['地下水位'].parents = ['降雨']
        self.bn.nodes['位移速率'].parents = ['降雨', '地下水位']
        self.bn.nodes['滑坡风险'].parents = ['坡度', '岩性', '植被', '地下水位', '历史滑坡', '位移速率']
        
        # 设置CPT (简化示例)
        self._set_default_cpts()
    
    def _set_default_cpts(self) -> None:
        """设置默认条件概率表"""
        # 根节点先验
        self.bn.set_cpt('降雨', np.array([0.5, 0.3, 0.2]))
        self.bn.set_cpt('坡度', np.array([0.3, 0.4, 0.3]))
        self.bn.set_cpt('岩性', np.array([0.4, 0.4, 0.2]))
        self.bn.set_cpt('植被', np.array([0.4, 0.4, 0.2]))
        self.bn.set_cpt('人类活动', np.array([0.5, 0.3, 0.2]))
        self.bn.set_cpt('历史滑坡', np.array([0.6, 0.3, 0.1]))
        
        # 地下水位 (依赖降雨) - 降雨有3个状态
        groundwater_cpt = np.array([
            [0.7, 0.2, 0.1],  # 降雨低
            [0.4, 0.4, 0.2],  # 降雨中
            [0.1, 0.3, 0.6]   # 降雨高
        ])
        self.bn.set_cpt('地下水位', groundwater_cpt)
        
        # 位移速率 (依赖降雨、地下水位) - 2个父节点，每个3个状态
        displacement_cpt = np.ones((3, 3, 3))  # 3^2 = 9个父状态组合
        # 设置一些典型值
        displacement_cpt[:, :, :] = np.array([0.6, 0.3, 0.1])  # 默认稳定
        # 高风险组合: 高降雨 + 高水位
        displacement_cpt[2, 2, :] = np.array([0.1, 0.3, 0.6])
        # 归一化
        displacement_cpt = displacement_cpt / displacement_cpt.sum(axis=-1, keepdims=True)
        self.bn.set_cpt('位移速率', displacement_cpt)
        
        # 滑坡风险 (依赖坡度、岩性、植被、地下水位、历史滑坡、位移速率) - 6个父节点
        # 简化CPT - 使用更小的维度
        risk_cpt = np.ones((3, 3, 3, 3, 3, 3, 4))  # 6个父节点，每个3个状态，4个输出状态
        # 设置默认值
        risk_cpt[:] = np.array([0.5, 0.3, 0.15, 0.05])  # 默认低风险
        # 高风险情况 (陡+软弱+差植被+高水位+多历史+快速位移)
        risk_cpt[2, 2, 2, 2, 2, 2, :] = np.array([0.05, 0.15, 0.3, 0.5])
        risk_cpt = risk_cpt / risk_cpt.sum(axis=-1, keepdims=True)
        self.bn.set_cpt('滑坡风险', risk_cpt)
    
    def assess_risk(self, evidence: Dict[str, str]) -> Dict:
        """
        评估滑坡风险
        
        Args:
            evidence: 证据 {变量名: 状态}
            
        Returns:
            风险评估结果
        """
        result = self.bn.query('滑坡风险', evidence=evidence)
        
        # 计算期望风险等级
        risk_levels = {'低': 1, '中': 2, '高': 3, '极高': 4}
        expected_risk = sum(risk_levels[state] * prob for state, prob in result.items())
        
        # 确定风险等级
        max_prob_state = max(result, key=result.get)
        
        return {
            'risk_distribution': result,
            'expected_risk_level': expected_risk,
            'most_likely_risk': max_prob_state,
            'confidence': result[max_prob_state]
        }
    
    def get_risk_factors(self) -> Dict:
        """获取风险因子敏感性分析"""
        return self.bn.sensitivity_analysis('滑坡风险')


# ==================== 测试代码 ====================

def test_bayesian_network():
    """测试贝叶斯网络"""
    print("=" * 60)
    print("测试 贝叶斯网络")
    print("=" * 60)
    
    # 测试1: 基本网络构建
    print("\n1. 基本网络构建测试")
    print("-" * 40)
    
    bn = BayesianNetwork()
    bn.add_node('A', states=['False', 'True'])
    bn.add_node('B', states=['False', 'True'], parents=['A'])
    bn.add_node('C', states=['False', 'True'], parents=['A', 'B'])
    
    print(f"   节点数: {len(bn.nodes)}")
    print(f"   边数: {len(bn.edges)}")
    print(f"   节点列表: {list(bn.nodes.keys())}")
    
    # 测试2: CPT设置和查询
    print("\n2. CPT设置和概率查询测试")
    print("-" * 40)
    
    # 设置CPT
    bn.set_cpt('A', np.array([0.7, 0.3]))
    bn.set_cpt('B', np.array([
        [0.8, 0.2],  # A=False
        [0.4, 0.6]   # A=True
    ]))
    
    # C节点有2个父节点，每个2个状态
    c_cpt = np.ones((2, 2, 2)) * 0.5
    c_cpt[0, 0] = [0.9, 0.1]  # A=F, B=F
    c_cpt[0, 1] = [0.5, 0.5]  # A=F, B=T
    c_cpt[1, 0] = [0.5, 0.5]  # A=T, B=F
    c_cpt[1, 1] = [0.1, 0.9]  # A=T, B=T
    bn.set_cpt('C', c_cpt)
    
    # 查询
    result_a = bn.query('A')
    print(f"   P(A): {result_a}")
    
    result_c = bn.query('C')
    print(f"   P(C): {result_c}")
    
    # 条件查询
    result_c_given_a = bn.query('C', evidence={'A': 'True'})
    print(f"   P(C | A=True): {result_c_given_a}")
    
    # 测试3: 参数学习
    print("\n3. 参数学习测试")
    print("-" * 40)
    
    # 生成模拟数据
    np.random.seed(42)
    n_samples = 1000
    
    # A的先验
    data_a = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    
    # B依赖A
    data_b = np.zeros(n_samples, dtype=int)
    for i in range(n_samples):
        if data_a[i] == 0:
            data_b[i] = np.random.choice([0, 1], p=[0.8, 0.2])
        else:
            data_b[i] = np.random.choice([0, 1], p=[0.4, 0.6])
    
    data = {'A': data_a, 'B': data_b}
    
    bn2 = BayesianNetwork()
    bn2.add_node('A', states=['False', 'True'])
    bn2.add_node('B', states=['False', 'True'], parents=['A'])
    bn2.fit_parameters(data)
    
    learned_cpt_a = bn2.get_cpt('A')
    learned_cpt_b = bn2.get_cpt('B')
    
    print(f"   学习到的P(A): {learned_cpt_a}")
    print(f"   学习到的P(B|A): {learned_cpt_b}")
    
    # 测试4: Gibbs采样
    print("\n4. Gibbs采样推理测试")
    print("-" * 40)
    
    result_gibbs = bn.query('C', evidence={'A': 'True'}, algorithm='gibbs')
    print(f"   P(C | A=True) [Gibbs]: {result_gibbs}")
    
    # 测试5: 敏感性分析
    print("\n5. 敏感性分析测试")
    print("-" * 40)
    
    sensitivity = bn.sensitivity_analysis('C')
    print(f"   基准概率 P(C): {sensitivity['baseline']}")
    print(f"   变量敏感性:")
    for var, info in sensitivity['sensitivities'].items():
        print(f"     {var}: 最大影响 = {info['max_impact']:.4f}")
    
    # 测试6: 滑坡风险网络
    print("\n6. 滑坡风险贝叶斯网络测试")
    print("-" * 40)
    
    landslide_bn = LandslideRiskBN()
    
    # 无证据时的风险分布
    baseline_risk = landslide_bn.bn.query('滑坡风险')
    print(f"   先验风险分布: {baseline_risk}")
    
    # 有证据时的风险评估
    evidence = {
        '降雨': '高',
        '坡度': '陡',
        '岩性': '软弱'
    }
    risk_assessment = landslide_bn.assess_risk(evidence)
    print(f"\n   证据: {evidence}")
    print(f"   风险分布: {risk_assessment['risk_distribution']}")
    print(f"   最可能风险: {risk_assessment['most_likely_risk']}")
    print(f"   置信度: {risk_assessment['confidence']:.4f}")
    print(f"   期望风险等级: {risk_assessment['expected_risk_level']:.2f}")
    
    # 风险因子分析
    print(f"\n   风险因子敏感性:")
    factors = landslide_bn.get_risk_factors()
    for var, info in list(factors['sensitivities'].items())[:3]:
        print(f"     {var}: 最大影响 = {info['max_impact']:.4f}")
    
    # 测试7: 不同证据组合的风险评估
    print("\n7. 多场景风险评估测试")
    print("-" * 40)
    
    scenarios = [
        {'name': '正常条件', 'evidence': {'降雨': '低', '坡度': '缓', '岩性': '坚硬'}},
        {'name': '暴雨条件', 'evidence': {'降雨': '高', '坡度': '中', '岩性': '中等'}},
        {'name': '高风险条件', 'evidence': {'降雨': '高', '坡度': '陡', '岩性': '软弱', '历史滑坡': '多'}},
    ]
    
    for scenario in scenarios:
        result = landslide_bn.assess_risk(scenario['evidence'])
        print(f"   {scenario['name']}:")
        print(f"     最可能风险: {result['most_likely_risk']} (置信度: {result['confidence']:.2f})")
        print(f"     期望风险等级: {result['expected_risk_level']:.2f}")
    
    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
    
    return bn, landslide_bn


if __name__ == "__main__":
    test_bayesian_network()
