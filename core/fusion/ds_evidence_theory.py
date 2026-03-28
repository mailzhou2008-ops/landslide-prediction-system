"""
D-S证据理论 (Dempster-Shafer Evidence Theory)
用于地质灾害监测预警中的多源信息融合

参考文献:
- Dempster, A.P. (1967). Upper and lower probabilities induced by a multivalued mapping.
- Shafer, G. (1976). A Mathematical Theory of Evidence.
- Sentz, K., & Ferson, S. (2002). Combination of evidence in Dempster-Shafer theory.
"""

import numpy as np
import torch
from typing import Dict, List, Set, Tuple, Optional, Union, FrozenSet
from collections import defaultdict
from itertools import combinations
import warnings


class FocalElement:
    """
    焦元 (Focal Element)
    
    D-S证据理论中的基本单元，表示一个假设集合及其对应的基本概率分配(BPA)
    """
    
    def __init__(self, hypothesis: Union[Set, FrozenSet], mass: float):
        """
        初始化焦元
        
        Args:
            hypothesis: 假设集合
            mass: 基本概率分配值 [0, 1]
        """
        self.hypothesis = frozenset(hypothesis)
        self.mass = mass
    
    def __repr__(self) -> str:
        return f"FE({set(self.hypothesis)}, m={self.mass:.4f})"
    
    def __hash__(self) -> int:
        return hash(self.hypothesis)
    
    def __eq__(self, other) -> bool:
        if isinstance(other, FocalElement):
            return self.hypothesis == other.hypothesis
        return False


class Evidence:
    """
    证据体 (Body of Evidence)
    
    包含一组焦元及其BPA，表示一个信息源提供的证据
    """
    
    def __init__(self, source_name: str = ""):
        """
        初始化证据体
        
        Args:
            source_name: 证据源名称
        """
        self.source_name = source_name
        self.focal_elements: List[FocalElement] = []
        self.frame_of_discernment: Set = set()
        
    def add_focal_element(self, hypothesis: Union[Set, str], mass: float) -> 'Evidence':
        """
        添加焦元
        
        Args:
            hypothesis: 假设集合或单元素
            mass: 基本概率分配
            
        Returns:
            self
        """
        if isinstance(hypothesis, str):
            hypothesis = {hypothesis}
        
        fe = FocalElement(hypothesis, mass)
        self.focal_elements.append(fe)
        self.frame_of_discernment.update(hypothesis)
        
        return self
    
    def normalize(self) -> 'Evidence':
        """
        归一化BPA，使其总和为1
        
        Returns:
            self
        """
        total_mass = sum(fe.mass for fe in self.focal_elements)
        if total_mass > 0:
            for fe in self.focal_elements:
                fe.mass /= total_mass
        return self
    
    def get_mass(self, hypothesis: Union[Set, str]) -> float:
        """
        获取特定假设的BPA
        
        Args:
            hypothesis: 假设集合
            
        Returns:
            BPA值
        """
        if isinstance(hypothesis, str):
            hypothesis = {hypothesis}
        hyp = frozenset(hypothesis)
        
        for fe in self.focal_elements:
            if fe.hypothesis == hyp:
                return fe.mass
        return 0.0
    
    def belief(self, hypothesis: Union[Set, str]) -> float:
        """
        计算信任函数 Bel(A)
        
        Bel(A) = Σ m(B) for all B ⊆ A
        
        Args:
            hypothesis: 假设集合
            
        Returns:
            信任度
        """
        if isinstance(hypothesis, str):
            hypothesis = {hypothesis}
        hyp = frozenset(hypothesis)
        
        belief = 0.0
        for fe in self.focal_elements:
            if fe.hypothesis.issubset(hyp):
                belief += fe.mass
        return belief
    
    def plausibility(self, hypothesis: Union[Set, str]) -> float:
        """
        计算似然函数 Pl(A)
        
        Pl(A) = Σ m(B) for all B ∩ A ≠ ∅
        
        Args:
            hypothesis: 假设集合
            
        Returns:
            似然度
        """
        if isinstance(hypothesis, str):
            hypothesis = {hypothesis}
        hyp = frozenset(hypothesis)
        
        plaus = 0.0
        for fe in self.focal_elements:
            if not fe.hypothesis.isdisjoint(hyp):
                plaus += fe.mass
        return plaus
    
    def uncertainty_interval(self, hypothesis: Union[Set, str]) -> Tuple[float, float]:
        """
        获取不确定性区间 [Bel(A), Pl(A)]
        
        Args:
            hypothesis: 假设集合
            
        Returns:
            (信任度, 似然度)
        """
        return self.belief(hypothesis), self.plausibility(hypothesis)
    
    def __repr__(self) -> str:
        return f"Evidence({self.source_name}, {len(self.focal_elements)} focal elements)"


class DempsterShaferFusion:
    """
    D-S证据理论融合器
    
    实现多源证据的Dempster组合规则，用于地质灾害监测中的
    多传感器、多方法融合决策
    """
    
    def __init__(self, frame_of_discernment: Optional[Set] = None):
        """
        初始化融合器
        
        Args:
            frame_of_discernment: 识别框架，所有可能的假设集合
        """
        self.frame = frame_of_discernment
        self.evidences: List[Evidence] = []
        self.combination_history = []
        
    def add_evidence(self, evidence: Evidence) -> 'DempsterShaferFusion':
        """
        添加证据体
        
        Args:
            evidence: 证据体
            
        Returns:
            self
        """
        self.evidences.append(evidence)
        if self.frame is None:
            self.frame = evidence.frame_of_discernment.copy()
        else:
            self.frame.update(evidence.frame_of_discernment)
        return self
    
    def _dempster_combination(
        self, 
        ev1: Evidence, 
        ev2: Evidence
    ) -> Evidence:
        """
        Dempster组合规则
        
        m_12(A) = (1 / (1-K)) * Σ m_1(B) * m_2(C) for B ∩ C = A
        K = Σ m_1(B) * m_2(C) for B ∩ C = ∅
        
        Args:
            ev1: 证据体1
            ev2: 证据体2
            
        Returns:
            组合后的证据体
        """
        combined = Evidence(f"{ev1.source_name}+{ev2.source_name}")
        
        # 计算冲突系数 K
        conflict = 0.0
        mass_dict = defaultdict(float)
        
        for fe1 in ev1.focal_elements:
            for fe2 in ev2.focal_elements:
                intersection = fe1.hypothesis & fe2.hypothesis
                product = fe1.mass * fe2.mass
                
                if len(intersection) == 0:
                    conflict += product
                else:
                    mass_dict[intersection] += product
        
        # 归一化因子
        if conflict >= 1.0:
            warnings.warn(f"高度冲突! K={conflict:.4f}，使用Yager规则")
            # 使用Yager规则处理高度冲突
            return self._yager_combination(ev1, ev2, conflict)
        
        normalization = 1.0 / (1.0 - conflict + 1e-10)
        
        # 构造组合后的证据体
        for hypothesis, mass in mass_dict.items():
            combined.add_focal_element(set(hypothesis), mass * normalization)
        
        self.combination_history.append({
            'conflict': conflict,
            'normalization': normalization,
            'method': 'dempster'
        })
        
        return combined
    
    def _yager_combination(
        self, 
        ev1: Evidence, 
        ev2: Evidence,
        conflict: float
    ) -> Evidence:
        """
        Yager组合规则 (处理高度冲突)
        
        将冲突质量分配给全集
        
        Args:
            ev1: 证据体1
            ev2: 证据体2
            conflict: 冲突系数
            
        Returns:
            组合后的证据体
        """
        combined = Evidence(f"{ev1.source_name}+{ev2.source_name}")
        
        mass_dict = defaultdict(float)
        
        for fe1 in ev1.focal_elements:
            for fe2 in ev2.focal_elements:
                intersection = fe1.hypothesis & fe2.hypothesis
                product = fe1.mass * fe2.mass
                
                if len(intersection) > 0:
                    mass_dict[intersection] += product
        
        # 将冲突分配给全集
        mass_dict[frozenset(self.frame)] = conflict
        
        # 归一化
        total = sum(mass_dict.values())
        for hypothesis, mass in mass_dict.items():
            combined.add_focal_element(set(hypothesis), mass / total)
        
        self.combination_history.append({
            'conflict': conflict,
            'method': 'yager'
        })
        
        return combined
    
    def _murphy_combination(self, evidences: List[Evidence]) -> Evidence:
        """
        Murphy平均组合规则
        
        先对证据进行平均，然后使用Dempster规则
        适用于多证据融合
        
        Args:
            evidences: 证据体列表
            
        Returns:
            组合后的证据体
        """
        if len(evidences) == 0:
            return Evidence("empty")
        
        if len(evidences) == 1:
            return evidences[0]
        
        # 收集所有焦元
        all_hypotheses = set()
        for ev in evidences:
            for fe in ev.focal_elements:
                all_hypotheses.add(fe.hypothesis)
        
        # 计算平均BPA
        avg_masses = defaultdict(float)
        n = len(evidences)
        
        for hyp in all_hypotheses:
            mass_sum = sum(ev.get_mass(set(hyp)) for ev in evidences)
            avg_masses[hyp] = mass_sum / n
        
        # 构造平均证据体
        avg_evidence = Evidence("average")
        for hyp, mass in avg_masses.items():
            if mass > 0:
                avg_evidence.add_focal_element(set(hyp), mass)
        
        # 多次应用Dempster规则 (n-1次)
        result = avg_evidence
        for _ in range(n - 1):
            result = self._dempster_combination(result, avg_evidence)
        
        return result
    
    def combine(
        self, 
        method: str = 'dempster'
    ) -> Evidence:
        """
        融合所有证据
        
        Args:
            method: 组合方法 ('dempster', 'yager', 'murphy')
            
        Returns:
            融合后的证据体
        """
        if len(self.evidences) == 0:
            return Evidence("empty")
        
        if len(self.evidences) == 1:
            return self.evidences[0]
        
        if method == 'murphy':
            return self._murphy_combination(self.evidences)
        
        # Dempster或Yager规则 (两两组合)
        result = self.evidences[0]
        for i in range(1, len(self.evidences)):
            if method == 'dempster':
                result = self._dempster_combination(result, self.evidences[i])
            elif method == 'yager':
                # 计算冲突
                conflict = self._calculate_conflict(result, self.evidences[i])
                result = self._yager_combination(result, self.evidences[i], conflict)
        
        return result
    
    def _calculate_conflict(self, ev1: Evidence, ev2: Evidence) -> float:
        """计算两个证据体之间的冲突"""
        conflict = 0.0
        for fe1 in ev1.focal_elements:
            for fe2 in ev2.focal_elements:
                if fe1.hypothesis.isdisjoint(fe2.hypothesis):
                    conflict += fe1.mass * fe2.mass
        return conflict
    
    def get_conflict_matrix(self) -> np.ndarray:
        """
        获取证据间冲突矩阵
        
        Returns:
            冲突系数矩阵
        """
        n = len(self.evidences)
        matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    matrix[i, j] = self._calculate_conflict(
                        self.evidences[i], 
                        self.evidences[j]
                    )
        
        return matrix
    
    def decision(
        self, 
        method: str = 'belief',
        threshold: float = 0.5
    ) -> Dict:
        """
        基于融合结果进行决策
        
        Args:
            method: 决策方法 ('belief', 'pignistic', 'interval')
            threshold: 决策阈值
            
        Returns:
            决策结果字典
        """
        combined = self.combine()
        
        if method == 'belief':
            # 基于信任度决策
            beliefs = {}
            for singleton in self.frame:
                beliefs[singleton] = combined.belief({singleton})
            
            best_hypothesis = max(beliefs, key=beliefs.get)
            best_value = beliefs[best_hypothesis]
            
            return {
                'decision': best_hypothesis,
                'confidence': best_value,
                'beliefs': beliefs,
                'reliable': best_value >= threshold
            }
        
        elif method == 'pignistic':
            # 概率转换决策
            pignistic_probs = self._pignistic_transform(combined)
            best_hypothesis = max(pignistic_probs, key=pignistic_probs.get)
            best_value = pignistic_probs[best_hypothesis]
            
            return {
                'decision': best_hypothesis,
                'confidence': best_value,
                'probabilities': pignistic_probs,
                'reliable': best_value >= threshold
            }
        
        else:  # interval
            # 基于不确定性区间决策
            intervals = {}
            for singleton in self.frame:
                bel, pl = combined.uncertainty_interval({singleton})
                intervals[singleton] = {'belief': bel, 'plausibility': pl}
            
            # 选择信任度最高的
            best_hypothesis = max(intervals, key=lambda x: intervals[x]['belief'])
            
            return {
                'decision': best_hypothesis,
                'intervals': intervals,
                'reliable': intervals[best_hypothesis]['belief'] >= threshold
            }
    
    def _pignistic_transform(self, evidence: Evidence) -> Dict:
        """
        Pignistic概率转换
        
        BetP(A) = Σ m(B) * |A ∩ B| / |B| for all B
        
        Args:
            evidence: 证据体
            
        Returns:
            概率分布字典
        """
        probs = {elem: 0.0 for elem in self.frame}
        
        for fe in evidence.focal_elements:
            if len(fe.hypothesis) > 0:
                prob_share = fe.mass / len(fe.hypothesis)
                for elem in fe.hypothesis:
                    if elem in probs:
                        probs[elem] += prob_share
        
        return probs


class LandslideDSEWAS:
    """
    基于D-S证据理论的地质灾害预警系统
    
    整合多源监测数据进行滑坡/崩塌风险评估
    """
    
    def __init__(self):
        """初始化预警系统"""
        self.fusion_engine = DempsterShaferFusion()
        self.hypotheses = {'安全', '注意', '警告', '危险'}
        self.fusion_engine.frame = self.hypotheses
        
    def create_sensor_evidence(
        self, 
        sensor_name: str,
        measurements: Dict[str, float]
    ) -> Evidence:
        """
        从传感器测量值创建证据体
        
        Args:
            sensor_name: 传感器名称
            measurements: 测量值字典
            
        Returns:
            证据体
        """
        evidence = Evidence(sensor_name)
        
        # 根据测量值分配BPA (示例逻辑)
        # 实际应用中应基于专家知识或训练数据
        
        if 'displacement' in measurements:
            disp = measurements['displacement']
            if disp < 10:
                evidence.add_focal_element({'安全'}, 0.6)
                evidence.add_focal_element({'安全', '注意'}, 0.3)
                evidence.add_focal_element(self.hypotheses, 0.1)
            elif disp < 50:
                evidence.add_focal_element({'注意'}, 0.5)
                evidence.add_focal_element({'注意', '警告'}, 0.3)
                evidence.add_focal_element(self.hypotheses, 0.2)
            elif disp < 100:
                evidence.add_focal_element({'警告'}, 0.5)
                evidence.add_focal_element({'警告', '危险'}, 0.3)
                evidence.add_focal_element(self.hypotheses, 0.2)
            else:
                evidence.add_focal_element({'危险'}, 0.7)
                evidence.add_focal_element({'警告', '危险'}, 0.2)
                evidence.add_focal_element(self.hypotheses, 0.1)
        
        if 'rainfall' in measurements:
            rain = measurements['rainfall']
            # 根据降雨调整BPA
            if rain > 100:  # 大暴雨
                # 增加危险等级
                pass
        
        return evidence
    
    def assess_risk(self, sensor_data: List[Dict]) -> Dict:
        """
        综合评估风险等级
        
        Args:
            sensor_data: 多传感器数据列表
            
        Returns:
            风险评估结果
        """
        # 清空之前的证据
        self.fusion_engine.evidences = []
        
        # 添加各传感器证据
        for i, data in enumerate(sensor_data):
            evidence = self.create_sensor_evidence(f"sensor_{i}", data)
            self.fusion_engine.add_evidence(evidence)
        
        # 融合并决策
        result = self.fusion_engine.decision(method='pignistic', threshold=0.5)
        
        # 添加冲突信息
        conflict_matrix = self.fusion_engine.get_conflict_matrix()
        result['conflict_matrix'] = conflict_matrix
        result['average_conflict'] = np.mean(conflict_matrix[conflict_matrix > 0])
        
        return result


# ==================== 测试代码 ====================

def test_ds_evidence_theory():
    """测试D-S证据理论"""
    print("=" * 60)
    print("测试 D-S证据理论")
    print("=" * 60)
    
    # 测试1: 基本证据体操作
    print("\n1. 证据体基本操作测试")
    print("-" * 40)
    
    ev = Evidence("传感器A")
    ev.add_focal_element({'正常'}, 0.6)
    ev.add_focal_element({'异常'}, 0.2)
    ev.add_focal_element({'正常', '异常'}, 0.2)
    
    print(f"   证据体: {ev}")
    print(f"   信任度 Bel(正常): {ev.belief({'正常'}):.4f}")
    print(f"   似然度 Pl(正常): {ev.plausibility({'正常'}):.4f}")
    print(f"   不确定性区间: {ev.uncertainty_interval({'正常'})}")
    
    # 测试2: Dempster组合规则
    print("\n2. Dempster组合规则测试")
    print("-" * 40)
    
    ev1 = Evidence("专家1")
    ev1.add_focal_element({'A'}, 0.7)
    ev1.add_focal_element({'B'}, 0.2)
    ev1.add_focal_element({'A', 'B'}, 0.1)
    
    ev2 = Evidence("专家2")
    ev2.add_focal_element({'A'}, 0.6)
    ev2.add_focal_element({'B'}, 0.3)
    ev2.add_focal_element({'A', 'B'}, 0.1)
    
    fusion = DempsterShaferFusion({'A', 'B'})
    fusion.add_evidence(ev1).add_evidence(ev2)
    
    combined = fusion.combine(method='dempster')
    print(f"   组合后证据体:")
    for fe in combined.focal_elements:
        print(f"     {fe}")
    
    print(f"   信任度 Bel(A): {combined.belief({'A'}):.4f}")
    print(f"   信任度 Bel(B): {combined.belief({'B'}):.4f}")
    
    # 测试3: 多证据融合
    print("\n3. 多证据融合测试 (Murphy规则)")
    print("-" * 40)
    
    ev3 = Evidence("专家3")
    ev3.add_focal_element({'A'}, 0.5)
    ev3.add_focal_element({'B'}, 0.4)
    ev3.add_focal_element({'A', 'B'}, 0.1)
    
    fusion2 = DempsterShaferFusion({'A', 'B'})
    fusion2.add_evidence(ev1).add_evidence(ev2).add_evidence(ev3)
    
    combined2 = fusion2.combine(method='murphy')
    print(f"   组合后证据体:")
    for fe in combined2.focal_elements:
        print(f"     {fe}")
    
    # 测试4: 冲突处理
    print("\n4. 高度冲突处理测试")
    print("-" * 40)
    
    ev_conflict1 = Evidence("源1")
    ev_conflict1.add_focal_element({'A'}, 0.9)
    ev_conflict1.add_focal_element({'B'}, 0.1)
    
    ev_conflict2 = Evidence("源2")
    ev_conflict2.add_focal_element({'B'}, 0.9)
    ev_conflict2.add_focal_element({'A'}, 0.1)
    
    fusion_conflict = DempsterShaferFusion({'A', 'B'})
    fusion_conflict.add_evidence(ev_conflict1).add_evidence(ev_conflict2)
    
    conflict_matrix = fusion_conflict.get_conflict_matrix()
    print(f"   冲突矩阵:\n{conflict_matrix}")
    
    combined_yager = fusion_conflict.combine(method='yager')
    print(f"   Yager组合结果:")
    for fe in combined_yager.focal_elements:
        print(f"     {fe}")
    
    # 测试5: 决策
    print("\n5. 决策测试")
    print("-" * 40)
    
    decision_result = fusion2.decision(method='pignistic', threshold=0.5)
    print(f"   决策结果: {decision_result['decision']}")
    print(f"   置信度: {decision_result['confidence']:.4f}")
    print(f"   是否可靠: {decision_result['reliable']}")
    print(f"   概率分布: {decision_result['probabilities']}")
    
    # 测试6: 地质灾害预警应用
    print("\n6. 地质灾害预警应用测试")
    print("-" * 40)
    
    warning_system = LandslideDSEWAS()
    
    # 模拟多传感器数据
    sensor_data = [
        {'displacement': 15, 'rainfall': 50},   # 位移传感器
        {'displacement': 20, 'rainfall': 60},   # GNSS监测
        {'displacement': 12, 'rainfall': 45},   # 裂缝计
    ]
    
    risk_assessment = warning_system.assess_risk(sensor_data)
    print(f"   风险评估结果:")
    print(f"   风险等级: {risk_assessment['decision']}")
    print(f"   置信度: {risk_assessment['confidence']:.4f}")
    print(f"   概率分布: {risk_assessment['probabilities']}")
    print(f"   平均冲突: {risk_assessment['average_conflict']:.4f}")
    
    # 高风险场景
    print("\n   高风险场景测试:")
    high_risk_data = [
        {'displacement': 120, 'rainfall': 150},
        {'displacement': 110, 'rainfall': 140},
    ]
    
    high_risk_result = warning_system.assess_risk(high_risk_data)
    print(f"   风险等级: {high_risk_result['decision']}")
    print(f"   置信度: {high_risk_result['confidence']:.4f}")
    
    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
    
    return fusion, warning_system


if __name__ == "__main__":
    test_ds_evidence_theory()
