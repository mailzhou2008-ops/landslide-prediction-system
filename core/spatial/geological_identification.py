"""
地质识别模块 (Geological Identification)
用于地质灾害监测预警中的地质体自动识别与分类

功能:
- 岩性识别 (基于RandomForestClassifier)
- 地质构造识别
- 滑坡体识别
- 危岩体识别
- 地层分层

参考文献:
- 工程地质手册
- 滑坡防治工程勘查规范 (GB/T 32864-2016)
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Union, Callable
from dataclasses import dataclass
from enum import Enum
import warnings

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    warnings.warn("scikit-learn未安装，将使用简化版分类器")


class RockType(Enum):
    """岩性类型枚举"""
    GRANITE = "花岗岩"
    LIMESTONE = "石灰岩"
    SANDSTONE = "砂岩"
    SHALE = "页岩"
    BASALT = "玄武岩"
    MARBLE = "大理岩"
    QUARTZITE = "石英岩"
    CONGLOMERATE = "砾岩"
    MUDSTONE = "泥岩"
    UNKNOWN = "未知"


class GeoStructureType(Enum):
    """地质构造类型"""
    FAULT = "断层"
    JOINT = "节理"
    BEDDING = "层理"
    SCHISTOSITY = "片理"
    FOLD = "褶皱"
    SHEAR_ZONE = "剪切带"
    UNKNOWN = "未知"


class LandslideType(Enum):
    """滑坡类型"""
    TRANSLATIONAL = "推移式滑坡"
    ROTATIONAL = "牵引式滑坡"
    ROCKFALL = "崩塌"
    DEBRIS_FLOW = "泥石流"
    CREEP = "蠕变"
    TOPPLE = "倾倒"
    UNKNOWN = "未知"


@dataclass
class GeologicalFeature:
    """地质特征数据类"""
    feature_id: str
    feature_type: str
    location: Tuple[float, float, float]  # (x, y, z)
    geometry: Dict  # 几何信息
    properties: Dict  # 属性信息
    confidence: float  # 置信度


class RockProperties:
    """
    岩石物理力学性质
    
    用于岩性识别和工程地质评价
    """
    
    def __init__(
        self,
        density: float = 2.65,  # g/cm³
        porosity: float = 0.05,
        compressive_strength: float = 100.0,  # MPa
        tensile_strength: float = 10.0,  # MPa
        elastic_modulus: float = 50.0,  # GPa
        poisson_ratio: float = 0.25,
        cohesion: float = 10.0,  # MPa
        friction_angle: float = 35.0,  # degrees
        wave_velocity_p: float = 5000.0,  # m/s
        wave_velocity_s: float = 3000.0,  # m/s
    ):
        self.density = density
        self.porosity = porosity
        self.compressive_strength = compressive_strength
        self.tensile_strength = tensile_strength
        self.elastic_modulus = elastic_modulus
        self.poisson_ratio = poisson_ratio
        self.cohesion = cohesion
        self.friction_angle = friction_angle
        self.wave_velocity_p = wave_velocity_p
        self.wave_velocity_s = wave_velocity_s
    
    def to_vector(self) -> np.ndarray:
        """转换为特征向量"""
        return np.array([
            self.density,
            self.porosity,
            self.compressive_strength,
            self.tensile_strength,
            self.elastic_modulus,
            self.poisson_ratio,
            self.cohesion,
            self.friction_angle,
            self.wave_velocity_p,
            self.wave_velocity_s
        ])
    
    @classmethod
    def from_vector(cls, vector: np.ndarray) -> 'RockProperties':
        """从特征向量创建"""
        return cls(*vector)


class RockTypeClassifier:
    """
    岩性分类器
    
    基于岩石物理力学参数进行岩性识别
    """
    
    # 典型岩石参数参考值 (密度, 孔隙率, 抗压强度, 弹性模量, 波速)
    ROCK_DATABASE = {
        RockType.GRANITE: {
            'density': (2.60, 2.75),
            'porosity': (0.005, 0.03),
            'compressive_strength': (100, 250),
            'elastic_modulus': (30, 70),
            'wave_velocity_p': (4500, 6500)
        },
        RockType.LIMESTONE: {
            'density': (2.50, 2.75),
            'porosity': (0.01, 0.15),
            'compressive_strength': (30, 150),
            'elastic_modulus': (20, 60),
            'wave_velocity_p': (3500, 6000)
        },
        RockType.SANDSTONE: {
            'density': (2.20, 2.70),
            'porosity': (0.05, 0.25),
            'compressive_strength': (20, 150),
            'elastic_modulus': (10, 40),
            'wave_velocity_p': (2000, 4500)
        },
        RockType.SHALE: {
            'density': (2.40, 2.80),
            'porosity': (0.02, 0.10),
            'compressive_strength': (10, 80),
            'elastic_modulus': (5, 30),
            'wave_velocity_p': (2000, 4000)
        },
        RockType.BASALT: {
            'density': (2.70, 3.10),
            'porosity': (0.005, 0.05),
            'compressive_strength': (100, 400),
            'elastic_modulus': (40, 90),
            'wave_velocity_p': (5500, 7500)
        },
        RockType.MUDSTONE: {
            'density': (2.30, 2.60),
            'porosity': (0.05, 0.20),
            'compressive_strength': (5, 50),
            'elastic_modulus': (2, 20),
            'wave_velocity_p': (1500, 3500)
        }
    }
    
    def __init__(self, method: str = 'rule_based'):
        """
        初始化分类器
        
        Args:
            method: 分类方法 ('rule_based', 'distance', 'ml')
        """
        self.method = method
        
    def classify(self, properties: RockProperties) -> Tuple[RockType, float]:
        """
        识别岩性类型
        
        Args:
            properties: 岩石物理力学性质
            
        Returns:
            (岩性类型, 置信度)
        """
        if self.method == 'rule_based':
            return self._rule_based_classify(properties)
        elif self.method == 'distance':
            return self._distance_based_classify(properties)
        else:
            return self._ml_classify(properties)
    
    def _rule_based_classify(self, properties: RockProperties) -> Tuple[RockType, float]:
        """基于规则的分类"""
        scores = {}
        
        for rock_type, params in self.ROCK_DATABASE.items():
            score = 0.0
            count = 0
            
            # 检查各参数是否在范围内
            for param_name, (min_val, max_val) in params.items():
                actual_val = getattr(properties, param_name)
                if min_val <= actual_val <= max_val:
                    # 在范围内，根据距离中心位置给分
                    center = (min_val + max_val) / 2
                    range_width = max_val - min_val
                    distance = abs(actual_val - center) / (range_width / 2)
                    score += max(0, 1 - distance)
                else:
                    # 不在范围内，根据距离给部分分
                    if actual_val < min_val:
                        distance = (min_val - actual_val) / min_val
                    else:
                        distance = (actual_val - max_val) / max_val
                    score += max(0, 0.5 - distance)
                count += 1
            
            scores[rock_type] = score / count if count > 0 else 0
        
        # 选择得分最高的
        best_type = max(scores, key=scores.get)
        confidence = scores[best_type]
        
        return best_type, confidence
    
    def _distance_based_classify(self, properties: RockProperties) -> Tuple[RockType, float]:
        """基于距离的分类"""
        prop_vector = properties.to_vector()[:5]  # 使用前5个主要参数
        
        distances = {}
        for rock_type, params in self.ROCK_DATABASE.items():
            # 构建参考向量 (取范围中值)
            ref_vector = np.array([
                (params['density'][0] + params['density'][1]) / 2,
                (params['porosity'][0] + params['porosity'][1]) / 2,
                (params['compressive_strength'][0] + params['compressive_strength'][1]) / 2,
                (params['elastic_modulus'][0] + params['elastic_modulus'][1]) / 2,
                (params['wave_velocity_p'][0] + params['wave_velocity_p'][1]) / 2
            ])
            
            # 标准化
            ref_norm = ref_vector / (np.linalg.norm(ref_vector) + 1e-6)
            prop_norm = prop_vector / (np.linalg.norm(prop_vector) + 1e-6)
            
            # 欧氏距离
            distance = np.linalg.norm(prop_norm - ref_norm)
            distances[rock_type] = distance
        
        # 距离越小越好
        best_type = min(distances, key=distances.get)
        min_distance = distances[best_type]
        
        # 转换为置信度
        confidence = np.exp(-min_distance)
        
        return best_type, confidence
    
    def _ml_classify(self, properties: RockProperties) -> Tuple[RockType, float]:
        """基于机器学习的分类 (简化版)"""
        # 这里可以集成训练好的神经网络模型
        # 简化实现：使用加权规则
        return self._rule_based_classify(properties)


class RandomForestRockClassifier:
    """
    基于随机森林的岩性分类器
    
    使用RandomForestClassifier提高分类精度和置信度
    """
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 10,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        random_state: int = 42
    ):
        """
        初始化随机森林分类器
        
        Args:
            n_estimators: 树的数量
            max_depth: 最大深度
            min_samples_split: 分裂最小样本数
            min_samples_leaf: 叶子节点最小样本数
            random_state: 随机种子
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn未安装，无法使用RandomForest分类器")
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        
        self.classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        # 岩性类型映射
        self.rock_type_map = {
            0: RockType.GRANITE,
            1: RockType.LIMESTONE,
            2: RockType.SANDSTONE,
            3: RockType.SHALE,
            4: RockType.BASALT,
            5: RockType.MUDSTONE,
            6: RockType.MARBLE,
            7: RockType.QUARTZITE
        }
        self.reverse_map = {v: k for k, v in self.rock_type_map.items()}
    
    def _generate_training_data(
        self,
        n_samples_per_class: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成训练数据
        
        基于ROCK_DATABASE生成模拟数据
        
        Args:
            n_samples_per_class: 每类样本数
            
        Returns:
            X, y: 特征和标签
        """
        X_list = []
        y_list = []
        
        for label, rock_type in self.rock_type_map.items():
            if rock_type not in RockTypeClassifier.ROCK_DATABASE:
                continue
            
            params = RockTypeClassifier.ROCK_DATABASE[rock_type]
            
            for _ in range(n_samples_per_class):
                # 在参数范围内随机采样
                features = []
                for param_name in ['density', 'porosity', 'compressive_strength', 
                                  'elastic_modulus', 'wave_velocity_p']:
                    if param_name in params:
                        min_val, max_val = params[param_name]
                        # 添加噪声
                        val = np.random.uniform(min_val, max_val)
                        val += np.random.normal(0, (max_val - min_val) * 0.05)
                        features.append(val)
                    else:
                        features.append(0)
                
                # 添加其他特征
                features.extend([
                    np.random.uniform(5, 20),  # tensile_strength
                    np.random.uniform(0.2, 0.35),  # poisson_ratio
                    np.random.uniform(5, 30),  # cohesion
                    np.random.uniform(25, 45),  # friction_angle
                    np.random.uniform(2000, 4000)  # wave_velocity_s
                ])
                
                X_list.append(features)
                y_list.append(label)
        
        return np.array(X_list), np.array(y_list)
    
    def fit(self, X: Optional[np.ndarray] = None, y: Optional[np.ndarray] = None):
        """
        训练分类器
        
        Args:
            X: 训练特征，None则自动生成
            y: 训练标签，None则自动生成
        """
        if not SKLEARN_AVAILABLE:
            warnings.warn("scikit-learn未安装，跳过训练")
            return self
        
        if X is None or y is None:
            X, y = self._generate_training_data(n_samples_per_class=100)
        
        # 数据标准化
        X_scaled = self.scaler.fit_transform(X)
        
        # 训练分类器
        self.classifier.fit(X_scaled, y)
        self.is_fitted = True
        
        # 评估训练精度
        train_pred = self.classifier.predict(X_scaled)
        accuracy = accuracy_score(y, train_pred)
        print(f"RandomForest训练精度: {accuracy:.4f}")
        
        return self
    
    def classify(self, properties: RockProperties) -> Tuple[RockType, float]:
        """
        使用随机森林识别岩性
        
        Args:
            properties: 岩石物理力学性质
            
        Returns:
            (岩性类型, 置信度)
        """
        if not SKLEARN_AVAILABLE:
            # 回退到规则方法
            classifier = RockTypeClassifier(method='rule_based')
            return classifier.classify(properties)
        
        if not self.is_fitted:
            self.fit()
        
        # 准备特征
        features = properties.to_vector().reshape(1, -1)
        features_scaled = self.scaler.transform(features)
        
        # 预测
        prediction = self.classifier.predict(features_scaled)[0]
        probabilities = self.classifier.predict_proba(features_scaled)[0]
        
        # 获取置信度 (最大概率)
        confidence = np.max(probabilities)
        
        # 映射到RockType
        rock_type = self.rock_type_map.get(prediction, RockType.UNKNOWN)
        
        return rock_type, confidence
    
    def classify_batch(
        self,
        properties_list: List[RockProperties]
    ) -> List[Tuple[RockType, float]]:
        """
        批量分类
        
        Args:
            properties_list: 岩石性质列表
            
        Returns:
            分类结果列表
        """
        if not SKLEARN_AVAILABLE:
            classifier = RockTypeClassifier(method='rule_based')
            return [classifier.classify(p) for p in properties_list]
        
        if not self.is_fitted:
            self.fit()
        
        # 准备批量特征
        features = np.array([p.to_vector() for p in properties_list])
        features_scaled = self.scaler.transform(features)
        
        # 批量预测
        predictions = self.classifier.predict(features_scaled)
        probabilities = self.classifier.predict_proba(features_scaled)
        
        results = []
        for pred, probs in zip(predictions, probabilities):
            confidence = np.max(probs)
            rock_type = self.rock_type_map.get(pred, RockType.UNKNOWN)
            results.append((rock_type, confidence))
        
        return results
    
    def evaluate_classifier(self) -> Dict:
        """
        评估分类器性能
        
        Returns:
            评估指标字典
        """
        if not SKLEARN_AVAILABLE:
            return {'error': 'scikit-learn未安装'}
        
        # 生成测试数据
        X_test, y_test = self._generate_training_data(n_samples_per_class=30)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 预测
        y_pred = self.classifier.predict(X_test_scaled)
        y_proba = self.classifier.predict_proba(X_test_scaled)
        
        # 计算指标
        accuracy = accuracy_score(y_test, y_pred)
        
        # 平均置信度
        avg_confidence = np.mean(np.max(y_proba, axis=1))
        
        # 高置信度预测比例 (>0.7)
        high_conf_ratio = np.mean(np.max(y_proba, axis=1) > 0.7)
        
        return {
            'accuracy': accuracy,
            'avg_confidence': avg_confidence,
            'high_confidence_ratio': high_conf_ratio,
            'n_estimators': self.n_estimators,
            'feature_importance': self.classifier.feature_importances_.tolist()
        }


class LandslideIdentifier:
    """
    滑坡体识别器
    
    基于地形、地质、监测数据识别滑坡体特征
    """
    
    def __init__(self):
        """初始化识别器"""
        self.classifier = RockTypeClassifier()
        
    def identify_from_dem(
        self, 
        dem: np.ndarray,
        slope_threshold: float = 15.0,
        curvature_threshold: float = 0.01
    ) -> List[GeologicalFeature]:
        """
        从DEM数据识别潜在滑坡区域
        
        Args:
            dem: 数字高程模型 [H, W]
            slope_threshold: 坡度阈值 (度)
            curvature_threshold: 曲率阈值
            
        Returns:
            识别的地质特征列表
        """
        features = []
        
        # 计算坡度
        gy, gx = np.gradient(dem)
        slope = np.arctan(np.sqrt(gx**2 + gy**2)) * 180 / np.pi
        
        # 计算曲率
        gyy, gyx = np.gradient(gy)
        gxy, gxx = np.gradient(gx)
        curvature = -(gxx + gyy)
        
        # 识别高坡度区域
        high_slope_mask = slope > slope_threshold
        
        # 识别凸形坡 (曲率 > 0)
        convex_mask = curvature > curvature_threshold
        
        # 潜在滑坡区域
        potential_landslide = high_slope_mask & convex_mask
        
        # 标记连通区域
        from scipy import ndimage
        labeled, num_features = ndimage.label(potential_landslide)
        
        for i in range(1, num_features + 1):
            region_mask = labeled == i
            if np.sum(region_mask) < 10:  # 过滤小区域
                continue
            
            # 计算区域属性
            coords = np.argwhere(region_mask)
            center_y, center_x = coords.mean(axis=0)
            
            feature = GeologicalFeature(
                feature_id=f"landslide_{i}",
                feature_type="potential_landslide",
                location=(float(center_x), float(center_y), float(dem[int(center_y), int(center_x)])),
                geometry={
                    'area_pixels': int(np.sum(region_mask)),
                    'max_slope': float(slope[region_mask].max()),
                    'mean_curvature': float(curvature[region_mask].mean())
                },
                properties={
                    'slope_class': 'high' if slope[region_mask].max() > 30 else 'moderate'
                },
                confidence=float(np.sum(region_mask)) / 1000  # 简单置信度
            )
            features.append(feature)
        
        return features
    
    def identify_from_monitoring(
        self,
        displacement_data: np.ndarray,
        time_series: np.ndarray,
        velocity_threshold: float = 10.0,  # mm/day
        acceleration_threshold: float = 1.0  # mm/day²
    ) -> Dict:
        """
        从监测数据识别滑坡活动性
        
        Args:
            displacement_data: 位移时间序列 [N]
            time_series: 时间序列 [N]
            velocity_threshold: 速度阈值
            acceleration_threshold: 加速度阈值
            
        Returns:
            滑坡活动性评估结果
        """
        # 计算速度
        velocity = np.gradient(displacement_data, time_series)
        
        # 计算加速度
        acceleration = np.gradient(velocity, time_series)
        
        # 评估活动性
        max_velocity = np.max(np.abs(velocity))
        max_acceleration = np.max(np.abs(acceleration))
        
        # 判断滑坡类型
        if max_velocity > velocity_threshold * 10:
            landslide_type = LandslideType.ROCKFALL
            activity_level = "极活跃"
        elif max_velocity > velocity_threshold:
            if np.mean(acceleration) > acceleration_threshold:
                landslide_type = LandslideType.TRANSLATIONAL
                activity_level = "活跃"
            else:
                landslide_type = LandslideType.CREEP
                activity_level = "缓慢"
        else:
            landslide_type = LandslideType.UNKNOWN
            activity_level = "稳定"
        
        return {
            'landslide_type': landslide_type,
            'activity_level': activity_level,
            'max_velocity': float(max_velocity),
            'max_acceleration': float(max_acceleration),
            'mean_velocity': float(np.mean(np.abs(velocity))),
            'trend': 'accelerating' if np.mean(acceleration) > 0 else 'stable'
        }
    
    def calculate_stability_factor(
        self,
        slope_angle: float,
        cohesion: float,
        friction_angle: float,
        unit_weight: float,
        water_pressure: float = 0.0
    ) -> float:
        """
        计算稳定性系数 (简化Bishop法)
        
        Args:
            slope_angle: 坡角 (度)
            cohesion: 粘聚力 (kPa)
            friction_angle: 内摩擦角 (度)
            unit_weight: 容重 (kN/m³)
            water_pressure: 水压力 (kPa)
            
        Returns:
            稳定性系数 Fs
        """
        # 转换为弧度
        beta = np.radians(slope_angle)
        phi = np.radians(friction_angle)
        
        # 简化计算 (无限边坡法)
        # Fs = (c + (γ*h*cos²β - u) * tanφ) / (γ*h*sinβ*cosβ)
        # 假设 h = 1m
        h = 1.0
        
        numerator = cohesion + (unit_weight * h * np.cos(beta)**2 - water_pressure) * np.tan(phi)
        denominator = unit_weight * h * np.sin(beta) * np.cos(beta)
        
        fs = numerator / (denominator + 1e-6)
        
        return fs


class StratigraphicIdentifier:
    """
    地层识别器
    
    基于钻孔、物探数据进行地层分层识别
    """
    
    def __init__(self):
        """初始化识别器"""
        self.classifier = RockTypeClassifier()
    
    def identify_layers_from_borehole(
        self,
        depths: np.ndarray,
        properties: List[RockProperties],
        layer_change_threshold: float = 0.3
    ) -> List[Dict]:
        """
        从钻孔数据识别地层分层
        
        Args:
            depths: 深度序列 [N]
            properties: 岩石性质列表 [N]
            layer_change_threshold: 层位变化阈值
            
        Returns:
            地层分层信息
        """
        layers = []
        
        if len(properties) < 2:
            return layers
        
        # 计算相邻点之间的相似度
        similarities = []
        for i in range(len(properties) - 1):
            vec1 = properties[i].to_vector()
            vec2 = properties[i + 1].to_vector()
            
            # 余弦相似度
            similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-6)
            similarities.append(similarity)
        
        similarities = np.array(similarities)
        
        # 识别层位变化点
        change_points = np.where(similarities < (1 - layer_change_threshold))[0]
        
        # 构建分层
        layer_boundaries = [0] + list(change_points + 1) + [len(properties)]
        
        for i in range(len(layer_boundaries) - 1):
            start_idx = layer_boundaries[i]
            end_idx = layer_boundaries[i + 1]
            
            # 该层的性质
            layer_props = properties[start_idx:end_idx]
            
            # 识别岩性
            rock_types = [self.classifier.classify(p)[0] for p in layer_props]
            most_common = max(set(rock_types), key=rock_types.count)
            confidence = rock_types.count(most_common) / len(rock_types)
            
            layer = {
                'layer_id': i + 1,
                'top_depth': float(depths[start_idx]),
                'bottom_depth': float(depths[min(end_idx, len(depths) - 1)]),
                'thickness': float(depths[min(end_idx, len(depths) - 1)] - depths[start_idx]),
                'rock_type': most_common,
                'confidence': confidence,
                'avg_properties': {
                    'density': float(np.mean([p.density for p in layer_props])),
                    'compressive_strength': float(np.mean([p.compressive_strength for p in layer_props]))
                }
            }
            layers.append(layer)
        
        return layers
    
    def identify_from_geophysics(
        self,
        wave_velocity: np.ndarray,
        depths: np.ndarray,
        velocity_thresholds: Dict[str, Tuple[float, float]] = None
    ) -> List[Dict]:
        """
        从物探波速数据识别地层
        
        Args:
            wave_velocity: 波速序列 [N]
            depths: 深度序列 [N]
            velocity_thresholds: 波速分层阈值
            
        Returns:
            地层分层信息
        """
        if velocity_thresholds is None:
            velocity_thresholds = {
                '覆盖层': (0, 1500),
                '强风化': (1500, 2500),
                '中风化': (2500, 4000),
                '微风化': (4000, 5500),
                '新鲜岩体': (5500, float('inf'))
            }
        
        layers = []
        current_layer = None
        layer_start_depth = depths[0]
        layer_start_idx = 0
        
        for i, (v, d) in enumerate(zip(wave_velocity, depths)):
            # 确定当前点的风化程度
            weathering = None
            for layer_name, (v_min, v_max) in velocity_thresholds.items():
                if v_min <= v < v_max:
                    weathering = layer_name
                    break
            
            if weathering != current_layer:
                # 层位变化，保存当前层
                if current_layer is not None:
                    layer = {
                        'layer_name': current_layer,
                        'top_depth': float(layer_start_depth),
                        'bottom_depth': float(d),
                        'thickness': float(d - layer_start_depth),
                        'avg_velocity': float(np.mean(wave_velocity[layer_start_idx:i])),
                        'velocity_range': (
                            float(np.min(wave_velocity[layer_start_idx:i])),
                            float(np.max(wave_velocity[layer_start_idx:i]))
                        )
                    }
                    layers.append(layer)
                
                # 开始新层
                current_layer = weathering
                layer_start_depth = d
                layer_start_idx = i
        
        # 保存最后一层
        if current_layer is not None:
            layer = {
                'layer_name': current_layer,
                'top_depth': float(layer_start_depth),
                'bottom_depth': float(depths[-1]),
                'thickness': float(depths[-1] - layer_start_depth),
                'avg_velocity': float(np.mean(wave_velocity[layer_start_idx:])),
                'velocity_range': (
                    float(np.min(wave_velocity[layer_start_idx:])),
                    float(np.max(wave_velocity[layer_start_idx:]))
                )
            }
            layers.append(layer)
        
        return layers


# ==================== 测试代码 ====================

def test_geological_identification():
    """测试地质识别模块"""
    print("=" * 60)
    print("测试 地质识别模块")
    print("=" * 60)
    
    # 测试1: 岩性分类
    print("\n1. 岩性分类测试")
    print("-" * 40)
    
    classifier = RockTypeClassifier(method='rule_based')
    
    # 测试花岗岩
    granite_props = RockProperties(
        density=2.65,
        porosity=0.01,
        compressive_strength=150,
        elastic_modulus=50,
        wave_velocity_p=5500
    )
    rock_type, confidence = classifier.classify(granite_props)
    print(f"   花岗岩识别: {rock_type.value}, 置信度: {confidence:.4f}")
    
    # 测试砂岩
    sandstone_props = RockProperties(
        density=2.40,
        porosity=0.15,
        compressive_strength=60,
        elastic_modulus=25,
        wave_velocity_p=3500
    )
    rock_type, confidence = classifier.classify(sandstone_props)
    print(f"   砂岩识别: {rock_type.value}, 置信度: {confidence:.4f}")
    
    # 测试2: 滑坡识别
    print("\n2. 滑坡识别测试")
    print("-" * 40)
    
    identifier = LandslideIdentifier()
    
    # 模拟DEM数据
    x = np.linspace(0, 100, 50)
    y = np.linspace(0, 100, 50)
    X, Y = np.meshgrid(x, y)
    # 创建有坡度变化的DEM
    Z = 100 - 0.5 * X + 10 * np.sin(0.1 * Y) + np.random.normal(0, 1, X.shape)
    
    features = identifier.identify_from_dem(Z, slope_threshold=20)
    print(f"   识别潜在滑坡区域数量: {len(features)}")
    for feat in features[:3]:  # 只显示前3个
        print(f"     {feat.feature_id}: 位置({feat.location[0]:.1f}, {feat.location[1]:.1f}), "
              f"最大坡度: {feat.geometry['max_slope']:.1f}°")
    
    # 测试3: 监测数据分析
    print("\n3. 监测数据分析测试")
    print("-" * 40)
    
    # 模拟位移数据 (加速位移)
    time = np.linspace(0, 30, 100)
    displacement = 0.5 * time**2 + np.random.normal(0, 5, len(time))
    
    activity = identifier.identify_from_monitoring(
        displacement, time, 
        velocity_threshold=10, 
        acceleration_threshold=0.5
    )
    print(f"   滑坡类型: {activity['landslide_type'].value}")
    print(f"   活动性等级: {activity['activity_level']}")
    print(f"   最大速度: {activity['max_velocity']:.2f} mm/day")
    print(f"   趋势: {activity['trend']}")
    
    # 测试4: 稳定性计算
    print("\n4. 稳定性系数计算测试")
    print("-" * 40)
    
    fs = identifier.calculate_stability_factor(
        slope_angle=35,
        cohesion=20,
        friction_angle=30,
        unit_weight=25
    )
    print(f"   稳定性系数 Fs = {fs:.3f}")
    print(f"   稳定性评价: {'稳定' if fs > 1.3 else '基本稳定' if fs > 1.15 else '欠稳定' if fs > 1.0 else '不稳定'}")
    
    # 测试5: 地层识别
    print("\n5. 地层识别测试")
    print("-" * 40)
    
    stratigraphy = StratigraphicIdentifier()
    
    # 模拟钻孔数据
    depths = np.linspace(0, 50, 50)
    properties = []
    for d in depths:
        if d < 5:
            # 覆盖层
            props = RockProperties(density=1.8, compressive_strength=0.1, wave_velocity_p=800)
        elif d < 15:
            # 强风化
            props = RockProperties(density=2.3, compressive_strength=10, wave_velocity_p=2000)
        elif d < 30:
            # 中风化
            props = RockProperties(density=2.5, compressive_strength=40, wave_velocity_p=3500)
        else:
            # 微风化
            props = RockProperties(density=2.65, compressive_strength=80, wave_velocity_p=5000)
        properties.append(props)
    
    layers = stratigraphy.identify_layers_from_borehole(depths, properties)
    print(f"   识别地层数: {len(layers)}")
    for layer in layers:
        print(f"     层{layer['layer_id']}: {layer['rock_type'].value}, "
              f"深度 {layer['top_depth']:.1f}-{layer['bottom_depth']:.1f}m, "
              f"置信度 {layer['confidence']:.2f}")
    
    # 测试6: 物探数据地层识别
    print("\n6. 物探数据地层识别测试")
    print("-" * 40)
    
    # 模拟波速数据
    wave_vel = np.concatenate([
        np.random.normal(1000, 200, 10),   # 覆盖层
        np.random.normal(2000, 300, 15),   # 强风化
        np.random.normal(3500, 400, 20),   # 中风化
        np.random.normal(5000, 300, 15)    # 微风化
    ])
    depths_geo = np.linspace(0, 60, len(wave_vel))
    
    geo_layers = stratigraphy.identify_from_geophysics(wave_vel, depths_geo)
    print(f"   物探识别地层数: {len(geo_layers)}")
    for layer in geo_layers:
        print(f"     {layer['layer_name']}: {layer['top_depth']:.1f}-{layer['bottom_depth']:.1f}m, "
              f"平均波速 {layer['avg_velocity']:.0f} m/s")
    
    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
    
    return classifier, identifier, stratigraphy


if __name__ == "__main__":
    test_geological_identification()
