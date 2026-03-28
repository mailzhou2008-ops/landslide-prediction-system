#!/usr/bin/env python3
"""
验证所有Phase 1核心算法模块是否可以正确导入
"""

import sys

def test_imports():
    """测试所有模块导入"""
    errors = []
    
    # 1. VBMC模型
    try:
        from core.models.vbmc_model import VBMCModel
        print("✓ VBMC模型 (变分贝叶斯蒙特卡洛) - 导入成功")
    except Exception as e:
        errors.append(("VBMC模型", str(e)))
        print(f"✗ VBMC模型 - 导入失败: {e}")
    
    # 2. CFGM模型
    try:
        from core.models.cfgm_model import CFGMModel, CFGMEnsemble
        print("✓ CFGM模型 (分数阶灰色模型) - 导入成功")
    except Exception as e:
        errors.append(("CFGM模型", str(e)))
        print(f"✗ CFGM模型 - 导入失败: {e}")
    
    # 3. FGM模型
    try:
        from core.models.fgm_model import FGMModel, FuzzyNumber
        print("✓ FGM模型 (模糊灰色模型) - 导入成功")
    except Exception as e:
        errors.append(("FGM模型", str(e)))
        print(f"✗ FGM模型 - 导入失败: {e}")
    
    # 4. D-S证据理论
    try:
        from core.fusion.ds_evidence_theory import DempsterShaferFusion, Evidence, LandslideDSEWAS
        print("✓ D-S证据理论 - 导入成功")
    except Exception as e:
        errors.append(("D-S证据理论", str(e)))
        print(f"✗ D-S证据理论 - 导入失败: {e}")
    
    # 5. 地质识别
    try:
        from core.spatial.geological_identification import (
            RockTypeClassifier, LandslideIdentifier, StratigraphicIdentifier,
            RockProperties, RockType
        )
        print("✓ 地质识别模块 - 导入成功")
    except Exception as e:
        errors.append(("地质识别", str(e)))
        print(f"✗ 地质识别 - 导入失败: {e}")
    
    # 6. 约束随机场
    try:
        from core.spatial.constrained_random_field import (
            ConstrainedRandomField, AnisotropicRandomField,
            SquaredExponentialCovariance, ExponentialCovariance
        )
        print("✓ 约束随机场 - 导入成功")
    except Exception as e:
        errors.append(("约束随机场", str(e)))
        print(f"✗ 约束随机场 - 导入失败: {e}")
    
    # 7. 协同克里金
    try:
        from core.spatial.cokriging_interpolator import (
            CokrigingInterpolator, OrdinaryKriging, VariogramFitter,
            SphericalVariogram, ExponentialVariogram
        )
        print("✓ 协同克里金插值 - 导入成功")
    except Exception as e:
        errors.append(("协同克里金", str(e)))
        print(f"✗ 协同克里金 - 导入失败: {e}")
    
    # 8. 贝叶斯网络
    try:
        from core.spatial.bayesian_network import (
            BayesianNetwork, LandslideRiskBN, Node
        )
        print("✓ 贝叶斯网络 - 导入成功")
    except Exception as e:
        errors.append(("贝叶斯网络", str(e)))
        print(f"✗ 贝叶斯网络 - 导入失败: {e}")
    
    # 9. DREAM_ZS优化器
    try:
        from core.spatial.dream_zs_optimizer import (
            DREAMZSOptimizer, DREAMZSConfig, MultiObjectiveDREAMZS
        )
        print("✓ DREAM_(ZS)优化器 - 导入成功")
    except Exception as e:
        errors.append(("DREAM_ZS优化器", str(e)))
        print(f"✗ DREAM_ZS优化器 - 导入失败: {e}")
    
    print("\n" + "="*60)
    if errors:
        print(f"导入完成: {9-len(errors)}/9 成功")
        print("\n失败的模块:")
        for name, error in errors:
            print(f"  - {name}: {error}")
        return 1
    else:
        print("所有9个模块导入成功!")
        return 0

if __name__ == "__main__":
    sys.exit(test_imports())
