#!/usr/bin/env python3
"""
地质灾害监测预警系统 - 桌面应用程序启动脚本
Geological Hazard Monitoring and Early Warning System - Desktop App Launcher

Phase 3: PyQt5 GUI 启动入口

使用方法:
    python start_desktop.py

要求:
    - PyQt5
    - numpy
    - pandas
    - matplotlib
    - scipy
    - torch
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 检查依赖
def check_dependencies():
    """检查必要的依赖"""
    missing = []
    
    try:
        import PyQt5
    except ImportError:
        missing.append("PyQt5")
        
    try:
        import numpy
    except ImportError:
        missing.append("numpy")
        
    try:
        import pandas
    except ImportError:
        missing.append("pandas")
        
    try:
        import matplotlib
    except ImportError:
        missing.append("matplotlib")
        
    try:
        import scipy
    except ImportError:
        missing.append("scipy")
        
    try:
        import torch
    except ImportError:
        missing.append("torch")
        
    if missing:
        print("=" * 70)
        print("错误: 缺少必要的依赖包")
        print("=" * 70)
        print("\n请安装以下包:")
        for pkg in missing:
            print(f"  - {pkg}")
        print("\n安装命令:")
        print(f"  pip install {' '.join(missing)}")
        print("=" * 70)
        return False
        
    return True

# 检查项目结构
def check_project_structure():
    """检查项目结构是否完整"""
    required_files = [
        "desktop_app/main.py",
        "desktop_app/widgets/data_tab.py",
        "desktop_app/widgets/training_tab.py",
        "desktop_app/widgets/prediction_tab.py",
        "desktop_app/widgets/visualization_tab.py",
        "desktop_app/widgets/report_tab.py",
        "desktop_app/utils/worker_threads.py",
        "desktop_app/assets/style.qss",
        "core/config.py",
        "core/ensemble_predictor.py",
        "core/spatial_awareness_system.py"
    ]
    
    missing_files = []
    for file in required_files:
        if not (project_root / file).exists():
            missing_files.append(file)
            
    if missing_files:
        print("=" * 70)
        print("错误: 项目结构不完整")
        print("=" * 70)
        print("\n缺少以下文件:")
        for f in missing_files:
            print(f"  - {f}")
        print("=" * 70)
        return False
        
    return True

def main():
    """主函数"""
    print("=" * 70)
    print("地质灾害监测预警系统 - 桌面应用程序")
    print("Geological Hazard Monitoring and Early Warning System")
    print("Phase 3: PyQt5 GUI")
    print("=" * 70)
    
    # 检查依赖
    if not check_dependencies():
        sys.exit(1)
        
    print("\n✓ 依赖检查通过")
    
    # 检查项目结构
    if not check_project_structure():
        sys.exit(1)
        
    print("✓ 项目结构检查通过")
    
    # 导入并启动主程序
    try:
        from desktop_app.main import main as app_main
        print("✓ 主程序导入成功")
        print("\n正在启动应用程序...")
        print("=" * 70)
        
        app_main()
        
    except Exception as e:
        print("=" * 70)
        print("错误: 启动应用程序失败")
        print("=" * 70)
        print(f"\n错误信息: {str(e)}")
        import traceback
        print("\n详细错误信息:")
        traceback.print_exc()
        print("=" * 70)
        sys.exit(1)

if __name__ == "__main__":
    main()
