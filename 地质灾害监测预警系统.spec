# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['desktop_app/main.py'],
    pathex=[],
    binaries=[],
    datas=[('desktop_app/assets', 'desktop_app/assets')],
    hiddenimports=['PyQt5', 'torch', 'scipy', 'sklearn', 'sklearn.metrics', 'sklearn.preprocessing', 'sklearn.model_selection', 'numpy', 'pandas', 'matplotlib', 'matplotlib.backends.backend_qt5agg', 'PyQt5.QtCore', 'PyQt5.QtGui', 'PyQt5.QtWidgets'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='地质灾害监测预警系统',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
