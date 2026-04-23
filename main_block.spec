# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files

datas = []
datas += collect_data_files('spectrum')
datas += collect_data_files('nolds')

# Add the silero-vad directory and all its contents
silero_vad_path = 'src/static/silero-vad'
if os.path.exists(silero_vad_path):
    datas.append((silero_vad_path, 'src/static/silero-vad'))

onnx_model_path = 'src/static/silero-vad/snakers4_silero-vad_master/files/silero_vad.onnx'
if os.path.exists(onnx_model_path):
    datas.append((onnx_model_path, 'src/static/silero-vad/snakers4_silero-vad_master/files'))


a = Analysis(
    ['src\\main_block.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=['multiprocessing', 'PyQt5.sip', 'PyQt5.QtCore', 'PyQt5.QtWidgets',
    'onnxruntime', 'onnxruntime.capi._pybind_state', 'torch', 'torchaudio'],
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
    name='main_block',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['meeting_icon2.ico'],
)
