# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules, copy_metadata

project = Path(SPECPATH).parent
metadata = []
for name in ("ultralytics", "lapx", "scipy", "pandas", "matplotlib", "opencv-python-headless"):
    try:
        metadata += copy_metadata(name)
    except Exception:
        pass
a = Analysis(
    [str(project / "packaging" / "desktop_entry.py")],
    pathex=[str(project)],
    binaries=[], datas=metadata + [(str(project / "ruralav/gui/icons/checkbox-checked.svg"), "ruralav/gui/icons")],
    hiddenimports=["ruralav.gui.app", "ruralav.export", "lap", "ultralytics.nn.tasks",
                   "transformers.models.segformer.configuration_segformer",
                   "transformers.models.segformer.modeling_segformer"]
                  + collect_submodules("ultralytics.nn.modules") + collect_submodules("ultralytics.trackers"),
    hookspath=[str(project / "packaging" / "hooks")],
    runtime_hooks=[str(project / "packaging" / "hooks" / "runtime_torch_first.py")],
    excludes=["tensorflow", "keras", "jax", "jaxlib", "flax", "tensorboard", "torchaudio",
              "onnxruntime", "onnx", "IPython", "notebook", "jupyterlab", "tkinter", "pytest",
              "PyQt6", "PySide6", "PySide2", "gradio", "streamlit", "boto3", "dask", "numba"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="自动驾驶视频分析",
          debug=False, bootloader_ignore_signals=False, strip=False, upx=False,
          console=False, disable_windowed_traceback=False, contents_directory="运行依赖")
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="AutoDrive")
