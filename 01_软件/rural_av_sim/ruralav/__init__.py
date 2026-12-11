"""乡村物流车辆行车视频：道路中线识别与转向参考角模拟软件。"""
import os

# transformers 会尝试导入 TensorFlow；本项目只用 PyTorch，关闭 TF/Flax 以免环境中损坏的 TF 导致导入失败。
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_FLAX", "0")

__version__ = "0.34.0"
