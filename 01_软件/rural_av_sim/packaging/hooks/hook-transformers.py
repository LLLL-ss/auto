"""Collect the installed dependencies used by the local SegFormer model."""
from PyInstaller.utils.hooks import copy_metadata

datas = []
for package in ("transformers", "torch", "torchvision", "numpy", "tokenizers", "huggingface-hub",
                "safetensors", "tqdm", "regex", "requests", "packaging", "filelock", "pyyaml", "pillow"):
    datas += copy_metadata(package)
hiddenimports = ["transformers.models.segformer.configuration_segformer", "transformers.models.segformer.modeling_segformer"]
module_collection_mode = "pyz+py"
