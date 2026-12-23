"""车载服务端入口：python run.py（加 --sim 为模拟车辆，--help 查看全部选项）。"""
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "vendor"))     # 随附的 pyserial：车载电脑不用联网安装

if sys.version_info < (3, 8):
    print("需要 Python 3.8 或更高版本（Windows 10 推荐 3.8.10 或 3.11，32 位或 64 位都行）")
    sys.exit(2)

from patch_host import launch  # noqa: E402

if __name__ == "__main__":
    sys.exit(launch(Path(HERE), sys.argv[1:]))
