"""Initialize torch before PyInstaller's Qt runtime hook imports QtCore."""
import os
import sys

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = sys.stdout

import torch  # noqa: E402,F401
