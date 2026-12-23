"""Test configuration — configure sys.path for test discovery."""

import os
import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
# Keep application imports offline even on machines without a cached report font.
os.environ.setdefault("FONT_PATH", str(_project_root / "tests" / "fixtures" / "DejaVuSans.ttf"))

if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
