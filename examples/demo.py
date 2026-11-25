from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adapterblend.demo import build_demo_service, demo_batch


service = build_demo_service()
print(json.dumps([item.as_payload() for item in service.execute(demo_batch())], indent=2))
