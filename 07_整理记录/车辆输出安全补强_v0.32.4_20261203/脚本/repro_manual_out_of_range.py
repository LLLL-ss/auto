"""Manual commands whose value lies outside the protocol range: are they sent?

The project's VehicleLink in rehearsal mode (dry run): nothing reaches any network, no log file. The commands
are typed the way the "人工指令" box of the vehicle window and `main.py vehicle send` take them. What the link
hands to the transport is then given to the project's protocol stand-in for checking.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / "01_软件" / "rural_av_sim"
sys.path.insert(0, str(APP))

from ruralav import __version__  # noqa: E402
from ruralav.config import load_config  # noqa: E402
from ruralav.vehicle import protocol  # noqa: E402
from ruralav.vehicle.link import VehicleLink  # noqa: E402
from ruralav.vehicle.simulator import SimulatedVehicle  # noqa: E402

TYPED = ("TL45", "Y300", "X999", "TR31", "tl30", "Y254", "STA", "MAN")

cfg = load_config(None, overrides={"vehicle": {"transport": {"dry_run": True}}})
link = VehicleLink(cfg, log_dir=None)
print(f"ruralav {__version__}")
link.connect()
deadline = time.monotonic() + 3.
while link.snapshot()["connection"] == "checking" and time.monotonic() < deadline:
    time.sleep(.02)
print("link:", link.snapshot()["connection_text"])
for text in TYPED:
    try:
        link.send_manual(text)
        print(f"manual {text:5s}: accepted")
    except ValueError as exc:
        print(f"manual {text:5s}: refused - {exc}")
    link.wait_idle(3.)
handed = [c.text for c in link.transport.sent if c is not protocol.STATUS_POLL][1:]     # without the connect check
link.close(1.)
print("handed to the transport (dry run):", handed)
vehicle = SimulatedVehicle()
for i, text in enumerate(handed):
    vehicle.handle(text, float(i))
print("protocol check of the simulated vehicle:", vehicle.violations or "no violations")
try:
    protocol.steer(45)
except ValueError as exc:
    print("for comparison, the automatic path: protocol.steer(45) -> ValueError:", exc)
