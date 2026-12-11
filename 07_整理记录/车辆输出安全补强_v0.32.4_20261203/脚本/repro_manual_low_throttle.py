"""A manual throttle command one key away from the intended one: is it sent?

AT+Yn: the smaller the value, the more throttle. Y15 for Y150 is in the protocol range (0-254), so the range
check does not catch it. The protocol asks for a value above 140 when starting, and the automatic output never
goes below it.

The project's VehicleLink in rehearsal mode (dry run): nothing reaches any network, no log file. What the link
hands to the transport is then given to the project's protocol stand-in, which stands still at that moment.

    python repro_manual_low_throttle.py              the project tree this script belongs to
    set RURALAV_TREE=<...\\01_软件\\rural_av_sim>      another copy of the software (the tree before the change)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

APP = Path(os.environ.get("RURALAV_TREE") or Path(__file__).resolve().parents[3] / "01_软件" / "rural_av_sim")
sys.path.insert(0, str(APP))

import ruralav  # noqa: E402
from ruralav.config import load_config  # noqa: E402
from ruralav.vehicle import protocol  # noqa: E402
from ruralav.vehicle.link import VehicleLink  # noqa: E402
from ruralav.vehicle.simulator import SimulatedVehicle  # noqa: E402

TYPED = ("D249", "C200", "Y15", "Y1", "Y140", "Y141", "Y150", "!Y15")

cfg = load_config(None, overrides={"vehicle": {"transport": {"dry_run": True}}})
link = VehicleLink(cfg, log_dir=None)
print(f"ruralav {ruralav.__version__} from {Path(ruralav.__file__).resolve().parents[1]}")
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
    vehicle.handle(text, i * .2)        # typed in quick succession: the vehicle has hardly moved yet
print("protocol check of the simulated vehicle:", vehicle.violations or "no violations")
print("the simulated vehicle afterwards:", vehicle.status())
