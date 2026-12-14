"""Start a loopback CARLA test adapter and park when the runner requests shutdown."""
from __future__ import annotations

import _thread
import argparse
import re
import sys
import threading
import time

from acceptance import BASE, PROJECT


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--spawn', type=int, default=83)
    parser.add_argument('--local-lane', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run):
        parser.error('Invalid run id')
    capture = BASE / 'rgb' / f'live-{args.run}'
    if not capture.is_dir() or any(capture.iterdir()):
        raise RuntimeError(f'Expected a new, empty capture directory at {capture}')
    sys.path.insert(0, str(PROJECT / '车载服务端'))
    from vserver.app import main

    def stop_on_request():
        while not (capture / 'stop').exists():
            time.sleep(.2)
        _thread.interrupt_main()

    threading.Thread(target=stop_on_request, daemon=True).start()
    return main(['--carla', '--carla-spawn-index', str(args.spawn), '--carla-capture-dir', str(capture),
                 '--no-browser', *(['--carla-local-lane'] if args.local_lane else [])])


if __name__ == '__main__':
    raise SystemExit(run())
