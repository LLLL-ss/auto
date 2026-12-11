"""Reproduce: the front-end process dies without sending an error (killed, driver crash).

The pipeline falls back to single-process operation only on FrontEndError. Which exception does the
parent-side handle raise in each place where it talks to the dead process?

Run from 01_软件/rural_av_sim:  python <this file>
"""
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))


def dies_on_first_frame(conn):
    conn.send(("ready", None))
    conn.recv()
    os._exit(1)


def dies_when_idle(conn):
    conn.send(("ready", None))
    os._exit(1)


def handle(target):
    from ruralav.frontend_process import FrontEndProcess
    from ruralav.perception.wiper import WiperObservation

    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=target, args=(child,), daemon=True)
    process.start()
    child.close()
    front = FrontEndProcess.__new__(FrontEndProcess)
    front.conn, front.process = parent, process
    front.ready, front.motion, front.pending, front.start_timeout = False, False, None, 30.
    front.frame = np.zeros((2, 4, 3), np.uint8)
    front._empty_mask = np.zeros((2, 4), np.uint8)
    front._observation = WiperObservation
    return front


def outcome(action) -> str:
    from ruralav.frontend_process import FrontEndError

    try:
        action()
    except FrontEndError as exc:
        return f"FrontEndError({exc}) -> the pipeline falls back to one process"
    except Exception as exc:                    # noqa: BLE001
        return f"{type(exc).__name__}({exc}) -> NOT a FrontEndError: playback / export fails"
    return "no exception"


def main():
    image = np.ones((2, 4, 3), np.uint8)

    front = handle(dies_on_first_frame)
    job = front.submit(image, 0.)
    print("dies while working on a frame, result():", outcome(job.result))
    front.process.join(5)

    front = handle(dies_on_first_frame)
    job = front.submit(image, 0.)
    front.process.join(5)                       # already gone when the result is read
    print("died before the result is read, result():", outcome(job.result))

    front = handle(dies_when_idle)
    front.wait_ready()
    front.process.join(5)
    print("dies while idle, submit():              ", outcome(lambda: front.submit(image, 0.)))

    front = handle(dies_when_idle)
    front.wait_ready()
    front.process.join(5)
    print("dies while idle, reset():               ", outcome(front.reset))


if __name__ == "__main__":
    main()
