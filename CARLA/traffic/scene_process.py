"""Keep the CARLA Python API and its native traffic manager scoped to one world."""
from __future__ import annotations

import multiprocessing
import os


def _run_scene(pipe, factory, args):
    traffic = None
    try:
        traffic, initial, maps = factory(*args)
        pipe.send(('ready', (initial, maps)))
        while pipe.recv() == 'tick':
            pipe.send(('sample', traffic.sample(traffic.next_snapshot())))
        remaining = traffic.close_and_verify()
        traffic = None
        pipe.send(('closed', remaining))
    except (BrokenPipeError, EOFError):
        pass
    except Exception as error:
        pipe.send(('error', str(error)))
    finally:
        pipe.close()
        if traffic is not None:
            traffic.close()


class TrafficProcess:
    """A fresh interpreter avoids retaining the previous world's native RPC client."""

    @classmethod
    def open(cls, job, factory, *args):
        worker = cls()
        context = multiprocessing.get_context('spawn')
        worker.pipe, peer = context.Pipe()
        worker.process = context.Process(target=_run_scene, args=(peer, factory, args), daemon=True)
        worker.process.start()
        peer.close()
        try:
            if os.name == 'nt':
                job.attach_handle(worker.process.sentinel)
            initial, maps = worker._receive('ready', 60.)
            return worker, initial, maps
        except BaseException:
            worker._finish()
            raise

    def _receive(self, event, timeout):
        if not self.pipe.poll(timeout):
            raise TimeoutError(f'背景交通超时（{event}）')
        try:
            kind, payload = self.pipe.recv()
        except EOFError as exc:
            raise RuntimeError('背景交通进程已退出') from exc
        if event != kind:
            raise RuntimeError(f'背景交通出错：{payload}')
        return payload

    def next_sample(self):
        self.pipe.send('tick')
        return self._receive('sample', 10.)

    def close_and_verify(self):
        try:
            self.pipe.send('close')
            return self._receive('closed', 20.)
        finally:
            self._finish()

    def _finish(self):
        self.pipe.close()
        self.process.join(4.)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(4.)
