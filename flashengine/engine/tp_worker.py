"""Independent Ascend TP process and ordered local control channel."""
import os
import socket
import subprocess
import sys
from multiprocessing.connection import Connection


class TPWorker:
    def __init__(self, device, init_args):
        parent, child = socket.socketpair()
        fd = child.fileno()
        env = dict(os.environ, LOCAL_RANK=str(device))
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-u", "-m", "flashengine.engine.tp_worker", str(fd)],
                env=env, pass_fds=(fd,))
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.connection = Connection(parent.detach())
        try:
            self.connection.send(init_args)
        except BaseException:
            self.terminate()
            self.join(5)
            self.connection.close()
            raise

    @property
    def pid(self):
        return self.process.pid

    def ready(self, timeout=90):
        if not self.connection.poll(timeout):
            raise TimeoutError(f"TP worker {self.pid} did not initialize")
        status, detail = self.connection.recv()
        if status != "ready":
            raise RuntimeError(f"TP worker {self.pid}: {detail}")

    def is_alive(self):
        return self.process.poll() is None

    def join(self, timeout=None):
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return
        self.connection.close()

    def terminate(self):
        if self.is_alive():
            self.process.terminate()


def main():
    connection = Connection(int(sys.argv[1]))
    try:
        from flashengine.npu_bootstrap import npu_device_initialized
        expected_device = int(os.environ["LOCAL_RANK"])
        if npu_device_initialized() != expected_device:
            raise RuntimeError(f"NPU bootstrap failed for device {expected_device}")
        model, kwargs, shm_name, port, rank = connection.recv()
        from flashengine.engine.llm_engine import _tp_worker_run, _worker_config
        # Build Config before ready so rank0 and rank1 enter HCCL/model loading
        # together; main spawns workers before its own Config build.
        config = _worker_config(model, kwargs, shm_name, port, rank)
        connection.send(("ready", rank))
        _tp_worker_run(config, rank, connection)
    except BaseException as exc:
        try:
            connection.send(("error", repr(exc)))
        except (OSError, EOFError):
            pass
        raise
    finally:
        connection.close()


if __name__ == "__main__":
    main()
