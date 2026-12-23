"""Process group ownership and per-rank device placement."""
from dataclasses import dataclass
from pathlib import Path
from datetime import timedelta
import tempfile

# 权重加载期允许先按 config 声明的 rank/world_size 构建模型（TP 分片依据），
# 待两 rank 各自完成权重装载后再初始化 HCCL；此时用显式覆盖避免 dist 未初始化报错。
_OVERRIDE = None


def set_parallel_override(rank: int, world_size: int):
    global _OVERRIDE
    _OVERRIDE = (int(rank), int(world_size))


def clear_parallel_override():
    global _OVERRIDE
    _OVERRIDE = None


@dataclass
class ParallelContext:
    rank: int
    size: int
    device: int
    backend: object
    store_dir: object = None
    owns_group: bool = False

    @classmethod
    def start(cls, config, rank):
        import torch.distributed as dist
        context = cls(rank, config.tensor_parallel_size, config.device_ids[rank], config.backend_impl)
        context.backend.set_device(context.device)
        if dist.is_initialized():
            raise RuntimeError("Each engine requires an independent process group")
        if context.size == 1:
            context.store_dir = tempfile.TemporaryDirectory(prefix="flashengine-dist-")
            rendezvous = (Path(context.store_dir.name) / "store").as_uri()
        else:
            rendezvous = f"tcp://127.0.0.1:{config.hccl_port}"
        timeout = context.backend.parallel_policy.group_timeout_s
        kwargs = {"timeout": timedelta(seconds=timeout)} if context.size > 1 and timeout else {}
        try:
            dist.init_process_group(context.backend.dist_name, rendezvous,
                                    world_size=context.size, rank=rank, **kwargs)
        except BaseException:
            if context.store_dir is not None:
                context.store_dir.cleanup()
            raise
        context.owns_group = True
        return context

def rank():
    if _OVERRIDE is not None:
        return _OVERRIDE[0]
    import torch.distributed as dist
    return dist.get_rank()

def world_size():
    if _OVERRIDE is not None:
        return _OVERRIDE[1]
    import torch.distributed as dist
    return dist.get_world_size()
