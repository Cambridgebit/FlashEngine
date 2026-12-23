"""Local worker lifecycle and control-plane dispatch."""
def spawn_socket_workers(tensor_parallel_size, device_ids, model, config_kwargs,
                         shm_name, hccl_port, processes, events):
    """Spawn Ascend TP worker subprocesses without waiting for readiness.

    Called before the main process builds its Config so worker interpreter /
    torch_npu imports overlap main backend initialization; each worker builds
    its own Config before signalling ready, keeping both ranks aligned for
    HCCL init and model loading.
    """
    from flashengine.engine.tp_worker import TPWorker
    for rank in range(1, int(tensor_parallel_size)):
        proc = TPWorker(device_ids[rank], (
            model, config_kwargs, shm_name, hccl_port, rank))
        processes.append(proc)
        events.append(proc.connection)


def wait_socket_workers(processes, timeout=180):
    for proc in processes:
        proc.ready(timeout)


def start_workers(config, model, config_kwargs, target, processes, events):
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    transport = config.backend_impl.parallel_policy.transport
    if transport == "socket":
        spawn_socket_workers(
            config.tensor_parallel_size, config.device_ids, model,
            config_kwargs, config.shm_name, config.hccl_port, processes, events)
        wait_socket_workers(processes)
        return
    for rank in range(1, config.tensor_parallel_size):
        if transport == "shared_memory":
            event = ctx.Event()
            proc = ctx.Process(target=target, args=(config, rank, event))
            proc.start()
        else:
            raise ValueError(f"Unknown TP transport: {transport}")
        processes.append(proc)
        events.append(event)

def socket_loop(conn, runner):
    while True:
        name, args = conn.recv()
        try:
            result = getattr(runner, name)(*args)
            conn.send(("ok", result))
        except BaseException as exc:
            conn.send(("error", repr(exc)))
            raise
        if name == "exit":
            return

def dispatch_socket(connections, name, args, local, validate_result=None, timeout=180, reduce_result=None):
    connections = tuple(connections)
    for conn in connections:
        conn.send((name, args))
    result = local(*args)
    rank_results = [result]
    for conn in connections:
        if not conn.poll(timeout):
            raise TimeoutError(f"TP worker timed out: {name}")
        status, remote = conn.recv()
        if status != "ok":
            raise RuntimeError(f"TP worker {name}: {remote}")
        if validate_result is not None:
            validate_result(name, result, remote)
        rank_results.append(remote)
    return reduce_result(rank_results) if reduce_result is not None else result

def validate_committed_tokens(name, local, remote):
    if name in ("run_prefill_spec", "spec_round", "context_limited_spec_round") and remote != local:
        raise RuntimeError("TP speculative ranks disagree on committed token IDs")
