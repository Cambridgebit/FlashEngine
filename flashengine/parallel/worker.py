"""Local worker lifecycle and control-plane dispatch."""
def start_workers(config, model, config_kwargs, target, processes, events):
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    transport = config.backend_impl.parallel_policy.transport
    for rank in range(1, config.tensor_parallel_size):
        if transport == "socket":
            from flashengine.engine.tp_worker import TPWorker
            proc = TPWorker(config.device_ids[rank], (
                model, config_kwargs, config.shm_name, config.hccl_port, rank))
            event = proc.connection
        elif transport == "shared_memory":
            event = ctx.Event()
            proc = ctx.Process(target=target, args=(config, rank, event))
            proc.start()
        else:
            raise ValueError(f"Unknown TP transport: {transport}")
        processes.append(proc)
        events.append(event)
    if transport == "socket":
        for proc in processes:
            proc.ready()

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
