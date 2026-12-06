"""Separate target context graph coverage from draft KV shape."""
def context_buckets(full, backend, ring, ladder=None):
    if full <= 0:
        raise ValueError("max_model_len must be positive")
    # One full target graph for the bounded CUDA drafter. Explicit ladders
    # still permit narrower target graphs if measurements justify them.
    if ladder is None:
        ladder = "" if backend in ("cuda", "corex", "ascend310p") and ring else "2048"
    widths = sorted({int(x) for x in ladder.split(",") if x.strip()})
    return [w for w in widths if 0 < w < full] + [full]


def capture_full_context(buckets, backend, override=None):
    if not buckets[:-1]:
        return True
    return (backend in ("cuda", "corex", "ascend310p")) if override is None else override == "1"


def ascend_graph_page_budget(max_model_len, page_size, *, legacy, override=None):
    """Target graph bound, independent of draft mask/window geometry."""
    tokens = max_model_len if override is None else min(max_model_len, int(override))
    if tokens <= 0:
        raise ValueError("FLASHENGINE_310P_SPEC_GRAPH_MAX_CONTEXT must be positive")
    pages = (tokens + page_size - 1) // page_size
    return min(pages, 4096) if legacy else pages


def select_captured_context(graphs, batch, need, full):
    """0 denotes a full target graph; None means no graph can safely replay."""
    if need > full:
        return None
    widths = sorted(key[1] for key in graphs
                    if isinstance(key, tuple) and key[0] == batch and need <= key[1])
    if widths:
        return widths[0]
    return 0 if batch in graphs else None
