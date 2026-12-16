"""Pure prefix and state agreement contracts for a rank-zero scheduler."""
def common_prefix_length(rank_lengths, candidate_count):
    values=tuple(rank_lengths)
    if not values or candidate_count<0 or any(type(v) is not int or not 0<=v<=candidate_count for v in values):
        raise ValueError("Invalid rank prefix length")
    return min(values)

def all_ranks_have_prefix(rank_hits):
    values=tuple(rank_hits)
    if not values or any(type(v) is not bool for v in values):
        raise ValueError("Invalid rank cache status")
    return all(values)


def local_tail_mask(snapshot_hits, required_pages, state_hits=None):
    """Valid tail endpoints, not merely the largest locally valid prefix."""
    hits=tuple(snapshot_hits)
    states=(True,)*len(hits) if state_hits is None else tuple(state_hits)
    if required_pages<1 or len(hits)!=len(states):
        raise ValueError("Invalid prefix snapshot dimensions")
    consecutive=0;valid=[]
    for i,(hit,state) in enumerate(zip(hits,states),1):
        consecutive=consecutive+1 if hit else 0
        valid.append(consecutive>=min(i,required_pages) and state)
    return tuple(valid)

def longest_common_tail(rank_masks):
    """The minimum of per-rank maxima is incorrect for nonmonotone tails."""
    masks=tuple(tuple(m) for m in rank_masks)
    if not masks or any(len(m)!=len(masks[0]) for m in masks):
        raise ValueError("Mismatched rank prefix masks")
    return max((i+1 for i,flags in enumerate(zip(*masks)) if all(flags)),default=0)

def prefix_result_reducer(method):
    if method in ("tp_prefix_block_valid","tp_prefix_state_valid"):
        return all_ranks_have_prefix
    if method=="tp_prefix_tail_mask":
        return longest_common_tail
    return None
