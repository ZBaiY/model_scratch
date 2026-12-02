"""07: edge direction src->dst, duplicate edges count, empty mean returns zero."""
import sys
from pathlib import Path
_answer_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_answer_root))
for _lesson_dir in sorted(_answer_root.glob("0*")):
    if _lesson_dir.is_dir():
        sys.path.insert(0, str(_lesson_dir))

import torch
from common import close, tensor, main
from a05_neural_network import softmax


def edge_to_csr(src, dst, nodes):
    order = torch.argsort(dst, stable=True)
    counts = torch.bincount(dst, minlength=nodes)
    return torch.cat((counts.new_zeros(1), counts.cumsum(0))), src[order], order


def aggregate(x, src, dst, nodes, mean=False, weight=None):
    messages = x[src]
    if weight is not None:
        messages = messages*weight[:, None]
    out = x.new_zeros((nodes, x.shape[-1])).index_add(0, dst, messages)
    if mean:
        degree = torch.bincount(dst, minlength=nodes).to(x.dtype).clamp_min(1)
        out = out / degree[:, None]
    return out


def aggregate_backward(dy, src, dst, nodes, mean=False):
    g = dy[dst]
    if mean:
        degree = torch.bincount(dst, minlength=nodes).to(dy.dtype).clamp_min(1)
        g = g / degree[dst, None]
    return dy.new_zeros((nodes, dy.shape[-1])).index_add(0, src, g)


def gcn(x, src, dst, w):
    """Undirected graph convention; append ONE self edge per node externally."""
    degree = torch.bincount(dst, minlength=len(x)).to(x.dtype).clamp_min(1)
    weights = torch.rsqrt(degree[src]*degree[dst])
    return aggregate(x @ w, src, dst, len(x), weight=weights)


def sage(x, src, dst, w, b):
    neighbors = aggregate(x, src, dst, len(x), mean=True)
    return torch.relu(torch.cat((x, neighbors), -1) @ w+b)


def segment_softmax(scores, dst, nodes):
    out = torch.zeros_like(scores)
    for node in range(nodes):
        ids = torch.nonzero(dst == node).flatten()
        if ids.numel():
            # scores [edge,head], softmax is along edges within a destination.
            out[ids] = softmax(scores[ids].T).T
    return out


def gat(x, src, dst, w, a_src, a_dst):
    """w [input,head,width]; output [node,head,width]."""
    z = torch.einsum('ni,ihd->nhd', x, w)
    scores = (z[src]*a_src).sum(-1)+(z[dst]*a_dst).sum(-1)
    scores = torch.where(scores >= 0, scores, .2*scores)
    prob = segment_softmax(scores, dst, len(x))
    out = z.new_zeros(z.shape).index_add(0, dst, z[src]*prob[..., None])
    return out, prob


def sample_neighbors(src, dst, targets, fanout, generator=None):
    """CPU sampler; no replacement, only incoming edges to selected targets."""
    chosen = []
    for node in targets.tolist():
        ids = torch.nonzero(dst == node).flatten()
        order = torch.randperm(len(ids), generator=generator)[:fanout]
        chosen.extend(ids[order].tolist())
    edge_ids = torch.tensor(chosen, dtype=torch.long)
    nodes = torch.unique(torch.cat((targets, src[edge_ids])), sorted=True)
    remap = {int(node): i for i, node in enumerate(nodes)}
    local_src = torch.tensor([remap[int(v)] for v in src[edge_ids]])
    local_dst = torch.tensor([remap[int(v)] for v in dst[edge_ids]])
    return nodes, local_src.long(), local_dst.long(), edge_ids


def check(device='cpu'):
    src = torch.tensor([0, 0, 1, 2, 1], device=device)
    dst = torch.tensor([1, 1, 0, 1, 2], device=device)
    x = tensor((4, 3), device, True)
    adjacency = x.new_zeros((4, 4))
    for s, d in zip(src.cpu().tolist(), dst.cpu().tolist()):
        adjacency[d, s] += 1
    for mean in [False, True]:
        out = aggregate(x, src, dst, 4, mean)
        dense = adjacency @ x
        if mean:
            dense = dense/adjacency.sum(1).clamp_min(1)[:, None]
        close(out, dense)
        dy = torch.randn_like(out)
        close(aggregate_backward(dy, src, dst, 4, mean), torch.autograd.grad(out, x, dy)[0])
    rowptr, columns, order = edge_to_csr(src.cpu(), dst.cpu(), 4)
    assert rowptr.tolist() == [0, 1, 4, 5, 5]
    assert torch.equal(columns, src.cpu()[order])
    # Symmetric graph for GCN, with explicit self edges (including isolated node).
    ss = torch.tensor([0, 1, 1, 2, 0, 1, 2, 3], device=device)
    dd = torch.tensor([1, 0, 2, 1, 0, 1, 2, 3], device=device)
    w = tensor((3, 2), device, True)
    A = x.new_zeros((4, 4))
    for s, d in zip(ss.cpu().tolist(), dd.cpu().tolist()):
        A[d, s] += 1
    D = A.sum(1).rsqrt()
    close(gcn(x, ss, dd, w), (D[:, None]*A*D[None, :]) @ x @ w)
    sw, sb = tensor((6, 2), device, True), tensor((2,), device, True)
    close(sage(x, src, dst, sw, sb), torch.relu(torch.cat((x, (adjacency@x)/adjacency.sum(1).clamp_min(1)[:, None]), -1)@sw+sb))
    gw = tensor((3, 2, 3), device, True)
    aa, ab = tensor((2, 3), device, True), tensor((2, 3), device, True)
    out, probs = gat(x, src, dst, gw, aa, ab)
    for node in [0, 1, 2]:
        close(probs[dst == node].sum(0), torch.ones(2, device=device))
    close(out[3], torch.zeros_like(out[3]))
    grads = torch.autograd.grad(out.square().sum(), (x, gw, aa, ab))
    assert all(torch.isfinite(g).all() for g in grads)
    # Independent dense reference. Duplicate edges enter as log multiplicity,
    # so their combined probability equals the edge-list softmax result.
    zd = torch.einsum('ni,ihd->nhd', x, gw)
    dense_score = (zd*ab).sum(-1)[:, None, :]+(zd*aa).sum(-1)[None, :, :]
    dense_score = torch.where(dense_score >= 0, dense_score, .2*dense_score)
    count = adjacency[..., None]
    logits = dense_score+count.clamp_min(1).log()
    prob = softmax(logits.permute(2, 0, 1), (count>0).permute(2, 0, 1))
    dense_out = torch.einsum('hts,shd->thd', prob, zd)
    close(out, dense_out)
    dense_grads = torch.autograd.grad(dense_out.square().sum(), (x, gw, aa, ab))
    for a, b in zip(grads, dense_grads):
        close(a, b)
    nodes, ls, ld, ids = sample_neighbors(src.cpu(), dst.cpu(), torch.tensor([1, 3]), 1)
    assert len(ids) == 1 and set(nodes[ld].tolist()) <= {1, 3}


if __name__ == '__main__':
    main(check)
