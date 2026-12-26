"""Single-crystal, no-SOC objectives. Inputs and energies are in Hartree."""
import torch


def window(control, species, head, size):
    if control is None:
        return slice(None)
    if isinstance(control, dict):
        counts = [control.get(str(z), control.get(z, 0)) for z in species]
        if any(type(x) is not int or x < 0 for x in counts) or not sum(counts):
            raise ValueError("Invalid band counts")
        return slice(0, min(sum(counts), size))
    if type(control) is not int or control <= 0:
        raise ValueError("Use a positive integer window, species counts or null")
    occupied = sum(head.num_valence[z] for z in species)
    if occupied - control >= size:
        raise ValueError("Empty band window")
    return slice(max(0, occupied-control), min(size, occupied+control))


def bands(graph, head, predicted, target, overlap, valid):
    """Discrete fractional k points. Accumulate repeated images in complex128."""
    n, m = valid.shape
    a, b = graph.edge_index
    diag = torch.arange(n, device=a.device) * (n+1)
    pair = torch.cat((diag, a*n+b))
    k = torch.as_tensor(head.k_path, device=a.device, dtype=torch.float64)
    if k.shape != (head.num_k, 3) or not len(k) or not torch.isfinite(k).all():
        raise ValueError("Supply num_k explicit fractional points in k_path")
    ao = valid.flatten().nonzero().flatten()
    both = torch.cat((ao, ao+n*m))
    selected = window(head.band_num_control, graph.z.tolist(), head, len(both))
    predicted, target = [torch.complex(x[0], x[1]).reshape(-1, 2*m, 2*m)
                         for x in (predicted, target)]
    shifts = graph.cell_shift.double()
    phases = torch.exp((2j * torch.pi) * (k @ shifts.T))
    values = []
    for phase in phases:
        factors = torch.cat((phase.new_ones(n), phase))[:, None, None]

        def bloch(blocks, spins, ids):
            width = spins*m
            blocks = blocks.reshape(-1, width, width)
            full = factors.new_zeros(n*n, width, width)
            full.index_add_(0, pair, blocks*factors)
            full = full.reshape(n, n, spins, m, spins, m).permute(2, 0, 3, 4, 1, 5)
            return full.reshape(n*width, -1).index_select(0, ids).index_select(1, ids)

        s = bloch(overlap, 1, ao)
        chol = torch.linalg.cholesky((s+s.mH)*0.5)
        lower = torch.block_diag(chol, chol)

        def solve(h):
            h = bloch(h, 2, both)
            x = torch.linalg.solve_triangular(lower, h, upper=False)
            y = torch.linalg.solve_triangular(lower, x.mH, upper=False)
            return torch.linalg.eigvalsh((y+y.mH)*0.5)[selected]

        values.append(torch.stack((solve(predicted), solve(target))))
    return torch.stack(values, dim=1).unbind(0)


def errors(g, result, head, align, use_bands):
    """Mask each physical real scalar once. Never modify predictions or labels."""
    n, m = len(g.z), head.nao_max
    a, b = g.edge_index
    overlap = torch.cat((g.Son, g.Soff)).reshape(-1, m, m)
    valid = overlap[:n].diagonal(dim1=1, dim2=2) > 0.1
    left, right = torch.cat((valid, valid[a])), torch.cat((valid, valid[b]))
    mask = left[:, :, None] & right[:, None, :]
    shape = (2, len(mask), 2, m, 2, m)
    pred = result["hamiltonian"].reshape(shape)
    target = torch.stack((torch.cat((g.Hon, g.Hoff)), torch.cat((g.iHon, g.iHoff)))).reshape(shape)
    d = pred-target
    weight = mask[:, None, :, None, :]
    count = mask.sum()
    raw = (d.abs()*weight).sum()/(8*count)
    with torch.no_grad():
        z = (d[:, :, 0, :, 0]-d[:, :, 1, :, 1])*0.5
        xy2 = (d[:, :, 0, :, 1].square()+d[:, :, 1, :, 0].square())*0.5
        rms = (((z.square()+xy2)*mask).sum()/count).sqrt()
    stats = {"raw_H_MAE_Ha": raw.detach(), "spin_RMS_Ha": rms}
    if align:
        positive = (overlap > 1.e-6) & mask
        diagonal = d[0, :, 0, :, 0]+d[0, :, 1, :, 1]
        c = diagonal[positive].sum()/(2*overlap[positive].sum())
        # Apply the same shift to both real spin diagonals, only in the loss.
        delta = c*overlap
        eye = torch.eye(2, device=d.device, dtype=d.dtype)
        real = d[0] - eye[None, :, None, :, None]*delta[:, None, :, None, :]
        mae = ((real.abs()+d[1].abs())*weight).sum()/(8*count)
        stats["shift_H_Ha"] = c.detach()
    else:
        mae = raw
    components = {"hamiltonian": mae}
    if use_bands:
        ep, et = bands(g, head, pred, target, overlap, valid)
        diff = ep-et
        stats["raw_band_MAE_Ha"] = diff.detach().abs().mean()
        if align:
            diff = diff-diff.mean()
        components["band_energy"] = diff.abs().mean()
    return components, stats
