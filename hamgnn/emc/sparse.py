"""Convert factorized real-space responses to QTrans EMC's sparse AO convention."""
from collections import defaultdict
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.sparse import csr_matrix


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for buf in iter(lambda: stream.read(1024*1024), b""):
            h.update(buf)
    return h.hexdigest()


def _blocks(f, source, scale):
    # Translations u,v are those of the two electron cells relative to source 0.
    a, b, R, J, W = (f[k] for k in ("left", "right", "shift", "J", "W"))
    n = len(f["z"])
    left, right = defaultdict(list), defaultdict(list)
    for k in np.flatnonzero(b == source):
        left[a[k]].append(k)
    for k in np.flatnonzero(a == source):
        right[b[k]].append(k)
    mask = f["ao_mask"]
    loc = [np.flatnonzero(x) for x in mask]
    index = (np.cumsum(mask).reshape(mask.shape) - 1)
    orbital = [row[m] for row, m in zip(index, mask)]
    dim = int(mask.sum())
    pairs = defaultdict(list)
    for e, (i, j, r) in enumerate(zip(a, b, R)):
        # Both contributions can land on the same cell pair. Sum before thresholding.
        for k in left[i]:
            u = -R[k]
            pairs[tuple(u), tuple(u + r)].append((e, k))
        for k in right[j]:
            if e < n and k == e:
                continue
            v = R[k]
            pairs[tuple(v - r), tuple(v)].append((e, k))

    def assemble(items):
        rows, cols, val = [], [], []
        for e, k in items:
            i, j = a[e], b[e]
            x = (W[e].astype(float) * J[k])[np.ix_(loc[i], loc[j])]
            l, r = np.nonzero(x)
            if l.size:
                rows.append(orbital[i][l])
                cols.append(orbital[j][r])
                val.append(x[l, r])
        if not val:
            return csr_matrix((dim, dim), dtype=float)
        return csr_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(dim, dim))

    for u, v in sorted(set(pairs) | {(v, u) for u, v in pairs}):
        if u > v:
            continue
        x = assemble(pairs[u, v])
        y = x if u == v else assemble(pairs[v, u])
        yield u, v, ((x + y.T) * (scale * 0.5)).tocsr()


def export_sparse(archive, directory, threshold=1e-8, spin=None):
    """Export Δ, unit Ha per spin. Default S=L/2 reproduces L's factor of two."""
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Expected nonnegative finite threshold in Ha/spin")
    with np.load(archive, allow_pickle=False) as data:
        f = dict(data)
    if f["schema"].item() != "hamgnn-emc-1" or f["energy"].item() != "Ha":
        raise ValueError("Unexpected response format")
    sources = f["sources"]
    if not np.array_equal(sources, np.flatnonzero(f["active"])) or not len(sources):
        raise ValueError("Invalid source table")
    if np.max(abs(f["direction"][sources, :2])) > 1e-5:
        raise ValueError("The QTrans collinear adapter requires a z-collinear reference")
    length = f["length"][sources].astype(float)
    spin = length / 2 if spin is None else np.asarray(spin, dtype=float)
    if spin.shape != length.shape or not np.all(np.isfinite(spin) & (spin > 0)):
        raise ValueError("Supply a positive S for each source, in archive order")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    scales = (length if f["use_length"] else np.ones_like(length)) / spin
    blocks = {}
    cells = {(0, 0, 0)}
    for site, (source, scale) in enumerate(zip(sources, scales)):
        count = 0
        for u, v, mat in _blocks(f, source, scale):
            mat.data[np.abs(mat.data) < threshold] = 0
            mat.eliminate_zeros()
            if not mat.nnz:
                continue
            if not np.isfinite(mat.data).all():
                raise ValueError("Nonfinite gradient")
            cells.update([u, v])
            count += mat.nnz
            blocks[u, v, site] = mat
            if u != v:
                blocks[v, u, site] = mat.T.tocsr()
        if not count:
            raise ValueError(f"Source {source} has no remaining matrix elements")
    cells = sorted(cells)
    lookup = {x: i for i, x in enumerate(cells)}
    shifts = np.asarray(cells, dtype=np.int64)
    n = len(f["z"])
    info = dict(cell_shift_array=shifts, cell_index_map=lookup, species=f["z"].tolist(),
                p2s_indices=np.arange(n) * len(cells) + lookup[0, 0, 0],
                s2u_list=np.repeat(np.arange(n), len(cells)),
                cell_shift_of_each_atom=np.tile(shifts, (n, 1)),
                magnetic_sources=sources, ao_mask=f["ao_mask"])
    payload = {}
    for (u, v, site), m in blocks.items():
        m.sort_indices()
        payload[lookup[u], lookup[v], site] = (m.data, m.indices, m.indptr)
    for name, obj in [("grad_mat_sparse.npy", payload), ("mat_info_sc.npy", info)]:
        with (directory / name).open("xb") as stream:
            np.save(stream, obj)
    manifest = dict(schema="qtrans-emc-csr-1", energy="Ha", derivative="spin",
                    threshold=threshold, spin=spin.tolist(), moment=length.tolist(),
                    source_ids=sources.tolist(), z=f["z"].tolist(),
                    ao_count=int(f["ao_mask"].sum()), cells=len(cells),
                    cell_range_cut=(np.abs(shifts).max(axis=0)+1).tolist(),
                    blocks=len(payload), nnz=sum(x[0].size for x in payload.values()))
    manifest.update(response_sha256=_sha256(archive),
                    mat_info_sha256=_sha256(directory/"mat_info_sc.npy"),
                    grad_mat_sha256=_sha256(directory/"grad_mat_sparse.npy"))
    with (directory / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)
    return manifest
