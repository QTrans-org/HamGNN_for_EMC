"""Lightning data loaders for versioned ABACUS and legacy OpenMX magnetic graphs.

IDs, including leading zeroes, are authoritative. HDF5 files are opened only
while reading one sample so that no file handle is shared across workers.
NPZ is reserved for trusted local PyG archives (it contains pickled objects).
"""
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import lightning.pytorch as pl
import numpy as np
import torch
from natsort import natsorted
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Data

from . import basis
from .conventions import graph_sign, settings_sign


def prepare_precision(graph, abacus=False):
    """Subtract periodic coordinates in double precision before casting."""
    if abacus:
        a, b = graph.edge_index
        delta = graph.pos[b] + graph.nbr_shift - graph.pos[a]
        if not torch.isfinite(delta).all() or (delta.norm(dim=1) < 1.e-10).any():
            raise ValueError("Invalid ABACUS edge displacement")
        graph.emc_displacement = delta
    for key, value in graph:
        if torch.is_tensor(value) and value.is_floating_point() and key != "nelec":
            graph[key] = value.to(torch.get_default_dtype())
    graph.batch = torch.zeros(len(graph.z), dtype=torch.long, device=graph.z.device)


def _check_edges(g, key):
    if not torch.allclose(g.cell_shift.to(g.cell) @ g.cell.reshape(3, 3), g.nbr_shift,
                          atol=2.e-5, rtol=1.e-6):
        raise ValueError(f"cell_shift and nbr_shift disagree in {key}")
    a, b = g.edge_index
    rev = g.inv_edge_idx
    if (rev.shape != a.shape or (g.edge_index < 0).any() or (g.edge_index >= len(g.z)).any()
            or not torch.equal(g.cell_shift, g.cell_shift.long())
            or len(torch.unique(torch.cat((g.edge_index.T, g.cell_shift), dim=1), dim=0)) != len(a)):
        raise ValueError(f"Invalid or duplicated directed edges in {key}")
    if ((rev < 0).any() or (rev >= len(a)).any() or not torch.equal(a[rev], b)
            or not torch.equal(g.cell_shift[rev], -g.cell_shift)
            or not torch.equal(rev[rev], torch.arange(len(rev)))):
        raise ValueError(f"Invalid inverse edge mapping in {key}")


def _validate_blocks(g, head, key, rebuild_lower, supervised, strip_labels):
    n = head.nao_max
    suffixes = [] if strip_labels else [""]
    if head.add_H0:
        suffixes.append("0")
    for part, size in [("on", len(g.z)), ("off", g.edge_index.size(1))]:
        rev = torch.arange(size) if part == "on" else g.inv_edge_idx
        for suffix in suffixes:
            tag = "H" + part + suffix
            for prefix, sign in ([("", 1)] if head.collinear_spin else [("", 1), ("i", -1)]):
                name = prefix + tag
                if name not in g:
                    raise ValueError(f"Missing {name} in graph {key}")
                h = g[name]
                if any(not torch.isfinite(chunk).all() for chunk in h.split(256)):
                    raise ValueError(f"Nonfinite {name} in graph {key}")
                if head.collinear_spin:
                    g[name] = h.reshape(size, 2, n*n)
                else:
                    h = h.reshape(size, 2, n, 2, n)
                    for start in range(0, size, 256):
                        sl = slice(start, start + 256)
                        upper = h[rev[sl], 0, :, 1, :].transpose(1, 2) * sign
                        lower = h[sl, 1, :, 0, :]
                        if rebuild_lower:
                            lower.copy_(upper)
                        elif not torch.allclose(lower, upper, atol=2.e-6, rtol=1.e-5):
                            raise ValueError(f"Non-Hermitian {name} in graph {key}")
                    g[name] = h.flatten(1)
                if suffix == "0":
                    # H0 belongs to the fixed Hermitian reference. Average only
                    # roundoff between each pair of transpose-related blocks.
                    width = n if head.collinear_spin else 2*n
                    h = h.reshape(size, 2 if head.collinear_spin else 1, width, width)
                    for pair in (rev <= torch.arange(size)).nonzero().flatten().split(256):
                        other = sign * h[rev[pair]].transpose(-1, -2)
                        if not torch.allclose(h[pair], other, atol=2.e-6, rtol=1.e-5):
                            raise ValueError(f"Non-Hermitian reference {name} in {key}")
                        y = (h[pair] + other)*0.5
                        h[pair] = y
                        h[rev[pair]] = sign*y.transpose(-1, -2)
    if supervised and head.add_H0:
        parts = ["Hon", "Hoff"] if head.collinear_spin else ["Hon", "Hoff", "iHon", "iHoff"]
        if all(torch.equal(g[k], g[k+"0"]) for k in parts):
            raise ValueError(f"Identical H and H0 in supervised graph {key}: check provenance")


class Graphs:
    """Read a single packed graph by its original string ID."""

    def __init__(self, path, head, rebuild_lower=False, supervised=False,
                 h0_path=None, strip_labels=False):
        self.path = Path(path).expanduser()
        self.head = head
        self.rebuild_lower = rebuild_lower
        self.supervised = supervised
        self.strip_labels = strip_labels
        self.abacus = head.ham_type == "abacus"
        if supervised and strip_labels:
            raise ValueError("Supervised graphs require labels")
        if self.abacus and (rebuild_lower or head.nao_max != 27):
            raise ValueError("Packed ABACUS EMC needs both spin blocks and 27 AO slots")
        self.h0 = None
        if h0_path:
            if not self.abacus or not head.add_H0:
                raise ValueError("h0_path requires ABACUS and add_H0=true")
            from .h0 import H0Reference
            self.h0 = H0Reference(h0_path)
        self.npz = None
        if self.path.suffix in (".h5", ".hdf5"):
            with h5py.File(self.path, "r") as f:
                if not f.attrs.get("emc_complete", True):
                    raise ValueError("Incomplete graph archive")
                if f.attrs.get("ham_type", head.ham_type) != head.ham_type:
                    raise ValueError("Graph ham_type differs from output head")
                self.keys = natsorted(f.keys())
                if self.abacus:
                    if f.attrs.get("units", "Ha Bohr mu_B") != "Ha Bohr mu_B":
                        raise ValueError("Expected ABACUS graphs in Ha Bohr mu_B")
                    basis.verify_summary(self.path.parent)
        elif self.path.suffix == ".npz":
            with np.load(self.path, allow_pickle=True) as f:
                raw = f["graph"].item()
                self.npz = {str(k): v for k, v in raw.items()}
                if len(raw) != len(self.npz):
                    raise ValueError("Ambiguous NPZ graph IDs")
            self.keys = natsorted(self.npz)
        else:
            raise ValueError("Specify a graph .npz, .h5 or .hdf5 file explicitly")
        if not self.keys:
            raise ValueError("Empty graph archive")

    def _read(self, key):
        if self.npz is not None:
            g = self.npz[key].clone()
            if self.strip_labels:
                for name in ("Hon", "Hoff", "iHon", "iHoff", "hamiltonian", "hamiltonian_real",
                             "hamiltonian_imag", "band_energy", "wavefunction", "band_gap"):
                    if name in g:
                        del g[name]
            return g
        keep = "z pos node_counts cell edge_index inv_edge_idx cell_shift nbr_shift spin_vec spin_length Son Soff ao_mask".split()
        if self.abacus:
            keep.extend(("z_valence", "nelec", "basis_hash", "image_shift"))
        with h5py.File(self.path, "r") as f:
            group = f[key]
            if self.abacus and not self.strip_labels and ("iHon" in group) == self.head.collinear_spin:
                raise ValueError("ABACUS spin layout differs from collinear_spin")
            for tag in ("Hon", "Hoff", "iHon", "iHoff"):
                if not self.strip_labels and (tag.startswith("H") or not self.head.collinear_spin):
                    keep.append(tag)
                if self.head.add_H0:
                    keep.append(tag + "0")
            # On a Fe27 graph the two spinor labels alone occupy >400 MiB in
            # double precision. Cast while HDF5 reads; retain geometry and S at
            # native precision until the periodic and H0 checks are finished.
            values = {}
            for name in keep:
                if name not in group:
                    continue
                field = group[name]
                if (name.startswith(("H", "iH")) and field.dtype == np.float64
                        and torch.get_default_dtype() == torch.float32):
                    field = field.astype(np.float32)
                values[name] = torch.from_numpy(field[:])
            g = Data(**values)
            for attr in ("emc_dft", "abacus_origin"):
                if attr in group.attrs:
                    g[attr] = group.attrs[attr]
        return g

    def __getitem__(self, key):
        key = str(key)
        g = self._read(key)
        if self.abacus:
            basis.verify_origin(json.loads(getattr(g, "abacus_origin", "{}")))
            settings = getattr(self.head, "abacus_settings", None)
            if graph_sign(g) != settings_sign(settings):
                raise ValueError("ABACUS graph and output head have different spin conventions")
            if not self.strip_labels and ("iHon" in g) == self.head.collinear_spin:
                raise ValueError("ABACUS spin layout differs from collinear_spin")
            basis.verify(g, self.head.abacus_basis)
            basis.check_settings(g, settings)
            if not g.edge_index.shape[1]:
                raise ValueError("ABACUS graph has no offsite edges")
        if g.spin_length.shape != g.z.shape or g.z.ndim != 1 or g.node_counts.tolist() != [len(g.z)]:
            raise ValueError(f"Expected one unbatched graph with one moment per atom: {key}")
        if not (g.spin_length > self.head.min_magnetic_moment).any():
            raise ValueError(f"No active magnetic sites in {key}: check the threshold and graph")
        _check_edges(g, key)
        if self.h0 is not None:
            self.h0.attach(g, self.head.collinear_spin)
        prepare_precision(g, self.abacus)
        _validate_blocks(g, self.head, key, self.rebuild_lower, self.supervised, self.strip_labels)
        g.emc_key = key
        return g


def read_split(keys, path):
    """Require an explicit, exhaustive ID partition even for a resumed run."""
    if not path:
        raise ValueError("EMC requires dataset_params.split_file (JSON with train/val/test IDs)")
    with Path(path).expanduser().open() as stream:
        groups = json.load(stream)
    if not isinstance(groups, dict) or set(groups) != {"train", "val", "test"}:
        raise ValueError("Expected train, val and test in split_file")
    if any(not isinstance(x, list) for x in groups.values()):
        raise ValueError("Each split must be a list of graph IDs")
    groups = {k: [str(x) for x in v] for k, v in groups.items()}
    ids = [key for group in groups.values() for key in group]
    if (len(ids) != len(set(ids)) or set(ids) != set(keys)
            or not groups["train"] or not groups["val"]):
        raise ValueError("Split must be disjoint, exhaustive and include nonempty train and val")
    return groups


class _Subset(Dataset):
    def __init__(self, graphs, keys):
        self.graphs, self.keys = graphs, keys

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        return self.graphs[self.keys[index]]


class EMCDataModule(pl.LightningDataModule):
    """One graph per step; Data.batch is already assigned by prepare_precision."""

    def __init__(self, config):
        super().__init__()
        params = config.dataset_params
        if params.batch_size != 1:
            raise ValueError("EMC currently requires batch_size=1")
        out = config.output_nets.HamGNN_out
        head = SimpleNamespace(ham_type=out.ham_type, collinear_spin=out.collinear_spin,
                               nao_max=out.nao_max, add_H0=out.add_H0,
                               min_magnetic_moment=out.minMagneticMoment,
                               abacus_basis=out.get("abacus_basis"),
                               abacus_settings=config.emc.get("abacus_settings"))
        self.graphs = Graphs(params.graph_data_path, head, config.emc.get("rebuild_lower", False),
                             supervised=True, h0_path=config.emc.get("h0_path"))
        self.groups = read_split(self.graphs.keys, params.split_file)
        self.num_workers = params.get("num_workers", 0)

    def _loader(self, group):
        # No automatic collation. PyG would otherwise increment graph indices.
        return DataLoader(_Subset(self.graphs, self.groups[group]), batch_size=None,
                          shuffle=group == "train", num_workers=self.num_workers)

    def train_dataloader(self):
        return self._loader("train")

    def val_dataloader(self):
        return self._loader("val")

    def test_dataloader(self):
        if not self.groups["test"]:
            raise ValueError("No held-out test IDs in split_file")
        return self._loader("test")
