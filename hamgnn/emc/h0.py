"""Spin-independent T + Vnl in fixed-geometry ABACUS EMC calculations.

Build a small, non-pickled reference from a bare nspin=4 HContainer run.
The geometry in the packed primitive graph fixes the orbital and cell gauge.
H0 is mapped by atom and lattice translations, never by the input edge order.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from pymatgen.core.periodic_table import Element
from scipy.sparse import csr_matrix

from DFT_interfaces.abacus.abacus_csr import ABACUSCSRFile
from .basis import describe
from .conventions import version

_SCHEMA = "abacus-emc-bare-T+Vnl-v1"
_BOHR_ANGSTROM = 0.529177210903
_TOL = 1.e-8


def _digest(file):
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.digest()


def _input(out):
    params = {}
    for line in (out/"INPUT.info").read_text().splitlines():
        fields = line.partition("#")[0].split()
        if len(fields) >= 2:
            params[fields[0]] = fields[1]
    # Use the recorded parameters of the completed run, not a possibly edited INPUT.
    expected = dict(t_in_h="1", vnl_in_h="1", vl_in_h="0", nspin="4", lspinorb="0",
                    noncolin="1", gamma_only="0", sc_mag_switch="0", dft_plus_u="0",
                    basis_type="lcao")
    for name, value in expected.items():
        if params.get(name) != value:
            raise ValueError(f"Expected {name}={value} for T + Vnl, got {params.get(name)}")
    if params.get("dft_functional", "").lower() not in ("pbe", "lda", "pz"):
        raise ValueError("Only semilocal PBE/LDA bare reference calculations are supported")
    return params


def _basis_hashes(out, params, record):
    """Bind the actual orbital and pseudopotential files to the primitive graph."""
    root = out.parent
    lines = [line.partition("#")[0].partition("//")[0].strip()
             for line in (root/params["stru_file"]).read_text().splitlines()]
    lines = [line.split() for line in lines if line]
    labels = lines.index(["ATOMIC_SPECIES"]) + 1
    orbitals = lines.index(["NUMERICAL_ORBITAL"]) + 1
    rows = []
    for idx, (symbol, count) in enumerate(zip(record.species, record.atom_counts)):
        species = lines[labels + idx]
        if len(species) < 3 or species[0] != symbol:
            raise ValueError("H0 STRU and CSR species differ")
        pp = root / params["pseudo_dir"] / species[2]
        orb = root / params["orbital_dir"] / lines[orbitals + idx][0]
        rows.extend([np.frombuffer(_digest(orb) + _digest(pp), dtype=np.uint8)] * count)
    return np.stack(rows)


def _check_header(reader, label, graph, release):
    record = reader.structure
    with reader.path.open() as stream:
        actual = version(stream.readline())
    if (actual != release or actual not in ("3.11.0-beta14", "3.11.0-beta15")
            or record is None or (reader.label, reader.nspin, reader.spin_index) != (label, 1, 1)
            or "fold" in (reader.representation_note or "").lower()):
        raise ValueError(f"Unexpected version, channel or folded CSR in {reader.path}")
    species = np.repeat([Element(x).Z for x in record.species], record.atom_counts)
    cell = graph.cell.numpy().reshape(3, 3)
    stored = np.asarray(record.lattice_vectors) * (record.lattice_constant_angstrom / _BOHR_ANGSTROM)
    if not np.array_equal(species, graph.z.numpy()) or not np.allclose(stored, cell, atol=1.e-6, rtol=1.e-5):
        raise ValueError("H0 lattice or species order differs from primitive graph")
    # Convert from the CSR representatives back to the original STRU images.
    offsets = np.asarray(record.direct_positions) - graph.pos.numpy() @ np.linalg.inv(cell)
    images = np.rint(offsets).astype(np.int64)
    if not np.allclose(offsets, images, atol=1.e-5, rtol=0):
        raise ValueError("H0 positions differ from primitive graph")
    return images


def _read_table(reader, images, mask):
    """Extract real spin scalars and pad only the occupied AO slots."""
    slots = [np.flatnonzero(row) for row in mask]
    sizes = mask.sum(axis=1) * 2
    limits = np.r_[0, sizes.cumsum()]
    if limits[-1] != reader.no_u:
        raise ValueError("H0 CSR basis dimension mismatch")
    owners = np.repeat(np.arange(len(mask)), sizes)
    seen, blocks = set(), {}
    for entry in reader.iter_blocks(is_soc=True):
        if entry.cell_shift in seen:
            raise ValueError("Repeated H0 translation")
        seen.add(entry.cell_shift)
        mat = csr_matrix((entry.values, entry.columns, entry.row_pointers), shape=(reader.no_u,)*2)
        mat.eliminate_zeros()
        row = np.repeat(owners, np.diff(mat.indptr))
        pairs = np.unique(row * len(mask) + owners[mat.indices])
        for pair in pairs:
            i, j = divmod(int(pair), len(mask))
            block = mat[limits[i]:limits[i+1], limits[j]:limits[j+1]].toarray()
            scalar = block[::2, ::2].real
            if not np.allclose(block, np.kron(scalar, np.eye(2)), atol=_TOL, rtol=0):
                raise ValueError("Expected spin-independent real T + Vnl and S")
            padded = np.zeros((mask.shape[1],)*2)
            padded[np.ix_(slots[i], slots[j])] = scalar
            shift = np.asarray(entry.cell_shift) + images[j] - images[i]
            blocks[(i, j, *shift)] = padded
    if not blocks:
        raise ValueError(f"Empty bare matrix in {reader.path}")
    return blocks


def _pairs(g):
    n = len(g.z)
    sites = np.arange(n)
    a, b = g.edge_index.numpy()
    shifts = np.vstack((np.zeros((n, 3), dtype=np.int64), g.cell_shift.numpy()))
    return np.r_[sites, a], np.r_[sites, b], shifts


def build_h0(reference_npz, spinor_out_dir, output_npz):
    """Build one sidecar for one trusted primitive PyG file and all its repeats.

    Pass OUT.<suffix> from a separate bare spinor ABACUS calculation. Its
    INPUT.info, STRU, PP and orbital files must be accessible at build time.
    Existing outputs are never overwritten.
    """
    out = Path(spinor_out_dir).expanduser().resolve()
    params = _input(out)
    with np.load(Path(reference_npz).expanduser(), allow_pickle=True) as archive:
        graphs = archive["graph"].item()
        if len(graphs) != 1:
            raise ValueError("Expected one primitive graph")
        g = next(iter(graphs.values()))
    describe(g)
    release = json.loads(g.emc_dft)["abacus_version"]
    mask = g.ao_mask.numpy()
    a, b, shifts = _pairs(g)
    keys = np.column_stack((a, b, shifts))
    order = [tuple(row) for row in keys]
    if len(set(order)) != len(order):
        raise ValueError("Duplicate primitive graph edges")
    source = {"INPUT.info": _digest(out/"INPUT.info").hex()}
    tables = []
    for label, name in (("H", "hrs1_nao.csr"), ("S", "sr_nao.csr")):
        reader = ABACUSCSRFile(str(out/name))
        source[name] = _digest(out/name).hex()
        images = _check_header(reader, label, g, release)
        if label == "H" and not np.array_equal(_basis_hashes(out, params, reader.structure), g.basis_hash.numpy()):
            raise ValueError("H0 and reference orbital or UPF digests differ")
        blocks = _read_table(reader, images, mask)
        if any(np.max(np.abs(blocks[key])) > _TOL for key in blocks.keys() - set(order)):
            raise ValueError("H0 or S includes blocks absent from the reference graph")
        zero = np.zeros((mask.shape[1],)*2)
        tables.append(np.stack([blocks.get(key, zero) for key in order]))
    h0, overlap = tables
    h0 *= 0.5  # Ry -> Ha
    rev = np.r_[np.arange(len(mask)), len(mask) + g.inv_edge_idx.numpy()]
    if not np.allclose(h0, h0[rev].transpose(0, 2, 1), atol=_TOL, rtol=0):
        raise ValueError("Non-Hermitian bare H0")
    h0 = 0.5 * (h0 + h0[rev].transpose(0, 2, 1))
    reference_s = np.vstack((g.Son.numpy(), g.Soff.numpy())).reshape(overlap.shape)
    if not np.allclose(overlap, reference_s, atol=_TOL, rtol=0):
        raise ValueError("H0 and primitive graph overlap differ")
    target = Path(output_npz).expanduser()
    with target.open("xb") as stream:
        np.savez_compressed(stream, schema=_SCHEMA, source=json.dumps(source), release=release,
                            cell=g.cell.numpy().reshape(3, 3), pos=g.pos.numpy(), z=g.z.numpy(),
                            basis_hash=g.basis_hash.numpy(), mask=mask, keys=keys,
                            h0_ha=h0, overlap=overlap)
    return target


class H0Reference:
    """Embed one primitive scalar T+Vnl matrix into any exact supercell."""

    def __init__(self, path):
        with np.load(Path(path).expanduser(), allow_pickle=False) as archive:
            if archive["schema"].item() != _SCHEMA:
                raise ValueError("Expected an ABACUS bare T + Vnl reference")
            self.release = archive["release"].item()
            self.pos = archive["pos"]
            self.z = archive["z"]
            self.mask = archive["mask"]
            self.digest = archive["basis_hash"]
            self.inverse = np.linalg.inv(archive["cell"])
            self.h0 = archive["h0_ha"]
            self.overlap = archive["overlap"]
            self.lookup = {tuple(row): k for k, row in enumerate(archive["keys"])}
        if (len(self.lookup) != len(self.h0) or self.overlap.shape != self.h0.shape
                or not np.isfinite(self.h0).all()):
            raise ValueError("Invalid H0 reference data")

    def _indices(self, g):
        if json.loads(g.emc_dft)["abacus_version"] != self.release:
            raise ValueError("H0 and packed graph ABACUS versions differ")
        transform = g.cell.numpy().reshape(3, 3) @ self.inverse
        matrix = np.rint(transform).astype(np.int64)
        copies = int(round(abs(np.linalg.det(matrix))))
        if (not np.allclose(transform, matrix, atol=1.e-7, rtol=0)
                or not copies or copies * len(self.z) != len(g.z)):
            raise ValueError("H0 requires the reference geometry or an integer supercell")
        # Each representative has a primitive atom and an integer translation.
        raw = (g.pos.numpy()[:, None] - self.pos) @ self.inverse
        offsets = np.rint(raw).astype(np.int64)
        match = (np.max(abs(raw-offsets), axis=-1) < 1.e-7) & (g.z.numpy()[:, None] == self.z)
        if not (np.all(match.sum(axis=1) == 1) and np.all(match.sum(axis=0) == copies)):
            raise ValueError("H0 requires an exact repeat of the primitive atom positions")
        sites = match.argmax(axis=1)
        images = offsets[np.arange(len(sites)), sites]
        # The adjugate gives exact integer coset labels for skew supercells.
        adj = np.rint(np.linalg.inv(matrix)*copies).astype(np.int64)
        cosets = np.column_stack((sites, (images @ adj) % copies))
        if len(np.unique(cosets, axis=0)) != len(sites):
            raise ValueError("Duplicate atom in H0 supercell mapping")
        if (not np.array_equal(self.digest[sites], g.basis_hash.numpy())
                or not np.array_equal(self.mask[sites], g.ao_mask.numpy())):
            raise ValueError("H0 basis or AO order mismatch")
        a, b, shifts = _pairs(g)
        translations = shifts @ matrix + images[b] - images[a]
        keys = np.column_stack((sites[a], sites[b], translations))
        try:
            index = np.asarray([self.lookup[tuple(key)] for key in keys])
        except KeyError as exc:
            raise ValueError(f"Missing H0 primitive block {exc}") from exc
        if not np.all(np.bincount(index, minlength=len(self.h0)) == copies):
            raise ValueError("Missing or repeated primitive blocks in H0 graph")
        return index

    def attach(self, g, collinear):
        if any(k in g for k in ("Hon0", "Hoff0", "iHon0", "iHoff0")):
            raise ValueError("H0 is already embedded in the graph")
        indices = self._indices(g)
        width = self.mask.shape[1]
        for part, index in (("on", indices[:len(g.z)]), ("off", indices[len(g.z):])):
            overlap = g["S"+part].numpy().reshape(-1, width, width)
            for i in range(0, len(index), 256):
                sl = slice(i, i+256)
                if not np.allclose(self.overlap[index[sl]], overlap[sl], atol=_TOL, rtol=0):
                    raise ValueError("H0 overlap mismatch in packed graph")
            scalar = torch.as_tensor(self.h0[index], dtype=torch.get_default_dtype())
            if collinear:
                g["H"+part+"0"] = scalar.flatten(1)[:, None].repeat(1, 2, 1)
            else:
                # Interleaved AO-spin was removed when constructing the scalar.
                # Materialize only the two spin-diagonal blocks in spin-major order.
                real = scalar.new_zeros(len(index), 2, width, 2, width)
                real[:, 0, :, 0, :] = scalar
                real[:, 1, :, 1, :] = scalar
                g["H"+part+"0"] = real.flatten(1)
                g["iH"+part+"0"] = torch.zeros_like(g["H"+part+"0"])
