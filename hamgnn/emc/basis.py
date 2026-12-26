"""Bind the ABACUS AO order, DFT settings and filling to a checkpoint."""
from math import gcd
from collections import Counter
import json
import math
import torch
from pymatgen.core.periodic_table import Element

from .conventions import graph_sign

CAPACITY = (4, 2, 2, 1)


def verify_origin(origin):
    """Reject preliminary HContainer labels with no DeltaSpin density audit."""
    if origin.get("constrained_scf") and origin.get("csr_format")=="HContainer":
        check = origin.get("density_update") or {}
        if check.get("method")=="outer_dm2rho" and (
                (origin.get("constraint") or {}).get("status")!="met_requested"):
            raise ValueError("Unverified final DeltaSpin residual. Recheck the SCF parent and repack.")
        if check.get("method") not in {"dm2rho_record","post_lambda_residual","other_version","outer_dm2rho"}:
            raise ValueError("Unverified DeltaSpin density in an earlier ABACUS graph. "
                             "Check the SCF parent, recompute affected labels and repack the dataset.")


def verify_summary(folder):
    """Check existing runs that predate per-graph provenance in the HDF5 file."""
    path = folder/"summary.json"
    if path.is_file():
        summary = json.loads(path.read_text())
        reference = summary.get("reference",{}).get("abacus",{})
        verify_origin(reference)
        for sample in summary.get("samples",{}).values():
            origin = sample.get("abacus",{})
            verify_origin(origin)
            if origin.get("version")!=reference.get("version"):
                raise ValueError("Mixed ABACUS versions in the packing report")


def settings(data):
    """Keep equivalent supercells compatible, including charged cells."""
    graph_sign(data)
    counts = Counter(data.z.tolist())
    copies = gcd(*counts.values())
    ne = float(data.nelec.item())
    if not math.isfinite(ne) or not 0 < ne < 2*int(data.ao_mask.sum()):
        raise ValueError("SCF electron count outside the ABACUS AO capacity")
    return dict(dft=json.loads(getattr(data, "emc_dft", "{}")),
                composition={str(z):count//copies for z,count in counts.items()},
                holes_per_formula=(int(data.z_valence.sum())-ne)/copies)


def check_settings(data, expected):
    if expected is None:
        return
    actual = settings(data)
    for field in ("dft", "composition"):
        if actual[field] != expected[field]:
            raise ValueError(f"ABACUS {field} mismatch: {actual[field]} vs {expected[field]}")
    if abs(actual["holes_per_formula"] - expected["holes_per_formula"]) > 1.e-6:
        raise ValueError("Different SCF filling per formula in ABACUS graphs")


def decode(records):
    slots, valence = {}, {}
    for symbol, rec in records.items():
        z = Element(symbol).Z
        counts = rec["shells"]
        valid = []
        pos = 0
        if len(counts) != len(CAPACITY):
            raise ValueError("Expected s,p,d,f counts")
        for l, (n, limit) in enumerate(zip(counts, CAPACITY)):
            if type(n) is not int or not 0 <= n <= limit:
                raise ValueError(f"Basis exceeds ABACUS 27 slots for {symbol}")
            valid.extend(range(pos, pos + (2*l+1)*n))
            pos += (2*l+1)*limit
        if not valid or type(rec["valence"]) is not int or rec["valence"] <= 0:
            raise ValueError("Invalid orbital or valence count")
        if len(bytes.fromhex(rec["digest"])) != 64:
            raise ValueError("Expected .orb and UPF SHA256")
        slots[z], valence[z] = valid, rec["valence"]
    return slots, valence


def describe(data):
    """Generate a JSON/YAML-safe, element-specific definition from one graph."""
    records = {}
    for z, mask, ne, sha in zip(data.z.tolist(), data.ao_mask.tolist(),
                               data.z_valence.tolist(), data.basis_hash.tolist()):
        counts = []
        start = 0
        for l, limit in enumerate(CAPACITY):
            width = 2*l+1
            end = start + limit*width
            counts.append(sum(mask[start:end])//width)
            start = end
        rec = dict(shells=counts, valence=int(ne), digest=bytes(sha).hex())
        symbol = Element.from_Z(z).symbol
        if records.setdefault(symbol, rec) != rec:
            raise ValueError("Mixed pseudopotentials, orbitals or valences for " + symbol)
    verify(data, records)
    return records


def verify(data, records):
    if not records:
        raise ValueError("ABACUS EMC requires abacus_basis from the packed dataset")
    slots, valence = decode(records)
    z = data.z
    if (not len(z) or z.ndim != 1 or z.dtype != torch.long or data.z_valence.shape != z.shape
            or data.z_valence.dtype != torch.long or data.ao_mask.dtype != torch.bool):
        raise ValueError("Missing or invalid ABACUS species, valence or AO mask")
    if data.basis_hash.dtype != torch.uint8 or data.basis_hash.shape != (len(z),64):
        raise ValueError("Missing or invalid ABACUS basis identity")
    expected = torch.zeros((len(z),27), dtype=torch.bool, device=z.device)
    for number in z.unique().tolist():
        rows = z == number
        if number not in slots:
            raise ValueError(f"Undeclared ABACUS element {number}")
        mask = expected.new_zeros(27)
        mask[slots[number]] = True
        expected[rows] = mask
        digest = records[Element.from_Z(number).symbol]["digest"]
        ref = data.basis_hash.new_tensor(list(bytes.fromhex(digest)))
        if (data.basis_hash[rows] != ref).any() or (data.z_valence[rows] != valence[number]).any():
            raise ValueError("ABACUS orbital, pseudopotential or valence mismatch")
    observed = data.Son.reshape(len(z),27,27).diagonal(dim1=1,dim2=2) > .1
    if not torch.equal(expected, observed) or not torch.equal(expected, data.ao_mask.bool()):
        raise ValueError("ABACUS AO mask mismatch with configured basis or overlap")
