"""ABACUS collinear and no-SOC spinor graphs, in the input STRU image convention.

One SCF per directory. For frozen-density NSCF labels, supply the parent SCF
directory as moment_root. All internal geometry checks use double precision.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import warnings

import numpy as np
from pymatgen.core.periodic_table import Element
from scipy.sparse import csr_matrix
import torch
from torch_geometric.data import Data

from DFT_interfaces.abacus.abacus_csr import ABACUSCSRFile
from .basis import CAPACITY
from .conventions import CURRENT, hsr_format, sign_for_version, version
from .convergence import charge_record


BOHR_ANGSTROM = 0.5291770  # ABACUS source constant in both supported versions
IMAGE_TOL_BOHR = 1.e-5
HERMITIAN_TOL = 2.e-6  # Ha for H, dimensionless for S
Z_MOMENT_TOL = 1.e-7  # maximum absolute transverse moment in mu_B
Z_MATRIX_TOL = 1.e-9  # maximum absolute omitted H component in Ha
ORBITAL_TYPES = "SPDFGHI"


@dataclass
class Structure:
    labels: list[str]
    counts: list[int]
    lat0: float
    cell: np.ndarray
    positions: np.ndarray
    orbital_files: list[Path]
    pseudo_files: list[Path]

    @property
    def names(self):
        return [label for label, count in zip(self.labels, self.counts) for _ in range(count)]

    @property
    def identifiers(self):
        return [f"{label}{j+1}" for label, n in zip(self.labels, self.counts) for j in range(n)]


def _lines(path):
    lines = []
    for line in path.read_text().splitlines():
        line = re.split(r"#|//|!", line, maxsplit=1)[0].strip()
        if line:
            lines.append(line)
    return lines


def _params(path):
    rows = _lines(path)
    if not rows or rows[0].upper() != "INPUT_PARAMETERS":
        raise ValueError(f"Expected INPUT_PARAMETERS in {path}")
    params = {}
    for row in rows[1:]:
        fields = row.split()
        key = fields[0].lower()
        if len(fields) >= 2:
            if key in params and key in {"nspin", "suffix", "calculation", "nelec", "nelec_delta",
                                         "out_mul", "noncolin", "lspinorb", "sc_mag_switch",
                                         "out_mat_hs2", "out_hsr", "init_occ_mat", "dft_plus_u",
                                         "hubbard_u", "orbital_corr", "gga_grad", "sc_thr", "scf_thr"}:
                raise ValueError(f"Duplicate {key} in {path}")
            if key in {"orbital_corr", "hubbard_u"}:
                params[key] = tuple(float(x) for x in fields[1:])
            else:
                params[key] = fields[1]
    return params


def _flag(params, name):
    value = params.get(name, "0").strip(".").lower()
    if value not in ("t", "f", "true", "false", "0", "1"):
        raise ValueError(f"Invalid {name}: {value}")
    return value in ("t", "true", "1")


def _structure(root, params):
    path = root / params.get("stru_file", "STRU")
    lines = _lines(path)

    def after(name):
        if lines.count(name) != 1:
            raise ValueError(f"Expected one {name} in {path}")
        return lines.index(name) + 1

    first = after("ATOMIC_SPECIES")
    norb = after("NUMERICAL_ORBITAL")
    table = [line.split() for line in lines[first:norb-1]]
    if not table or any(len(row) < 3 for row in table):
        raise ValueError(f"Expected ATOMIC_SPECIES followed by NUMERICAL_ORBITAL in {path}")
    labels = [row[0] for row in table]
    if len(set(labels)) != len(labels) or int(params.get("ntype", 0)) not in (0, len(labels)):
        raise ValueError(f"Duplicate or inconsistent species in {path}")
    pp = [root / params.get("pseudo_dir", "./") / row[2] for row in table]
    orb = [root / params.get("orbital_dir", "./") / lines[norb+i].split()[0] for i in range(len(labels))]
    lat0 = float(lines[after("LATTICE_CONSTANT")])
    v = after("LATTICE_VECTORS")
    cell = np.array([row.split() for row in lines[v:v+3]], dtype=float) * lat0
    if (cell.shape != (3, 3) or not np.isfinite(cell).all() or lat0 <= 0
            or abs(np.linalg.det(cell)) < 1.e-12):
        raise ValueError(f"Invalid lattice in {path}")
    j = after("ATOMIC_POSITIONS")
    mode = lines[j]
    j += 1
    counts, positions = [], []
    for label in labels:
        if lines[j] != label:
            raise ValueError(f"Expected species {label} in {path}")
        n = int(lines[j+2])
        if n <= 0 or j+3+n > len(lines):
            raise ValueError(f"Invalid atom count for {label}")
        counts.append(n)
        positions.extend(line.split()[:3] for line in lines[j+3:j+3+n])
        j += n+3
    pos = np.array(positions, dtype=float)
    if pos.shape != (sum(counts), 3) or not np.isfinite(pos).all():
        raise ValueError(f"Invalid coordinates in {path}")
    if mode == "Direct":
        pos = pos @ cell
    elif mode == "Cartesian":
        pos *= lat0
    elif mode == "Cartesian_angstrom":
        pos /= BOHR_ANGSTROM
    elif mode != "Cartesian_au":
        raise ValueError(f"Unsupported coordinate unit {mode}")
    return Structure(labels, counts, lat0, cell, pos, orb, pp)


def _unique_match(pattern, text, context):
    matches = re.findall(pattern, text, re.M | re.I)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {context}, found {len(matches)}")
    return matches[0]


def image_shifts(stru, log):
    """Recover w in r_internal = r_STRU + w @ lattice. Do not wrap STRU."""
    names, identifiers = stru.names, stru.identifiers
    nat = int(_unique_match(r"^\s*TOTAL ATOM NUMBER\s*=\s*(\d+)", log, "atom count"))
    if nat != len(names) or set(re.findall(r"\bION\s*=\s*(\d+)", log)) - {"1"}:
        raise ValueError("Expected one fixed-geometry calculation with matching atom count")
    lines = [row.strip() for row in log.splitlines() if row.strip()]
    coords = [i for i, row in enumerate(lines) if re.match(r"^(DIRECT|CARTESIAN) COORDINATES\b", row)]
    lattice = [i for i, row in enumerate(lines) if row.startswith("Lattice vectors:")]
    if len(coords) != 1 or len(lattice) != 1:
        raise ValueError("Expected a single coordinate table and lattice in ABACUS log")
    row = lattice[0]
    if "in unit of a_0" not in lines[row]:
        raise ValueError("Unrecognized log lattice units")
    vectors = np.array([r.split() for r in lines[row+1:row+4]], dtype=float)
    if vectors.shape != (3, 3) or not np.allclose(vectors*stru.lat0, stru.cell, atol=1.e-8, rtol=1.e-5):
        raise ValueError("ABACUS log and STRU lattice disagree")
    scales = re.findall(r"^\s*lattice constant \(Bohr\)\s*=\s*(\S+)", log, re.M | re.I)
    if scales and not np.allclose(np.asarray(scales,float), stru.lat0, atol=1.e-8, rtol=1.e-5):
        raise ValueError("ABACUS log and STRU lattice scales disagree")
    row = coords[0]
    direct = lines[row].startswith("DIRECT")
    if not direct:
        scale = float(_unique_match(r"UNIT\s*=\s*(\S+)\s+Bohr", lines[row], "Cartesian scale"))
        if not np.isclose(scale, stru.lat0, atol=5.1e-9, rtol=0):
            raise ValueError("ABACUS log and STRU lattice scales disagree")
    if not re.match(r"^atom\s+x\s+y\s+z\b", lines[row+1]):
        raise ValueError("Missing ABACUS coordinate column header")
    prefix = "taud_" if direct else "tauc_"
    old = lines[row+2].startswith(prefix)
    expected = [prefix+name for name in identifiers] if old else names
    table = [x.split() for x in lines[row+2:row+2+nat]]
    if [x[0] for x in table] != expected:
        raise ValueError("ABACUS log and STRU atom order disagree")
    if sum(r.startswith(("taud_", "tauc_")) for r in lines) != (nat if old else 0):
        raise ValueError("Extra or missing taud/tauc rows")
    xyz = np.array([x[1:4] for x in table], dtype=float)
    if xyz.shape != (nat, 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid internal coordinates")
    delta = (xyz @ stru.cell if direct else xyz * stru.lat0) - stru.positions
    frac = np.linalg.solve(stru.cell.T, delta.T).T
    if not np.isfinite(frac).all() or np.max(np.abs(frac)) >= 2**52:
        raise ValueError("Unrepresentable periodic image")
    image = np.rint(frac).astype(np.int64)
    residual = np.linalg.norm(delta - image @ stru.cell, axis=1)
    if residual.max() > IMAGE_TOL_BOHR:
        raise ValueError(f"Nonintegral image shift at atom {residual.argmax()+1}: {residual.max()} Bohr")
    return image


def _rounded_moments(stru, path, spin):
    """Read the four-decimal Mulliken summary for cross-checking only."""
    text = path.read_text()
    rows = re.findall(r"^\s*total magnetism on atom(:?)\s+(\S+)\s+([^\n]+)", text, re.M | re.I)
    names = stru.names
    if len(rows) != len(names):
        raise ValueError(f"Unexpected number of per-atom Mulliken rows in {path}")
    values = []
    for i, (legacy, label, numbers) in enumerate(rows):
        if label != (names[i] if legacy else str(i+1)):
            raise ValueError(f"Mulliken atom order mismatch in {path}")
        row = numbers.split()
        if len(row) != spin-1:
            raise ValueError(f"Mulliken spin mismatch in {path}")
        values.append(row)
    return np.asarray(values, float)


def _moments(stru, log, spin, mulliken=None):
    """Read the high-precision Cartesian Mulliken table, not the subsequent polar or constraint table."""
    if not re.search(r"charge density convergence is achieved|#SCF IS CONVERGED#", log, re.I):
        raise ValueError("No positive SCF convergence marker")
    if re.search(r"convergence has not been achieved|SCF IS NOT CONVERGED", log, re.I):
        raise ValueError("Unconverged SCF log")
    title = "Total Magnetism (uB)" + (" x y z" if spin == 4 else "")
    rows = [" ".join(x.strip(" |").split()) for x in log.splitlines()]
    matches = [i for i, row in enumerate(rows) if row == title]
    if not matches:
        raise ValueError("Missing Cartesian Mulliken table: use out_mul 1 in SCF")
    # In nspin=2, a constraint table with the same title can follow Mulliken.
    j = matches[0] + 1
    while j < len(rows) and not rows[j].strip(" -+|="):
        j += 1
    fields = [x.split() for x in rows[j:j+len(stru.names)]]
    if len(fields) != len(stru.names) or any(len(f) != spin or f[0] != name
                                             for f, name in zip(fields, stru.identifiers)):
        raise ValueError("Mulliken atom labels, order or spin dimension disagree")
    moments = np.zeros((len(fields), 3))
    moments[:, 1-spin:] = np.array([x[1:] for x in fields], dtype=float)
    if mulliken is not None:
        numbered = mulliken.with_name("mullikeng1.txt")
        if numbered.is_file() and mulliken.is_file():
            raise ValueError(f"Mixed Mulliken generations: {mulliken.parent}")
        if numbered.is_file():
            mulliken = numbered
    if mulliken is not None and mulliken.is_file():
        summary = _rounded_moments(stru, mulliken, spin)
        if not np.allclose(moments[:,1-spin:], summary, rtol=0, atol=5.01e-5):
            raise ValueError(f"Log and Mulliken moments disagree in {mulliken}")
    lengths = np.linalg.norm(moments, axis=1)
    if not np.isfinite(lengths).all() or not np.any(lengths):
        raise ValueError("No finite magnetic signal")
    directions = np.divide(moments, lengths[:, None], out=np.zeros_like(moments), where=lengths[:, None] > 0)
    return lengths, directions


def _density_update(parent,log,params):
    """Reject the beta3 LCAO path that never updates rho after the lambda loop.

    The local compatibility build writes a record after dm2rho. An independent
    corrected build can also demonstrate a resolved, nonzero post-lambda DRHO.
    """
    if not _flag(params,"sc_mag_switch"):
        return None
    if version(log) in CURRENT:
        # Both releases rebuild rho from DMR in the outer LCAO skip_solve branch.
        if "Inner optimization for lambda begins" not in log:
            raise ValueError("Cannot verify that the LCAO DeltaSpin lambda loop ran")
        constraint = _constraint_report(Path(parent),params)
        if constraint["status"]!="met_requested":
            raise ValueError(f"Final DeltaSpin iteration did not verify the requested sc_thr: {constraint}")
        return dict(method="outer_dm2rho",version=version(log),constraint=constraint)
    if version(log)!="3.11.0-beta3":
        return dict(method="other_version")
    marker = log.count("EMC beta3: DeltaSpin LCAO dm2rho completed")
    path = Path(parent)/"stdout.txt"
    text = path.read_text(errors="replace") if path.is_file() else ""
    section = text.partition("Inner optimization for lambda begins")[2]
    steps = []
    for line in section.splitlines():
        row = line.split()
        if len(row)>=6 and re.fullmatch(r"[A-Za-z]+\d+",row[0]):
            try:
                values = [float(v) for v in row[1:]]
            except ValueError:
                continue
            if np.isfinite(values).all():
                steps.append((row[0],values[-3],values[-2]))
    if marker:
        method = "dm2rho_record"
    elif steps and all(drho>0 for _,_,drho in steps):
        method = "post_lambda_residual"
        warnings.warn("Check that this beta3 build updates LCAO density after DeltaSpin. "
                      "Found nonzero post-lambda DRHO but no local dm2rho record.")
    else:
        raise ValueError(f"{parent}: unverified DeltaSpin density update in ABACUS 3.11.0-beta3. "
                         "The stock LCAO lambda loop leaves rho unchanged (DRHO=0). Use a corrected "
                         "build, retain stdout.txt, and recompute this parent and its NSCF label.")
    result = dict(method=method,dm2rho_records=marker)
    if steps:
        name,energy,drho = steps[-1]
        result.update(final_step=name,final_ediff_eV=energy,final_drho=drho)
    return result


def _constraint_report(parent,params):
    """Inspect the final lambda loop only. Mulliken moments use a different projector."""
    path = parent/"stdout.txt"
    running = parent/("OUT."+params.get("suffix","ABACUS"))/"running_scf.log"
    if running.is_file() and "Inner optimization for lambda begins" in running.read_text(errors="replace"):
        path = running
    report = dict(log_path=str(path),status="unverified")
    if path.name=="stdout.txt":
        report["stdout"] = str(path)
    if path.is_file():
        contents = path.read_text(errors="replace")
        text = contents.rsplit("Inner optimization for lambda begins",1)[-1]
        matches = list(re.finditer(r"Step \(Outer -- Inner\)\s*=\s*(\d+)\s*--\s*(\d+)\s*RMS\s*=\s*(\S+)",text))
        if matches:
            last = matches[-1]
            criterion = re.search(r"(?:Meet convergence criterion\s*\(|lambda loop converged\s*\(\s*RMS)\s*<\s*([^\s)]+)",
                                  text[last.end():])
            rms = float(last[3])
            user_thr = params.get("sc_thr")
            if user_thr is None and version(contents) in CURRENT:
                # ABACUS prints this even when sc_thr defaults to 1e-6.
                logged = re.search(r"Con?vergence criterion for the iteration:\s*(\S+)",text,re.I)
                user_thr = logged[1] if logged else 1.e-6
            requested = float(user_thr) if user_thr is not None else None
            if requested is not None and (not np.isfinite(requested) or requested<0):
                raise ValueError(f"Invalid sc_thr in {parent}")
            if not np.isfinite(rms) or rms<0:
                raise ValueError(f"Invalid constraint residual in {path}")
            effective = float(criterion[1]) if criterion else None
            status = "unverified"
            if effective is not None and np.isfinite(effective) and rms<=effective:
                status = "met_effective"
                if requested is not None:
                    status = "met_requested" if rms<=requested else "looser_than_requested"
            report.update(status=status,outer=int(last[1]),inner=int(last[2]),rms_muB=rms,
                          requested_muB=requested,effective_muB=effective)
    if report["status"]!="met_requested":
        warnings.warn(f"Review final SCF constraint convergence separately from charge: {report}")
    return report


def _parse_basis(orbital_path, pseudo_path, label, layout):
    orb = orbital_path.read_bytes()
    pp = pseudo_path.read_bytes()
    header = orb[:4096].decode(errors="replace")
    element = _unique_match(r"^\s*Element\s+(\S+)", header, f"Element in {orbital_path}")
    if label != element and re.fullmatch(re.escape(element)+r"(?:\d+|[_-][\w-]+)", label) is None:
        raise ValueError(f"Label {label} is inconsistent with orbital element {element}")
    rcut = float(_unique_match(r"^\s*Radius Cutoff\(a\.u\.\)\s+(\S+)", header, "orbital cutoff"))
    lmax = int(_unique_match(r"^\s*Lmax\s+(\d+)", header, "Lmax"))
    if lmax >= len(layout) or not np.isfinite(rcut) or rcut <= 0:
        raise ValueError(f"Invalid orbital cutoff or angular momentum in {orbital_path}")
    slots = []
    offset = 0
    for l, capacity in enumerate(layout):
        if l <= lmax:
            pat = rf"^\s*Number of {ORBITAL_TYPES[l]}orbital\s*-->\s*(\d+)"
            count = int(_unique_match(pat, header, f"orbital shell l={l} in {orbital_path}"))
            if count > capacity:
                raise ValueError(f"{orbital_path} exceeds l={l} capacity of {layout}")
            slots.extend(range(offset, offset+count*(2*l+1)))
        offset += capacity*(2*l+1)
    if not slots:
        raise ValueError(f"Empty basis in {orbital_path}")
    upf = pp.decode(errors="replace")
    # UPF2 or legacy UPF1. Do not infer valence from the element alone.
    match = re.search(r"<PP_HEADER\b([^>]*)>", upf, re.I)
    if not match:
        raise ValueError(f"UPF header missing: {pseudo_path}")
    attrs = match[1]
    if re.search(r"\bz_valence\s*=", attrs, re.I):
        symbol = _unique_match(r"""\belement\s*=\s*["']\s*([A-Za-z]+)\s*["']""", attrs, "UPF element")
        value = _unique_match(r"""\bz_valence\s*=\s*["']\s*([^'"]+)["']""", attrs, "UPF z_valence")
    else:
        block = upf[match.end():].split("</PP_HEADER>")[0]
        symbol = _unique_match(r"^\s*([A-Za-z]+)\s+Element\b", block, "UPF1 element")
        value = _unique_match(r"^\s*(\S+)\s+Z\s+valence\b", block, "UPF1 z_valence")
    valence = float(value.strip().replace("D", "E").replace("d", "e"))
    if element != symbol or not valence.is_integer() or valence <= 0:
        raise ValueError(f"Element mismatch or nonintegral valence: {pseudo_path}")
    digest = hashlib.sha256(orb).digest() + hashlib.sha256(pp).digest()
    return Element(element).Z, int(valence), rcut, np.asarray(slots), np.frombuffer(digest, np.uint8)


def _basis(stru, layout):
    if not layout or any(type(x) is not int or x < 0 for x in layout):
        raise ValueError("Invalid AO shell capacities")
    records, by_z = [], {}
    for symbol, n, orbital, pseudo in zip(stru.labels, stru.counts, stru.orbital_files, stru.pseudo_files):
        record = _parse_basis(orbital, pseudo, symbol, layout)
        z, _, _, _, digest = record
        if by_z.setdefault(z, digest.tobytes()) != digest.tobytes():
            raise ValueError(f"Two radial bases or pseudopotentials for one element: {symbol}")
        records.extend([record]*n)
    z, valence, radii, slots, digest = zip(*records)
    mask = np.zeros((len(z), sum((2*l+1)*v for l, v in enumerate(layout))), dtype=bool)
    for i, ids in enumerate(slots):
        mask[i, ids] = True
    return np.asarray(z), np.asarray(valence), np.asarray(radii), slots, np.stack(digest), mask


def _case(root, mode, layout, read_moments, *, charge=None):
    params = _params(root/"INPUT")
    if params.get("calculation", "scf").lower() != mode or params.get("basis_type", "pw").lower() != "lcao":
        raise ValueError(f"Expected a fixed-geometry LCAO {mode} in {root}")
    spin = 4 if _flag(params, "noncolin") else int(params.get("nspin", 1))
    if spin not in (2, 4) or _flag(params, "lspinorb"):
        raise ValueError("ABACUS EMC requires nspin=2 or noncollinear nspin=4 without SOC")
    if mode == "nscf" and params.get("init_chg", "atomic").lower() != "file":
        raise ValueError("Use the parent SCF charge (init_chg file) for NSCF labels")
    if read_moments and not _flag(params, "out_mul"):
        raise ValueError("SCF must include out_mul 1")
    output = root / ("OUT."+params.get("suffix", "ABACUS"))
    log = (output / f"running_{mode}.log").read_text()
    if not re.search(r"^\s*Finish\s+Time\s*:", log, re.M):
        raise ValueError(f"No normal completion marker in {output}/running_{mode}.log")
    stru = _structure(root, params)
    images = image_shifts(stru, log)
    basis = _basis(stru, layout)
    valence = basis[1]
    # cal_nelec_nband.cpp applies nelec_delta after the automatic or explicit value.
    count = float(params.get("nelec", 0)) or valence.sum()
    count += float(params.get("nelec_delta", 0))
    if not np.isfinite(count) or count <= 0:
        raise ValueError("Invalid electronic filling")
    logged = re.findall(r"^\s*valence electrons\s*=\s*(\S+)", log, re.M | re.I)
    if logged and not np.array_equal(np.repeat(np.asarray(logged, float), stru.counts), valence):
        raise ValueError("UPF valence inconsistent with running log")
    snapshots = [p for p in (output/"INPUT",output/"INPUT.info") if p.is_file()]
    if len(snapshots)>1:
        raise ValueError(f"Mixed versions of ABACUS INPUT snapshots in {output}")
    if snapshots:
        actual = _params(snapshots[0])
        for key in ("lspinorb", "noncolin", "sc_mag_switch", "out_mul"):
            if key in actual and _flag(actual, key) != _flag(params, key):
                raise ValueError(f"Input/output mismatch for {key}")
        if ("out_hsr" in actual or "out_mat_hs2" in actual) and hsr_format(params)!=hsr_format(actual):
            raise ValueError("Input/output mismatch for out_hsr or out_mat_hs2")
        if "init_occ_mat" in actual and int(actual["init_occ_mat"])!=int(params.get("init_occ_mat",params.get("omc",0))):
            raise ValueError("Input/output mismatch for init_occ_mat")
        if actual.get("calculation",mode).lower() != mode:
            raise ValueError("Input/output calculation mismatch")
        if int(actual.get("nspin", spin)) != spin:
            raise ValueError("Input/output nspin mismatch")
        if "gga_grad" in actual and int(actual["gga_grad"])!=int(params.get("gga_grad",0)):
            raise ValueError("Input/output mismatch for gga_grad")
        if mode=="scf":
            for key in ("scf_thr","sc_thr"):
                if key in actual and key in params and not np.isclose(
                        float(actual[key]),float(params[key]),atol=0.,rtol=1.e-5):
                    raise ValueError(f"Input/output mismatch for {key}")
        for key in ("ecutwfc","dft_plus_u","nelec_delta","nelec","onsite_radius","hubbard_u","orbital_corr"):
            if key in actual and (key in params or key in ("dft_plus_u","nelec_delta")):
                before,after = [np.asarray(x,dtype=float) for x in (params.get(key,0),actual[key])]
                if before.shape!=after.shape or not np.allclose(before,after,atol=1.e-8,rtol=1.e-6):
                    raise ValueError(f"Input/output mismatch for {key}")
    if version(log) in CURRENT:
        prescription = int(params.get("gga_grad",0))
        if prescription not in (0,1,2) or (spin==2 and prescription!=0):
            raise ValueError("Nonzero gga_grad is a spinor prescription. Use a matching nspin=4 "
                             "z reference, not nspin=2 with the same keyword.")
        if mode=="scf":
            # Screen, stage, direct packing and random starts use the same acceptance test.
            check = charge_record(root,log,actual if snapshots and "scf_thr" in actual else params)
            if not check["charge_converged"]:
                raise ValueError(f"Missing SCF convergence marker or final DRHO not below scf_thr: {check}")
            if charge is not None:
                charge.update(check)
    return params, output, log, spin, stru, images, basis, count


def _matrix_files(out, spin):
    if (out/"MAT").is_dir() and any((out/"MAT").glob("*_nao.csr")):
        if any(out.glob("*_nao.csr")) or any(out.glob("data-?R-sparse_SPIN*.csr")):
            raise ValueError(f"Mixed ABACUS CSR layouts in {out}")
        out = out/"MAT"
    names = [["data-HR-sparse_SPIN0.csr", "data-HR-sparse_SPIN1.csr", "data-SR-sparse_SPIN0.csr"]]
    names.extend([[f"{name}{step}_nao.csr" for name in ("hrs1", "hrs2", "srs1")] for step in ("", "g1")])
    groups = [[out/name for name in group] for group in names]
    groups = [group for group in groups if any(p.exists() for p in group)]
    if len(groups) != 1:
        raise ValueError(f"Missing or mixed ABACUS CSR formats in {out}")
    up, down, overlap = groups[0]
    if up.name.startswith("hrs"):
        # Since late 3.11 betas a spin-independent S is named sr[g1]_nao.
        newer = out/overlap.name.replace("srs1","sr",1)
        if newer.is_file():
            overlap = newer
    extra = {p for pattern in ("hrs*_nao.csr","sr*_nao.csr","data-[HS]R-sparse_SPIN*.csr")
             for p in out.glob(pattern)} - {up,down,overlap}
    if not up.is_file() or not overlap.is_file() or down.is_file() != (spin == 2) or extra:
        raise ValueError(f"Expected single-frame CSR files for nspin={spin} in {out}")
    return [up, down, overlap] if spin == 2 else [up, overlap]


def _frame(path):
    with Path(path).open() as stream:
        first = stream.readline().strip()
    if re.fullmatch(r"STEP\s*:\s*0", first):
        return "step-0"
    if re.fullmatch(r"---\s*Ionic Step\s+1\s*---", first):
        return "ionic-step-1"
    if re.fullmatch(r"Ionic_Step\s+1(?:\s+#.*)?",first):
        return "ionic-step-1-modern"
    if first.startswith("Matrix Dimension of"):
        return "legacy"
    raise ValueError(f"Expected a single initial ionic step in {path}")


def _check_header(reader, stru, images, spin, channel, is_overlap):
    label = "S" if is_overlap else "H"
    if reader.structure is None:
        with reader.path.open() as stream:
            line = stream.readline()
            if line.strip().upper().startswith("STEP"):
                line = stream.readline()
            if not re.search(rf"\b{label}\(R\)", line):
                raise ValueError(f"Expected {label}(R) in {reader.path}")
        return
    if reader.representation_note and "fold" in reader.representation_note.lower():
        raise ValueError("Gamma-folded H/S cannot recover real-space translations")
    # HContainer writes the number of exported files rather than input nspin.
    nfiles = 1 if is_overlap or spin == 4 else 2
    if (reader.label, reader.nspin, reader.spin_index) != (label, nfiles, 1 if is_overlap else channel+1):
        raise ValueError(f"Wrong HContainer channel or spin in {reader.path}")
    record = reader.structure
    if (list(record.species) != stru.labels or list(record.atom_counts) != stru.counts
            or not np.isclose(record.lattice_constant_angstrom, stru.lat0 * BOHR_ANGSTROM, rtol=1.e-5)
            or not np.allclose(record.lattice_vectors, stru.cell / stru.lat0, rtol=1.e-5, atol=1.e-8)
            or not np.allclose(record.direct_positions @ stru.cell, stru.positions + images @ stru.cell,
                               atol=IMAGE_TOL_BOHR, rtol=0)):
        raise ValueError(f"CSR geometry mismatch: {reader.path}")


def _blocks(path, stru, images, spin, channel, is_overlap, slots):
    """Yield nonzero atom blocks keyed by the STRU representative convention."""
    reader = ABACUSCSRFile(str(path))
    _check_header(reader, stru, images, spin, channel, is_overlap)
    sizes = np.asarray([len(x) for x in slots]) * (2 if spin == 4 else 1)
    limits = np.r_[0, sizes.cumsum()]
    if limits[-1] != reader.no_u:
        raise ValueError(f"CSR dimension {reader.no_u} disagrees with basis {limits[-1]}: {path}")
    owner = np.repeat(np.arange(len(sizes)), sizes)
    seen = set()
    for entry in reader.iter_blocks(is_soc=spin == 4):
        r = entry.cell_shift
        if r in seen:
            raise ValueError(f"Duplicate translation {r} in {path}")
        seen.add(r)
        if not len(entry.values):
            continue
        mat = csr_matrix((entry.values, entry.columns, entry.row_pointers), shape=(reader.no_u,)*2)
        mat.eliminate_zeros()
        rows = np.repeat(owner, np.diff(mat.indptr))
        pairs = rows*len(sizes) + owner[mat.indices]
        for pair in np.unique(pairs):
            i, j = divmod(int(pair), len(sizes))
            dense = mat[limits[i]:limits[i+1], limits[j]:limits[j+1]].toarray()
            if spin == 4:
                if is_overlap:
                    spatial = dense[::2, ::2].real
                    if not np.allclose(dense, np.kron(spatial, np.eye(2)), rtol=0, atol=1.e-8):
                        raise ValueError(f"Expected real S times spin identity in {path}")
                    dense = spatial
                else:
                    # Interleaved (AO,spin) -> (spin,AO) on both axes.
                    dense = dense.reshape(-1, 2, len(slots[j]), 2).transpose(1, 0, 3, 2)
                    dense = dense.reshape(sizes[i], sizes[j])
            shift = np.asarray(r) + images[j] - images[i]
            yield (i, j, *shift), dense if is_overlap else 0.5*dense  # Ry -> Ha
    if (0, 0, 0) not in seen:
        raise ValueError(f"No on-site translation in {path}")


def _reverse(key):
    i, j, x, y, z = key
    return j, i, -x, -y, -z


def _require_copy(path, source):
    """A symlink or a byte-identical copy of the converged source is acceptable."""
    if not source.is_file() or not path.is_file() or not source.stat().st_size:
        raise ValueError(f"Missing SCF restart file: {source} or {path}")
    if path.samefile(source):
        return
    with source.open("rb") as a, path.open("rb") as b:
        while True:
            block = a.read(1024*1024)
            if block != b.read(1024*1024):
                raise ValueError(f"Restart mismatch: {path} differs from {source}")
            if not block:
                return


def _check_density_header(source, spin):
    # Both ABACUS versions use native int32, float64 and complex128 records.
    with source.open("rb") as f:
        head = np.fromfile(f,dtype=np.int32,count=5)
    if (len(head) != 5 or head[0] not in (3,12) or head[4] != head[0]
            or head[3] != spin or head[2] < 1):
        raise ValueError(f"Restart spin or header mismatch: {source}")
    ng = int(head[2])
    if source.stat().st_size != 20 + 80 + 8 + 12*ng + spin*(8+16*ng):
        raise ValueError(f"Restart size mismatch: {source}")


def _check_cubes(paths, spin, structure):
    """Check one complete set of ABACUS real-space density components."""
    shape = None
    precision = []
    for path in paths:
        with path.open("rb") as stream:
            try:
                stream.readline()
                directions = int(stream.readline().split()[0])
                atoms = int(stream.readline().split()[0])
                axes = np.asarray([stream.readline().split() for _ in range(3)],float)
                if axes.shape!=(3,4) or not np.isfinite(axes).all():
                    raise ValueError("Malformed cube grid")
                n = axes[:,0].astype(int)
                if (directions!=spin or atoms!=len(structure.names) or np.any(n<1) or
                        not np.array_equal(n,axes[:,0]) or (shape is not None and shape!=tuple(n))
                        or (abs(axes[:,1:]*n[:,None]-structure.cell)>n[:,None]*5.1e-7).any()):
                    raise ValueError("Incompatible cube spin, atoms or grid")
                shape = tuple(n)
                for _ in range(atoms):
                    if len(stream.readline().split())!=5:
                        raise ValueError("Incomplete cube atom table")
                count = 0
                while True:
                    chunk = b"".join(stream.readlines(1 << 20))
                    if not chunk:
                        break
                    if count==0:
                        token = chunk.split(None,1)[0].lower().split(b"e")[0]
                        precision.append(len(token.partition(b".")[2]))
                    values = np.fromstring(chunk,dtype=float,sep=" ")
                    if not np.isfinite(values).all() or len(values)!=len(chunk.split()):
                        raise ValueError("Invalid cube density")
                    count += len(values)
                if count!=int(np.prod(n)):
                    raise ValueError("Incomplete cube density")
            except (ValueError,IndexError,OverflowError) as err:
                raise ValueError(f"Invalid density cube {path}: {err}") from err
    if len(paths)!=spin:
        raise ValueError(f"Expected {spin} density components")
    if min(precision)<10:
        warnings.warn("Low precision cube density. Use out_chg 1 10 or higher and verify restart bands.")
    return dict(format="cube",grid=[int(x) for x in shape],decimal_places=min(precision))


def _check_restart(root, output, log, params, scf_out, spin, structure):
    """Check actual density sources from charge_init.cpp, including spin count."""
    pattern = r"^\s*Read (?:in the charge density|electron density from file):\s*(\S+)"
    files = [root/x for x in re.findall(pattern, log, re.M)]
    if not files or _flag(params, "restart_load") or re.search(r"rearrange (charge|electron) density", log):
        raise ValueError("Expected a direct, complete SCF density restart in the NSCF log")
    suffix = scf_out.name[len("OUT."):]
    if len(files) == 1 and files[0].name.endswith("-CHARGE-DENSITY.restart"):
        source = scf_out/(suffix+"-CHARGE-DENSITY.restart")
        _require_copy(files[0],source)
        _check_density_header(source,spin)
        density = dict(format="binary")
    else:
        expected = [[pattern.format(i) for i in range(1,spin+1)]
                    for pattern in ("chgs{}.cube", "SPIN{}_CHG.cube")]
        if [p.name for p in files] not in expected:
            raise ValueError(f"Expected all {spin} SCF spin density files")
        for path in files:
            _require_copy(path,scf_out/path.name)
        density = _check_cubes(files,spin,structure)
    if int(params.get("dft_plus_u",0)) and version(log) in CURRENT:
        mode = int(params.get("init_occ_mat",params.get("omc",0)))
        if mode!=0:
            raise ValueError("Use init_occ_mat=0 with a frozen-density NSCF label")
        directory = params.get("read_file_dir","auto")
        directory = output if directory=="auto" else root/directory
        if any(path.parent.resolve()!=directory.resolve() for path in files):
            raise ValueError("Density and occupation matrix read directories disagree")
        matrices = re.findall(r"^\s*DFT\+U:\s*read occupation matrix from\s+(\S+)",log,re.M)
        occupation = directory/"occ_mat.txt"
        if len(matrices)!=1 or (root/matrices[0]).resolve()!=occupation.resolve():
            raise ValueError("Missing or inconsistent ABACUS DFT+U occupation readback in NSCF log")
        _require_copy(occupation,scf_out/"occ_mat.txt")
        density["occupation"] = str(occupation)
    elif int(params.get("dft_plus_u",0)):
        # Legacy Plus_U reads onsite.dm from the output directory.
        occupancy = root/"initial_onsite.dm" if int(params.get("omc",0)) else output/"onsite.dm"
        _require_copy(occupancy,scf_out/"onsite.dm")
    return density


def _assemble(paths, stru, images, spin, basis, lengths, directions, nelec):
    if len({_frame(path) for path in paths}) != 1:
        raise ValueError("Inconsistent H/S ionic-step headers")
    z, valence, radii, slots, digest, mask = basis
    nat, width = mask.shape
    onsite = [(i, i, 0, 0, 0) for i in range(nat)]
    matrices = []
    keys = set()
    for channel, path in enumerate(paths):
        is_overlap = channel == len(paths)-1
        table = dict(_blocks(path, stru, images, spin, channel, is_overlap, slots))
        if not is_overlap and not table:
            raise ValueError(
                f"Empty Hamiltonian channel {channel+1} in {path}. Check the ABACUS H(R) writer "
                "(known nspin=2 issue in 3.11.0-beta3); do not use zero matrices as labels."
            )
        if is_overlap and not all(k in table for k in onsite):
            raise ValueError(f"Missing diagonal overlap blocks in {path}")
        for key, block in table.items():
            partner = table.get(_reverse(key))
            error = np.max(np.abs(block if partner is None else block-partner.T.conj()))
            if error > HERMITIAN_TOL:
                raise ValueError(f"Non-Hermitian {path} at {key}: {error}")
            if is_overlap:
                i, j = key[:2]
                delta = stru.positions[j]-stru.positions[i] + key[2:] @ stru.cell
                if np.linalg.norm(delta) > radii[i]+radii[j]+IMAGE_TOL_BOHR and np.max(np.abs(block)) > 1.e-7:
                    raise ValueError(f"Overlap outside orbital support at {key}: check cell images and basis")
        matrices.append(table)
        keys.update(table)
    # Use the union of H(up), H(down), S and both directions, independent of file ordering.
    keys.update({_reverse(key) for key in keys})
    edges = sorted(keys.difference(onsite))
    lookup = {k: i for i, k in enumerate(edges)}
    edge_index = np.asarray([k[:2] for k in edges], dtype=np.int64).reshape(-1, 2).T.copy()
    cell_shift = np.asarray([k[2:] for k in edges], dtype=np.int64).reshape(-1, 3)
    inverse = np.asarray([lookup[_reverse(k)] for k in edges], dtype=np.int64)
    g = Data(z=torch.from_numpy(z), pos=torch.from_numpy(stru.positions), cell=torch.from_numpy(stru.cell[None]),
             node_counts=torch.tensor([nat]), spin_length=torch.from_numpy(lengths),
             spin_vec=torch.from_numpy(directions), edge_index=torch.from_numpy(edge_index),
             inv_edge_idx=torch.from_numpy(inverse), cell_shift=torch.from_numpy(cell_shift),
             nbr_shift=torch.from_numpy(cell_shift @ stru.cell), image_shift=torch.from_numpy(images),
             ao_mask=torch.from_numpy(mask), z_valence=torch.from_numpy(valence),
             basis_hash=torch.from_numpy(digest), nelec=torch.tensor([nelec], dtype=torch.float64))
    combined = [np.r_[ids, width+ids] for ids in slots]
    for name, order in [("on", onsite), ("off", edges)]:
        size = len(order)
        overlap = np.zeros((size, width, width), dtype=np.float64)
        if spin == 4:
            real = np.zeros((size, 2*width, 2*width), dtype=np.float64)
            imag = np.zeros_like(real)
        else:
            real = np.zeros((size, 2, width, width), dtype=np.float64)
        for row, key in enumerate(order):
            i, j = key[:2]
            indices = np.ix_(slots[i], slots[j])
            for channel, matrix in enumerate(matrices):
                direct = matrix.get(key)
                partner = matrix.get(_reverse(key))
                if direct is None and partner is None:
                    continue
                # Only roundoff below the above hard bound can enter this projection.
                block = ((0 if direct is None else direct) +
                         (0 if partner is None else partner.T.conj())) * 0.5
                if channel == len(matrices)-1:
                    overlap[row][indices] = block
                elif spin == 2:
                    real[row, channel][indices] = block
                else:
                    both = np.ix_(combined[i], combined[j])
                    real[row][both] = block.real
                    imag[row][both] = block.imag
        g["S"+name] = torch.from_numpy(overlap).flatten(1)
        g["H"+name] = torch.from_numpy(real).flatten(1 if spin == 4 else 2)
        if spin == 4:
            g["iH"+name] = torch.from_numpy(imag).flatten(1)
    observed = g.Son.numpy().reshape(nat, width, width).diagonal(axis1=1, axis2=2) > 0.1
    if not np.array_equal(mask, observed):
        raise ValueError("Son diagonal does not match actual .orb shells")
    return g


def _dft_settings(params, stru, basis, release=None):
    """Normalize spin-independent input settings for comparisons across cells."""
    settings = {"dft_functional": params.get("dft_functional", "default").lower(),
                "dft_plus_u": int(params.get("dft_plus_u", 0))}
    if release in CURRENT:
        # The regularized spin-density prescription (gga_grad=2) can change
        # both energies and magnetic response. Do not mix it with the default.
        settings.update(abacus_version=release,flip_y_sign=sign_for_version(release),
                        gga_grad=int(params.get("gga_grad",0)))
    if settings["dft_plus_u"]:
        # Keep the entire per-type vectors. Sort by element when the type
        # counts permit it, so different type ordering alone is immaterial.
        positions = np.r_[0, np.cumsum(stru.counts)[:-1]]
        numbers = basis[0][positions]
        for key in ("hubbard_u", "orbital_corr"):
            values = params.get(key, ())
            if len(values) == len(numbers):
                by_z = {}
                for z, value in zip(numbers,values):
                    if by_z.setdefault(str(z),value) != value:
                        raise ValueError(f"Different {key} for the same element Z={z}")
                settings[key] = by_z
            else:
                settings[key] = values
        settings["onsite_radius"] = float(params["onsite_radius"]) if "onsite_radius" in params else None
    return json.dumps(settings,sort_keys=True,allow_nan=False)


def pack(root, *, layout=CAPACITY, moment_root=None):
    """Return a single PyG Data graph; H is in Ha, positions and shifts are in Bohr.

    root contains INPUT, STRU, OUT.<suffix> and accessible orbital/UPF files.
    Set moment_root to use SCF moments with a separate unconstrained NSCF label run.
    No placeholder H0 is generated. No moment cutoff is applied here.
    """
    root = Path(root).expanduser().resolve()
    single = moment_root is None
    charge = {}
    case = _case(root, "scf" if single else "nscf", layout, single,charge=charge)
    params, out, log, spin, stru, images, basis, count = case
    if _flag(params, "sc_mag_switch"):
        raise ValueError("Do not train on constrained Hamiltonians. Supply unconstrained labels and moment_root.")
    if hsr_format(params)!=1 or _flag(params, "gamma_only"):
        raise ValueError("Use text out_hsr 1 (legacy out_mat_hs2 1) with gamma_only 0 for the labels")
    paths = _matrix_files(out,spin)
    headers = []
    for path in paths:
        with path.open() as stream:
            headers.append(stream.readline())
    release = version(log+"\n"+"\n".join(headers))
    if (paths[-1].name in {"sr_nao.csr","srg1_nao.csr"} or
            any(s.lstrip().startswith("Ionic_Step") for s in headers)) and release not in CURRENT:
        raise ValueError("Identify the ABACUS version before using a newer HContainer spin convention")
    sign = sign_for_version(release)
    if single:
        scf_log, scf_out = log, out
    else:
        parent = Path(moment_root).expanduser().resolve()
        scf, scf_out, scf_log, nspin, source, _, source_basis, n = _case(parent, "scf", layout, True,charge=charge)
        if version(scf_log)!=release:
            raise ValueError("SCF/NSCF ABACUS version mismatch")
        if int(scf.get("gga_grad",0))!=int(params.get("gga_grad",0)):
            raise ValueError("SCF/NSCF disagree on gga_grad")
        if (spin != nspin or source.names != stru.names or abs(count-n) > 1.e-8
                or not np.array_equal(source_basis[4], basis[4])
                or not np.allclose(source.positions, stru.positions, atol=1.e-8, rtol=0)
                or not np.allclose(source.cell, stru.cell, atol=1.e-8, rtol=0)):
            raise ValueError("SCF/NSCF geometry, spin, basis, species or filling mismatch")
        for key in ("dft_functional", "dft_plus_u", "hubbard_u", "orbital_corr",
                    "ecutwfc", "ecutrho", "nx", "ny", "nz"):
            if scf.get(key) != params.get(key):
                raise ValueError(f"SCF/NSCF disagree on {key}")
        if int(params.get("dft_plus_u",0)) and scf.get("onsite_radius") != params.get("onsite_radius"):
            raise ValueError("SCF/NSCF disagree on onsite_radius")
        density = _check_restart(root, out, log, params, scf_out, spin, source)
        density_update = _density_update(parent,scf_log,scf)
    lengths, directions = _moments(stru, scf_log, spin, scf_out/"mulliken.txt")
    graph = _assemble(paths, stru, images, spin, basis, lengths, directions, count)
    graph.emc_dft = _dft_settings(params,stru,basis,release)
    # Retain provenance separately from the identity shared across supercells.
    origin = params if single else scf
    numerical = ("ecutwfc","ecutrho","nx","ny","nz","scf_thr","scf_nmax","ks_solver",
                 "smearing_method","smearing_sigma","symmetry","sc_thr","sc_scf_thr","sc_drop_thr",
                 "scf_thr_type","gga_grad","sc_direction_only","mixing_type","mixing_ndim","mixing_beta","mixing_beta_mag","mixing_dmr",
                 "mixing_restart","mixing_angle","mixing_gg0","mixing_gg0_mag")
    graph.abacus_origin = json.dumps(dict(
        label=str(root),moments=str(root if single else parent),nspin=spin,version=release,flip_y_sign=sign,
        label_mode="scf" if single else "nscf",constrained_scf=_flag(origin,"sc_mag_switch"),
        density_update=None if single else density_update,
        restart=None if single else density,charge_check=charge or None,
        constraint=((density_update.get("constraint") or _constraint_report(parent,origin))
                    if not single and _flag(origin,"sc_mag_switch") else None),
        scf_input={k:origin[k] for k in numerical if k in origin},
        csr_format="HContainer" if paths[0].name.startswith("hrs") else "legacy"
    ),sort_keys=True)
    return graph


def as_collinear(graph):
    """Extract two real z channels only when no appreciable spinor component is lost.

    Input is a verified no-SOC, nspin=4 graph from pack(). Keep this opt-in,
    since a noncollinear SCF can rotate away from its initial z directions.
    """
    origin = json.loads(graph.abacus_origin)
    if origin["nspin"] != 4 or "iHon" not in graph or "iHoff" not in graph:
        raise ValueError("Expected a no-SOC nspin=4 graph for --reference-spinor-z")
    vectors = graph.spin_vec * graph.spin_length[:, None]
    transverse = float(torch.linalg.vector_norm(vectors[:, :2], dim=1).max())
    if not np.isfinite(transverse) or transverse > Z_MOMENT_TOL:
        raise ValueError(f"Non-collinear transverse moment {transverse} mu_B in z reference")
    g = Data(**{k: v for k, v in graph if k not in ("Hon", "Hoff", "iHon", "iHoff")})
    g.spin_length = vectors[:, 2].abs()
    g.spin_vec = torch.zeros_like(vectors)
    g.spin_vec[:, 2] = vectors[:, 2].sign()
    width = graph.ao_mask.shape[1]
    residual = 0.
    for name in ("Hon", "Hoff"):
        matrix = graph[name].reshape(-1, 2, width, 2, width)
        if matrix.numel():
            for block in (matrix[:, 0, :, 1], matrix[:, 1, :, 0], graph["i"+name]):
                err = float(block.abs().max())
                if not np.isfinite(err) or err > Z_MATRIX_TOL:
                    raise ValueError(f"Spin mixing or complex {name} in z reference: {err} Ha")
                residual = max(residual, err)
        g[name] = torch.stack((matrix[:, 0, :, 0], matrix[:, 1, :, 1]), dim=1).flatten(2)
    for s in (0, 1):
        if not (torch.any(g.Hon[:, s]) or torch.any(g.Hoff[:, s])):
            raise ValueError(f"Empty Hamiltonian channel {s+1} in z reference")
    origin.update(reference_spinor_z=True, omitted_max_Ha=residual, transverse_max_muB=transverse)
    g.abacus_origin = json.dumps(origin, sort_keys=True)
    return g
