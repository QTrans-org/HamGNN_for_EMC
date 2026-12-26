"""ABACUS EMC workflow. All output directories must be new."""
from pathlib import Path
import hashlib
import json
import warnings
import numpy as np
import h5py
import yaml
from natsort import natsorted
from .basis import describe, settings, check_settings, verify_origin

SPLIT_SEED = 42


def write_yaml(filename, config):
    with filename.open("x") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)


def direction_record(graph,ids,directions):
    """Screen for rotations of the same ordered spin pattern, independent of lengths.

    Align the first direction and use the first non-parallel direction to
    complete a right-handed frame. This avoids a dense site-by-site Gram matrix.
    Near collinearity only the signs are used. Quantization makes this a
    diagnostic, never a deduplication or automatic splitting rule.
    """
    u = np.asarray(directions,dtype=float)
    u = u/np.linalg.norm(u,axis=1,keepdims=True)
    z = u[0]
    cross = np.cross(z,u)
    transverse = np.linalg.norm(cross,axis=1)
    tilt = np.degrees(np.arctan2(transverse,abs(u@z)))
    other = np.flatnonzero(transverse>1.e-4)
    if len(other):
        y = cross[other[0]]/transverse[other[0]]
        frame = np.stack([np.cross(y,z),y,z],axis=1)
        canonical = u@frame
    else:
        canonical = np.sign(u@z)[:,None]
    signature = hashlib.sha256()
    for arr,scale in [(graph.z.numpy(),1),(graph.cell.numpy(),1.e7),(graph.pos.numpy(),1.e7),
                      (ids,1),(canonical,1.e5)]:
        v = np.rint(arr*scale).astype("<i8")
        signature.update(str(v.shape).encode("ascii"))
        signature.update(v.tobytes())
    return dict(direction_pattern_sha256=signature.hexdigest(),
                max_tilt_from_first_axis_deg=float(np.max(tilt)))


def record(graph, threshold):
    length = graph.spin_length.numpy()
    spin = graph.spin_vec.numpy()
    ids = np.flatnonzero(length > threshold)
    if (not np.isfinite(length).all() or not np.isfinite(spin).all() or (length<0).any()
            or not len(ids) or not np.allclose(np.linalg.norm(spin[ids],axis=1),1.,atol=1.e-6)):
        raise ValueError("No magnetic sources or invalid directions above minMagneticMoment")
    if not graph.edge_index.shape[1]:
        raise ValueError("No offsite edges. Check cell and basis before training HamGNN")
    # Duplicate model inputs can leak across train, validation and test.
    digest = hashlib.sha256()
    for arr in [graph.z.numpy(), graph.cell.numpy(), graph.pos.numpy()]:
        digest.update(np.round(np.asarray(arr,dtype="<f8"),decimals=7).tobytes())
    geometry = digest.hexdigest()
    for arr in [ids, spin[ids], length[ids]]:
        digest.update(np.round(np.asarray(arr,dtype="<f8"),decimals=7).tobytes())
    origin = json.loads(getattr(graph,"abacus_origin","{}"))
    verify_origin(origin)
    return dict(active=ids.tolist(), z=graph.z.tolist(), moments=length[ids].tolist(),
                abacus=origin,
                directions=spin[ids].tolist(), ao=int(graph.ao_mask.sum()),
                state_sha256=digest.hexdigest(),geometry_sha256=geometry,
                **direction_record(graph,ids,spin[ids]),
                electrons=float(graph.nelec.item()), shifted_atoms=np.flatnonzero(
                    graph.image_shift.numpy().any(axis=1)).tolist())


def magnetic_design(rows):
    """Diagnose the ability to distinguish local sources for a common geometry."""
    if not rows or any((r["active"],r["geometry_sha256"]) != (rows[0]["active"],rows[0]["geometry_sha256"]) for r in rows):
        return None
    spins = np.array([np.asarray(r["moments"])[:,None]*r["directions"] for r in rows])
    design = spins.transpose(0,2,1).reshape(-1,spins.shape[1])
    sv = np.linalg.svd(design,compute_uv=False)
    return dict(singular_values=sv.tolist(),magnetic_columns=design.shape[1],
                rank=int((sv>1.e-4*sv[0]).sum()),
                min_max_ratio=float(sv[-1]/sv[0]) if len(sv)==design.shape[1] else 0.)


def _groups(keys, params):
    """Keep every requested subset nonempty for small pilot datasets."""
    from .data import read_split
    from easydict import EasyDict
    if len(keys)<3:
        raise ValueError("Provide at least three samples for disjoint train, validation and test sets")
    options = EasyDict(dict({"split_file":None}, **params))
    if options.split_file:
        groups = read_split(keys,options.split_file)
    else:
        ratios = np.asarray([options.train_ratio,options.val_ratio,options.test_ratio],dtype=float)
        if not np.isclose(ratios.sum(),1) or not (ratios>0).all():
            raise ValueError("Specify three positive split ratios summing to one")
        n,m = (round(len(keys)*v) for v in ratios[:2])
        if min(n,m,len(keys)-n-m)>0:
            perm = np.random.RandomState(SPLIT_SEED).permutation(keys).tolist()
            groups = dict(train=perm[:n], val=perm[n:n+m], test=perm[n+m:])
        else:
            sizes = np.ones(3,dtype=int)
            for _ in range(len(keys)-3):
                sizes[np.argmax(ratios*len(keys)-sizes)] += 1
            perm = np.random.RandomState(SPLIT_SEED).permutation(keys).tolist()
            n,m = sizes[:2]
            groups = dict(train=perm[:n], val=perm[n:n+m], test=perm[n+m:])
            warnings.warn(f"Small pilot split adjusted to {sizes.tolist()}. Review graphs/split.json.")
    if not groups["test"]:
        raise ValueError("Provide a nonempty held-out test split")
    return {name:[str(k) for k in groups[name]] for name in ("train","val","test")}


def dataset(root, reference, samples, config):
    """Stream (sample ID, input path, PyG Data) triples and generate a matched config."""
    cfg = config
    head = cfg["output_nets"]["HamGNN_out"]
    threshold = head["minMagneticMoment"]
    if (head["ham_type"]!="abacus" or head["nao_max"]!=27 or not cfg["emc"]["enabled"]
            or not np.isfinite(threshold) or threshold<0):
        raise ValueError("Use a 27-slot ABACUS training template and nonnegative magnetic threshold")
    if "iHon" in reference:
        raise ValueError("Use nspin=2 or an explicitly verified --reference-spinor-z reference for QTrans")
    basis = describe(reference)
    head["abacus_basis"] = basis
    identity = settings(reference)
    cfg["emc"]["abacus_settings"] = identity
    summary = dict(reference=record(reference,threshold), samples={},settings=identity,basis=basis)
    root = Path(root).resolve()
    if (root/"train.yaml").exists():
        raise FileExistsError("Use a new model directory")
    folder = root/"graphs"
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/"reference.npz").open("xb") as f:
        np.savez(f,graph={0:reference})
    path = folder/"train.h5"
    with h5py.File(path,"x") as out:
        out.attrs["emc_complete"] = False
        out.attrs["ham_type"] = "abacus"
        out.attrs["units"] = "Ha Bohr mu_B"
        mode = None
        for key, src, graph in samples:
            if not str(key) or "/" in str(key) or str(key) in out:
                raise ValueError("Invalid or repeated graph key")
            if describe(graph) != basis:
                raise ValueError(f"ABACUS basis or pseudopotentials differ in {src}")
            try:
                check_settings(graph,identity)
            except ValueError as exc:
                raise ValueError(f"{src}: {exc}") from exc
            collinear = "iHon" not in graph
            if collinear:
                raise ValueError("EMC fit requires spinor labels")
            mode = collinear
            row = record(graph, threshold)
            if row["abacus"].get("version")!=summary["reference"]["abacus"].get("version"):
                raise ValueError(f"Mixed ABACUS versions between reference and {src}")
            row["path"] = str(src)
            summary["samples"][str(key)] = row
            grp = out.create_group(str(key))
            grp.attrs["source"] = str(src)
            grp.attrs["abacus_origin"] = json.dumps(row["abacus"],sort_keys=True)
            if "emc_dft" in graph:
                grp.attrs["emc_dft"] = graph.emc_dft
            for name, value in graph:
                if hasattr(value,"detach"):
                    grp.create_dataset(name,data=value.detach().cpu().numpy())
            out.flush()
            del graph
        if mode is None:
            raise ValueError("No training samples")
        head["collinear_spin"] = mode
        cfg["dataset_params"]["graph_data_path"] = str(path)
        cfg["profiler_params"] = dict(train_dir=str(root/"fit"))
        cfg["emc"]["reference_path"] = str(folder/"reference.npz")
        cfg["emc"]["export_dir"] = str(root/"export")
        groups = _groups(natsorted(out.keys()),cfg["dataset_params"])
        with (folder/"split.json").open("x") as stream:
            json.dump(groups,stream,indent=2)
        cfg["dataset_params"]["split_file"] = str(folder/"split.json")
        states,patterns = {},{}
        for part,keys in groups.items():
            for key in keys:
                row = summary["samples"][key]
                row["split"] = part
                states.setdefault(row["state_sha256"],[]).append(key)
                patterns.setdefault(row["direction_pattern_sha256"],[]).append(key)
        summary["direction_pattern_count"] = len(patterns)
        summary["reference_direction_matches"] = patterns.get(summary["reference"]["direction_pattern_sha256"],[])
        summary["cross_split_directions"] = [
            keys for keys in patterns.values() if len({summary["samples"][key]["split"] for key in keys})>1]
        if summary["cross_split_directions"]:
            warnings.warn("Shared relative spin directions across splits, ignoring moment lengths. "
                          "Check cross_split_directions before interpreting validation or test errors.")
        duplicates = [keys for keys in states.values() if len(keys)>1]
        summary["duplicate_states"] = duplicates
        summary["matches_reference"] = states.get(summary["reference"]["state_sha256"],[])
        if duplicates:
            warnings.warn("Repeated geometry and magnetic states. Review duplicates and possible split leakage in summary.json.")
        subset = [summary["samples"][str(k)] for k in groups["train"]]
        design = magnetic_design(subset)
        if design is not None:
            summary.update(train_singular_values=design["singular_values"],magnetic_columns=design["magnetic_columns"],
                           train_rank=design["rank"],train_min_max_ratio=design["min_max_ratio"])
            if summary["train_rank"] < summary["magnetic_columns"]:
                warnings.warn("Magnetic design rank deficient. Check spin collapse and source resolution.")
        else:
            warnings.warn("Training masks or atom order vary. Review graphs/summary.json.")
        with (folder/"summary.json").open("x") as stream:
            json.dump(summary,stream,indent=2,allow_nan=False)
        out.attrs["emc_complete"] = True
    write_yaml(root/"train.yaml",cfg)
    return cfg


def prepare(root, ref_dir, train_dir, template, moment_dir=None,
            reference_moments=None, reference_spinor_z=False):
    from .pack import as_collinear, pack
    ref = pack(ref_dir,moment_root=reference_moments)
    if reference_spinor_z:
        ref = as_collinear(ref)
    candidates = natsorted(x for x in Path(train_dir).iterdir() if x.is_dir() and not x.name.startswith("."))
    paths = [x for x in candidates if (x/"INPUT").is_file()]
    skipped = [x.name for x in candidates if x not in paths]
    if skipped:
        warnings.warn(f"Skipped subdirectories without INPUT: {skipped}")
    paths = [x for x in paths if x.resolve()!=Path(ref_dir).resolve()]
    def samples():
        for path in paths:
            moments = None if moment_dir is None else Path(moment_dir)/path.name
            yield path.name,path.resolve(),pack(path,moment_root=moments)
    config = yaml.safe_load(Path(template).read_text())
    return dataset(root,ref,samples(),config)
