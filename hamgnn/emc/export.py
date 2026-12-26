"""Export one collinear reference from the restored Lightning model.

The network never receives reference Hamiltonians. Optional diagnostics use
the original, unrounded DFT blocks only after the forward pass. The electronic
reference and spin response remain separate inputs to QTrans.
"""
import json
from pathlib import Path
import time
import yaml

import numpy as np
import torch

from .conventions import graph_sign
from .data import Graphs
from .sparse import _sha256, export_sparse


def _reference_errors(graph, prediction):
    """Compare spin-even and spin-odd components on real AO pairs in Ha."""
    atoms = len(graph.z)
    mask = graph.ao_mask.numpy()
    site = np.arange(atoms)
    left, right = graph.edge_index.numpy()
    a, b = np.r_[site, left], np.r_[site, right]
    if "iHon" in graph or prediction.shape != (len(a), 2, mask.shape[1] ** 2):
        raise ValueError("Expected a collinear two-channel reference and prediction")

    total = 0
    sums = np.zeros((2, 4))
    for start in range(0, len(a), 256):
        rows = np.arange(start, min(start + 256, len(a)))
        valid = (mask[a[rows], :, None] & mask[b[rows], None, :]).reshape(len(rows), -1)
        total += int(valid.sum())
        truth = np.concatenate([graph.Hon.numpy()[rows[rows < atoms]],
                                graph.Hoff.numpy()[rows[rows >= atoms] - atoms]]).astype(np.float64)
        est = prediction[rows].astype(np.float64)
        for i, sign in enumerate((1, -1)):
            ref = 0.5 * (truth[:, 0] + sign * truth[:, 1])[valid]
            delta = 0.5 * (est[:, 0] + sign * est[:, 1])[valid] - ref
            sums[i, :3] += [ref @ ref, delta @ delta, abs(delta).sum()]
            sums[i, 3] = max(sums[i, 3], abs(delta).max(initial=0))
    if not total or not np.isfinite(sums).all():
        raise ValueError("Empty or non-finite collinear reference error")

    report = dict(valid_directed_AO_pairs=total)
    for name, (norm2, err2, mae, peak) in zip(("spin_even", "spin_odd"), sums):
        report[name] = dict(mae_Ha=mae / total, max_Ha=peak,
                            reference_frobenius_Ha=np.sqrt(norm2),
                            relative_frobenius=np.sqrt(err2 / norm2) if norm2 > 1e-28 else None)
    return report


def _write_json(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, allow_nan=False, indent=2)
        stream.write("\n")


@torch.no_grad()
def export(config, model):
    """Use the model already restored by the training entry point, without fitting.

    Input NPZ files must be trusted PyG graphs. Factorized response archives
    are numeric and can be inspected with allow_pickle=False. CSR additionally
    produces two QTrans dictionaries for use only in a trusted environment.
    """
    start = time.monotonic()
    job = config.emc
    head = model.output_module
    abacus = head.ham_type == "abacus"
    if (not head.collinear_spin or not head.use_spin_length or head.soc_switch
            or head.zero_point_shift or head.calculate_band_energy):
        raise ValueError("Export requires a collinear spin-length head without SOC, label alignment or bands")
    mode = job.get("response_format", "factorized")
    if mode not in ("factorized", "csr"):
        raise ValueError("emc.response_format must be factorized or csr")
    threshold = job.get("threshold", 1e-8)
    if mode == "csr" and (not np.isfinite(threshold) or threshold < 0):
        raise ValueError("emc.threshold must be finite and nonnegative in Ha/spin")
    dest = Path(job.export_dir).expanduser()
    if dest.exists():
        raise FileExistsError(f"Choose a new emc.export_dir: {dest}")
    checkpoint = Path(config.setup.checkpoint_path).expanduser().resolve()
    checksum = _sha256(checkpoint)
    if job.get("checkpoint_sha256") is not None and job.checkpoint_sha256 != checksum:
        raise ValueError("Checkpoint SHA256 does not match the selected model")

    reference = Path(job.reference_path).expanduser().resolve()
    h0 = job.get("h0_path")
    graphs = Graphs(reference, head, supervised=False, h0_path=h0, strip_labels=True)
    if abacus and (graphs.npz is None or len(graphs.keys) != 1):
        raise ValueError("QTrans requires a single collinear ABACUS reference in NPZ format")
    key = job.get("graph_key")
    if key is None and len(graphs.keys) != 1:
        raise ValueError("Specify emc.graph_key for a multi-graph archive")
    key = graphs.keys[0] if key is None else str(key)
    graph = graphs[key]
    if abacus and graph_sign(graph) != head.flip_y_sign:
        raise ValueError("Inconsistent ABACUS spin convention")
    if any(k in graph for k in ("Hon", "Hoff", "iHon", "iHoff", "hamiltonian", "band_energy")):
        raise ValueError("Target data present in the export model input")

    device = next(model.parameters()).device
    graph = graph.to(device)
    model.eval()
    result = head(graph, model.representation(graph), return_response=True)
    response = result["response"]
    prediction = result["hamiltonian"].detach().cpu().numpy()
    size = len(graph.z) + graph.edge_index.shape[1]
    if prediction.shape != (size, 2, head.nao_max ** 2) or not np.isfinite(prediction).all():
        raise ValueError("Invalid predicted collinear Hamiltonian")
    if not response.use_length or (abacus and response.flip_y_sign != head.flip_y_sign):
        raise ValueError("Inconsistent response normalization or spin convention")

    # Training YAML can carry different spin layout and alignment switches.
    actual = dict(config.output_nets.HamGNN_out, collinear_spin=True,
                  zero_point_shift=False, calculate_band_energy=False)
    actual["minMagneticMoment"] = head.min_magnetic_moment
    metadata = dict(stage="export", torch=str(torch.__version__), device=str(device),
                    checkpoint=str(checkpoint), checkpoint_sha256=checksum,
                    data=str(reference), graph_key=key, reference_sha256=_sha256(reference),
                    model=dict(representation=config.representation_nets.HamGNN_pre,
                               output=actual, identity=getattr(model, "identity", None),
                               weight_scale=job.get("weight_scale", 1.0),
                               abacus_settings=job.get("abacus_settings")))
    if h0 is not None:
        metadata["h0_sha256"] = _sha256(Path(h0).expanduser())
    complete = dict(response_format=mode, flip_y_sign=response.flip_y_sign,
                    reference_sha256=metadata["reference_sha256"], checkpoint_sha256=checksum)
    if abacus and "Hon" in graphs.npz[key] and "Hoff" in graphs.npz[key]:
        complete["reference_errors"] = _reference_errors(graphs.npz[key], prediction)

    dest.mkdir(parents=True, exist_ok=False)
    archive = dest / "response.npz"
    hamiltonian = dest / "hamiltonian.npy"
    # The QTrans preparation CLI reads the threshold here before constructing
    # its exchange table. Persist the effective export head, not the fit head.
    snapshot = dict(setup=dict(config.setup, stage="export", checkpoint_path=str(checkpoint),
                               resume=False, load_from_checkpoint=False),
                    representation_nets=config.representation_nets,
                    output_nets=dict(HamGNN_out=actual),
                    emc=dict(job, enabled=True, checkpoint_sha256=checksum,
                             reference_path=str(reference), export_dir=str(dest.resolve())))
    with (dest / "config.yaml").open("x") as f:
        yaml.safe_dump(json.loads(json.dumps(snapshot, allow_nan=False)), f, sort_keys=False)
    _write_json(dest / "run.json", metadata)
    response.save(archive, graph, provenance=json.dumps(metadata, allow_nan=False))
    with hamiltonian.open("xb") as stream:
        np.save(stream, prediction, allow_pickle=False)
    if mode == "csr":
        export_sparse(archive, dest / "qtrans", threshold=threshold)
    complete.update(response_sha256=_sha256(archive), hamiltonian_sha256=_sha256(hamiltonian),
                    seconds=time.monotonic() - start)
    _write_json(dest / "complete.json", complete)
    return complete
