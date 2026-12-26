"""Write a new stage config from a chosen validation checkpoint. Run in the case directory."""
import json
from pathlib import Path

import yaml

# Choose the exact run explicitly. Never infer a checkpoint from file timestamps.
MODEL = Path("model")
PREVIOUS = MODEL/"train.yaml"
BEST = MODEL/"fit/version_0/best.json"
STAGE = "tune"  # tune, test or export
DEST = MODEL / (STAGE + ".yaml")

# Discrete fractional reciprocal points used only for tuning. Replace for your system.
K_POINTS = [[0., 0., 0.], [0.25, 0., 0.]]
BAND_WINDOW = None  # all bands, or e.g. {"26": 19} for the Fe prefix
BAND_WEIGHT = 0.27211
LR = 0.0001


def main():
    cfg = yaml.safe_load(PREVIOUS.read_text())
    best = json.loads(BEST.read_text())
    checkpoint = Path(best["path"]).expanduser().resolve(strict=True)
    cfg["setup"].update(checkpoint_path=str(checkpoint), resume=False,
                        stage="fit" if STAGE == "tune" else STAGE,
                        load_from_checkpoint=STAGE == "tune")
    cfg["emc"]["checkpoint_sha256"] = best["sha256"]
    cfg["profiler_params"]["train_dir"] = str((MODEL/STAGE).resolve())
    if STAGE == "tune":
        cfg["optim_params"]["lr"] = LR
        cfg["output_nets"]["HamGNN_out"].update(calculate_band_energy=True,
            num_k=len(K_POINTS), k_path=K_POINTS, band_num_control=BAND_WINDOW)
        cfg["losses_metrics"]["losses"] = [
            dict(metric="mae", prediction=key, target=key, loss_weight=weight)
            for key, weight in (("hamiltonian", 27.211), ("band_energy", BAND_WEIGHT))]
    elif STAGE == "export":
        cfg["setup"].update(accelerator="cpu", num_gpus=None)
        cfg["output_nets"]["HamGNN_out"].update(zero_point_shift=False,
            calculate_band_energy=False, collinear_spin=True)
        cfg["losses_metrics"]["losses"] = [dict(metric="mae", prediction="hamiltonian",
                                                  target="hamiltonian", loss_weight=27.211)]
    elif STAGE != "test":
        raise ValueError("Choose tune, test or export")
    with DEST.open("x") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print("hamgnn --config", DEST)


if __name__ == "__main__":
    main()
