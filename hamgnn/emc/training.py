"""EMC extension of HamGNN's Lightning module and Trainer."""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path

import lightning.pytorch as pl
import torch

from ..models.Model import Model
from ..version import get_full_version_info
from .conventions import settings_sign
from .data import EMCDataModule
from .objectives import errors


def digest(path):
    with Path(path).expanduser().open("rb") as handle:
        h = sha256()
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def weights(config):
    result = {}
    for spec in config.losses_metrics.losses:
        key = spec.prediction.lower()
        value = spec.loss_weight
        if (key not in ("hamiltonian", "band_energy") or key in result or
                key != spec.target.lower() or not isinstance(spec.metric, torch.nn.L1Loss)
                or not math.isfinite(value) or value <= 0):
            raise ValueError("Use positive MAE weights for hamiltonian and optionally band_energy")
        result[key] = value
    if "hamiltonian" not in result:
        raise ValueError("Missing hamiltonian loss")
    return result


def best_record(path, score, previous=None):
    """Lightning resets top-k scores when resuming into a fresh directory."""
    if previous and (score is None or previous["validation_loss"] <= float(score)):
        old = Path(previous["path"])
        if not old.is_file() or digest(old) != previous["sha256"]:
            raise ValueError("Cannot validate previous best checkpoint")
        return previous
    if not path or score is None or not math.isfinite(float(score)):
        raise RuntimeError("No finite validation checkpoint")
    return dict(path=str(Path(path).resolve()), sha256=digest(path), validation_loss=float(score))


class EMCModel(Model):
    """Keep the official optimizer, scheduler and training_step. Stream validation."""

    def __init__(self, config, representation, output):
        opt = config.optim_params
        super().__init__(representation=representation, output=output, post_processing=None,
                         losses=config.losses_metrics.losses, validation_metrics=config.losses_metrics.metrics,
                         lr=opt.lr, lr_decay=opt.lr_decay, lr_patience=opt.lr_patience,
                         **{k: v for k, v in opt.items() if k.startswith(("use_muon", "muon_", "use_spectral", "spectral_"))})
        job = config.emc
        out = config.output_nets.HamGNN_out
        self.align = out.zero_point_shift
        self.band = out.calculate_band_energy
        self.coefficients = weights(config)
        if not self.band and "band_energy" in self.coefficients:
            raise ValueError("Enable calculate_band_energy for band loss")
        omit = {"collinear_spin", "calculate_band_energy", "zero_point_shift",
                "num_k", "k_path", "band_num_control"}
        self.identity = json.loads(json.dumps(dict(
            representation=config.representation_nets,
            output={k:v for k,v in out.items() if k not in omit},
            dft=job.get("abacus_settings"), scale=job.get("weight_scale", 1.0),
            h0=digest(job.h0_path) if job.get("h0_path") else None)))
        self.split = None
        self.previous_best = None
        self.resuming = bool(config.setup.resume)
        self.resume_path = config.setup.checkpoint_path
        self.recipe = dict(weights=self.coefficients, align=self.align, bands=self.band,
                           k=out.k_path, window=out.band_num_control, optimizer=dict(opt))

    def on_save_checkpoint(self, checkpoint):
        checkpoint["emc"] = dict(identity=self.identity, split=self.split, recipe=self.recipe)

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        meta = checkpoint.get("emc", {})
        if self.identity != meta.get("identity"):
            raise ValueError("EMC checkpoint architecture, basis, sign, H0 or settings mismatch")
        if self.split is not None and meta.get("split") != self.split:
            raise ValueError("Training and evaluation splits differ")
        if self.resuming:
            # The checkpoint callback intentionally keeps old files in the previous run.
            previous = Path(self.resume_path).resolve().parent.parent/"best.json"
            if previous.is_file():
                self.previous_best = json.loads(previous.read_text())
            else:
                for info in checkpoint.get("callbacks", {}).values():
                    if isinstance(info, dict) and info.get("monitor") == "validation/total_loss":
                        if info.get("best_model_path"):
                            self.previous_best = best_record(info["best_model_path"], info["best_model_score"])
            recipe = deepcopy(meta["recipe"])
            recipe["optimizer"]["max_epochs"] = self.recipe["optimizer"]["max_epochs"]
            if recipe != self.recipe:
                raise ValueError("Changed training recipe: use load_from_checkpoint instead of resume")

    def log(self, name, value, *args, **kwargs):
        # PyG's first tensor length is atom count, not batch size.
        kwargs.setdefault("batch_size", 1)
        return super().log(name, value, *args, **kwargs)

    def calculate_loss(self, batch, predictions, mode):
        terms, stats = errors(batch, predictions, self.output_module, self.align, self.band)
        loss = sum(terms[k]*w for k,w in self.coefficients.items())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {mode} loss on {batch.emc_key}")
        for name, value in {**stats, **terms}.items():
            self.log(f"{mode}/{name}", value, on_epoch=True, on_step=False, batch_size=1)
        return loss

    def _evaluate(self, batch, mode):
        loss = self.calculate_loss(batch, self(batch), mode)
        self.log(f"{mode}/total_loss", loss, on_epoch=True, batch_size=1)
        if mode == "validation":
            self.log("validation_total_loss", loss, on_epoch=True, batch_size=1)

    def validation_step(self, batch, batch_idx):
        self._evaluate(batch, "validation")

    def test_step(self, batch, batch_idx):
        self._evaluate(batch, "test")

    # No all-gather of hundreds of megabytes per supercell.
    def on_validation_epoch_end(self):
        pass

    def on_test_epoch_end(self):
        pass


def build(config):
    from ..main import build_hamgnn_model
    job, setup = config.emc, config.setup
    out = config.output_nets.HamGNN_out
    if not out.get("use_spin_length") or config.representation_nets.HamGNN_pre.build_internal_graph:
        raise ValueError("EMC requires use_spin_length and an external graph")
    if out.collinear_spin and setup.stage != "export":
        raise ValueError("Train/test on noncollinear labels. Use stage=export for collinear prediction")
    if not math.isfinite(out.minMagneticMoment) or out.minMagneticMoment < 0:
        raise ValueError("Expected a nonnegative magnetic moment threshold")
    if out.add_H_nonsoc or out.get_nonzero_mask_tensor:
        raise ValueError("Disable add_H_nonsoc and get_nonzero_mask_tensor for EMC")
    if job.get("h0_path") and not out.add_H0:
        raise ValueError("h0_path requires add_H0")
    if job.get("source_decay_bohr") is not None or job.get("edge_chunk_size"):
        raise ValueError("Remove legacy source_decay_bohr and edge_chunk_size settings")
    if job.get("fixed_geometry") or job.get("spin_rms_weight") or job.get("band_weight"):
        raise ValueError("Legacy training options are unsupported. Use losses_metrics")
    if out.ham_type == "abacus" and not job.get("abacus_settings"):
        raise ValueError("Missing abacus_settings from graph packing")
    # Alignment and bands are supervised objectives, never part of prediction.
    config.representation_nets.HamGNN_pre.radius_type = out.ham_type
    local = deepcopy(config)
    head_cfg = local.output_nets.HamGNN_out
    head_cfg.zero_point_shift = head_cfg.calculate_band_energy = False
    head_cfg.collinear_spin = setup.stage == "export"
    representation, head, _ = build_hamgnn_model(local)
    head.abacus_settings = job.get("abacus_settings")
    head.flip_y_sign = settings_sign(head.abacus_settings) if out.ham_type == "abacus" else -1
    head.emc_weight_scale = job.get("weight_scale", 1.)
    if not math.isfinite(head.emc_weight_scale) or head.emc_weight_scale <= 0:
        raise ValueError("Invalid weight scale")
    return EMCModel(config, representation, head)


def run(config):
    from ..main import setup_trainer, _resume_checkpoint_path, _count_requested_gpus, _normalize_num_gpus
    setup = config.setup
    if setup.stage not in ("fit", "test", "export") or setup.precision not in (32, 64):
        raise ValueError("Use fit, test or export with precision 32 or 64")
    if setup.resume and (setup.load_from_checkpoint or setup.stage != "fit"):
        raise ValueError("resume is only for interrupted fit, without load_from_checkpoint")
    if _count_requested_gpus(_normalize_num_gpus(setup.num_gpus)) > 1:
        raise ValueError("EMC currently supports one device")
    pl.seed_everything(config.emc.get("seed", 666), workers=True)
    torch.set_default_dtype(torch.float64 if setup.precision == 64 else torch.float32)
    data = None if setup.stage == "export" else EMCDataModule(config)
    model = build(config).to(dtype=torch.get_default_dtype())
    if data is not None:
        model.split = data.groups
    if setup.stage != "fit" or setup.load_from_checkpoint or setup.resume:
        if not setup.checkpoint_path or not Path(setup.checkpoint_path).expanduser().is_file():
            raise ValueError("Select a trusted Lightning .ckpt via setup.checkpoint_path")
        checksum = config.emc.get("checkpoint_sha256")
        if checksum and digest(setup.checkpoint_path) != checksum:
            raise ValueError("EMC checkpoint checksum mismatch")
    if setup.stage != "fit" or setup.load_from_checkpoint:
        path = Path(setup.checkpoint_path).expanduser()
        # Only load trusted Lightning checkpoints. Rebuild optimizer for fine tuning.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model.on_load_checkpoint(checkpoint)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        del checkpoint
    if setup.stage == "export":
        from .export import export
        return export(config, model)
    if setup.stage == "test":
        trainer, _ = setup_trainer(config, callbacks=None)
        return trainer.test(model, datamodule=data)
    best = pl.callbacks.ModelCheckpoint(monitor="validation/total_loss", mode="min",
        filename="{epoch}-{validation_total_loss:.7f}", save_top_k=1, save_last=True)
    callbacks = [pl.callbacks.LearningRateMonitor(), best, pl.callbacks.EarlyStopping(
        monitor="training/total_loss", patience=config.optim_params.stop_patience, min_delta=1e-6)]
    trainer, logger = setup_trainer(config, callbacks)
    folder = Path(logger.log_dir)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"emc.json").open("x") as f:
        json.dump(dict(identity=model.identity, split=data.groups, recipe=model.recipe,
                       setup=dict(setup), dataset=config.dataset_params, emc=config.emc,
                       version=get_full_version_info()), f, indent=2, default=str)
    resume = _resume_checkpoint_path(config)
    trainer.fit(model, datamodule=data, ckpt_path=str(Path(resume).expanduser()) if resume else None)
    record = best_record(best.best_model_path, best.best_model_score, model.previous_best)
    with (folder/"best.json").open("x") as f:
        json.dump(record, f, indent=2)
    print(f"Best EMC checkpoint: {record['path']}")
