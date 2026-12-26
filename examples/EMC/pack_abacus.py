"""Edit the inputs below, then run this file in the material directory."""
from pathlib import Path

from hamgnn.emc.prepare import prepare
from hamgnn.emc.h0 import build_h0

# Paths to already converged ABACUS calculations. One subfolder per label.
REFERENCE = Path("ref")
LABELS = Path("labels")
MOMENTS = Path("moments")  # None for SCF labels. Required for frozen-density NSCF.
REFERENCE_MOMENTS = None
REFERENCE_SPINOR_Z = False  # True for a verified collinear nspin=4 reference
MODEL = Path("model")
TEMPLATE = Path(__file__).with_name("train.yaml")
BARE_OUT = None  # e.g. Path("bare/OUT.Fe") for an independent T + Vnl run


def main():
    prepare(MODEL, REFERENCE, LABELS, TEMPLATE, MOMENTS,
            reference_moments=REFERENCE_MOMENTS, reference_spinor_z=REFERENCE_SPINOR_Z)
    if BARE_OUT is not None:
        folder = MODEL / "graphs"
        build_h0(folder/"reference.npz", BARE_OUT, folder/"h0.npz")
        print("Use add_H0: true and emc.h0_path pointing to", (folder/"h0.npz").resolve())
    print("Inspect", MODEL/"graphs/summary.json", "before training with", MODEL/"train.yaml")


if __name__ == "__main__":
    main()
