"""Generate two synthetic inputs using only the bundled MNI152 brain mask."""

from pathlib import Path

import nibabel as nib
import numpy as np


def make_inputs(demo_dir):
    mask = nib.load(demo_dir / "labels/MNI152_T1_2mm_brain.nii.gz").get_fdata() != 0
    x, y, z = np.nonzero(mask)
    radius = ((x - 45) / 25) ** 2 + ((y - 55) / 33) ** 2 + ((z - 40) / 27) ** 2
    phantom = np.exp(-radius)
    rng = np.random.default_rng(42)
    for subject, modality, signal in [
        ("sub_1", "T1", phantom),
        ("sub_2", "T2", 1 - phantom),
    ]:
        path = demo_dir / "synthetic_inputs" / subject / f"{modality}_brain_2mm_stdspace.npy"
        noisy_signal = signal + rng.normal(0, 0.05, len(signal))
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            np.save(output, noisy_signal.astype(np.float32))


if __name__ == "__main__":
    make_inputs(Path(__file__).resolve().parent)
