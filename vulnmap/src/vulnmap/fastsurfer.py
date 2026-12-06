"""
VulnMap: Raw MRI -> regional morphometry via FastSurfer
=======================================================

Tier B ("fast"): FastSurfer deep-learning segmentation only
    (~1 min on GPU, ~5-10 min on CPU) -> ``aseg.stats`` subcortical volumes.
Tier C ("full"): segmentation + surface reconstruction
    (~45-90 min) -> cortical thickness (``?h.aparc.DKTatlas.mapped.stats``)
    plus volumes.

FastSurfer (Henschel et al., 2020, NeuroImage 219:117012) is free and
open source. VulnMap does not bundle it; this module detects an existing
installation (Docker image ``deepmi/fastsurfer`` or a native
``run_fastsurfer.sh``) and builds the command. A FreeSurfer licence file
(free, https://surfer.nmr.mgh.harvard.edu/registration.html) is required
by the surface pipeline.

Accepted inputs: NIfTI (``.nii``, ``.nii.gz``) or ``.mgz`` T1-weighted
images. DICOM series must first be converted, e.g. with ``dcm2niix``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from vulnmap.utils import logger

DOCKER_IMAGE = "deepmi/fastsurfer:latest"
VALID_SUFFIXES = (".nii", ".nii.gz", ".mgz")


@dataclass
class FastSurferBackend:
    kind: str            # "docker" | "native" | "none"
    executable: Optional[str]
    gpu: bool = False

    @property
    def available(self) -> bool:
        return self.kind != "none"


def detect_backend() -> FastSurferBackend:
    """Find a usable FastSurfer installation."""
    native = os.environ.get("FASTSURFER_HOME")
    if native and (Path(native) / "run_fastsurfer.sh").exists():
        return FastSurferBackend("native", str(Path(native) / "run_fastsurfer.sh"), _has_gpu())
    exe = shutil.which("run_fastsurfer.sh")
    if exe:
        return FastSurferBackend("native", exe, _has_gpu())
    docker = shutil.which("docker")
    if docker:
        try:
            ok = subprocess.run([docker, "image", "inspect", DOCKER_IMAGE],
                                capture_output=True, timeout=20).returncode == 0
        except Exception:
            ok = False
        if ok:
            return FastSurferBackend("docker", docker, _has_gpu())
    return FastSurferBackend("none", None)


def _has_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def validate_input(t1: Path) -> None:
    name = t1.name.lower()
    if not any(name.endswith(s) for s in VALID_SUFFIXES):
        raise ValueError(
            f"{t1.name}: expected a T1-weighted NIfTI (.nii/.nii.gz) or .mgz. "
            "Convert DICOM folders first, e.g. `dcm2niix -z y -o out/ dicom_dir/`."
        )
    if not t1.exists():
        raise FileNotFoundError(t1)


def build_command(
    t1: Path,
    out_dir: Path,
    subject_id: str,
    mode: str = "fast",
    backend: Optional[FastSurferBackend] = None,
    license_file: Optional[Path] = None,
    threads: int = 4,
) -> List[str]:
    """
    Build the FastSurfer command line.

    mode='fast' -> ``--seg_only`` (volumes, minutes)
    mode='full' -> segmentation + surfaces (thickness, ~1 hour)
    """
    if mode not in ("fast", "full"):
        raise ValueError("mode must be 'fast' or 'full'")
    backend = backend or detect_backend()
    if not backend.available:
        raise RuntimeError(
            "FastSurfer not found. Install with `docker pull deepmi/fastsurfer:latest` "
            "or set FASTSURFER_HOME to a native install. Alternatively upload "
            "existing FreeSurfer/FastSurfer stats files (instant mode)."
        )
    if mode == "full" and license_file is None:
        license_file = Path(os.environ.get("FS_LICENSE", ""))
        if not license_file.is_file():
            raise RuntimeError("Full mode needs a FreeSurfer licence file (set FS_LICENSE).")

    flags = ["--sid", subject_id, "--threads", str(threads)]
    if mode == "fast":
        flags.append("--seg_only")
    if not backend.gpu:
        flags += ["--device", "cpu"]

    if backend.kind == "native":
        cmd = [backend.executable, "--t1", str(t1), "--sd", str(out_dir)] + flags
        if license_file:
            cmd += ["--fs_license", str(license_file)]
        return cmd

    # docker
    cmd = [backend.executable, "run", "--rm", "--user", "root"]
    if backend.gpu:
        cmd += ["--gpus", "all"]
    cmd += ["-v", f"{t1.parent.resolve()}:/data", "-v", f"{out_dir.resolve()}:/output"]
    if license_file:
        cmd += ["-v", f"{Path(license_file).parent.resolve()}:/fs_license"]
    cmd += [DOCKER_IMAGE, "--t1", f"/data/{t1.name}", "--sd", "/output"] + flags
    if license_file:
        cmd += ["--fs_license", f"/fs_license/{Path(license_file).name}"]
    return cmd


def run_fastsurfer(
    t1: Path,
    out_dir: Path,
    subject_id: str = "subject",
    mode: str = "fast",
    license_file: Optional[Path] = None,
    log_file: Optional[Path] = None,
) -> Path:
    """
    Run FastSurfer and return the subject directory (``out_dir/subject_id``),
    which :func:`vulnmap.individual.load_freesurfer_subject` can read.
    """
    t1, out_dir = Path(t1), Path(out_dir)
    validate_input(t1)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(t1, out_dir, subject_id, mode, license_file=license_file)
    logger.info("Running FastSurfer: " + " ".join(cmd))
    with open(log_file or out_dir / f"{subject_id}_fastsurfer.log", "w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"FastSurfer failed (exit {proc.returncode}); see log in {out_dir}")
    return out_dir / subject_id
