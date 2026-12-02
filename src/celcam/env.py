"""Environment verification — the ``celcam doctor`` command.

This module exists because of a specific, recurring, near-silent failure mode on
this box: Dr.Jit dlopens ``libLLVM`` at runtime, and if it is missing, Mitsuba
still imports, ``mi.variants()`` still *lists* every ``llvm_*`` variant, and
``mi.set_variant('llvm_ad_spectral')`` still appears to succeed — but rendering
falls back to a path roughly two orders of magnitude slower. The symptom is
"rendering is mysteriously terrible", not an error.

The container rootfs here is ephemeral, so a pod restart that loses ``llvm-19``
reintroduces it. ``/work/.bootstrap/apt-extra.txt`` is the durable fix; this is
the detector.

The load-bearing check is :func:`llvm_backend_version`, which reports the LLVM
version Dr.Jit *actually loaded* — not what is installed, and not what is
compiled in. Listing variants proves nothing.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

from celcam.determinism import DEFAULT_VARIANT


@dataclass(frozen=True)
class EnvReport:
    python: str
    platform: str
    cpu: str
    mitsuba_version: str
    drjit_version: str
    numpy_version: str
    variants: list[str]
    target_variant: str
    target_variant_ok: bool
    llvm_backend: tuple[int, int, int] | None
    llvm_library: str | None
    accelerator_probe: str | None
    thread_count: int
    uv_cache_dir: str | None
    run_root: str
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def llvm_backend_version() -> tuple[int, int, int] | None:
    """LLVM version Dr.Jit actually loaded, or ``None`` if the backend is dead.

    This is the only trustworthy signal. Dr.Jit only initialises the LLVM
    backend lazily, so we force it by setting the variant first.
    """
    try:
        import drjit as dr
    except ImportError:
        return None
    try:
        version = dr.detail.llvm_version()
    except Exception:
        return None
    if not version:
        return None
    return tuple(version)  # type: ignore[return-value]


def _llvm_library_path() -> str | None:
    """Best-effort path of the loaded libLLVM, read from this process's maps."""
    try:
        with open("/proc/self/maps") as fh:
            for line in fh:
                if "libLLVM" in line:
                    return line.rsplit(" ", 1)[-1].strip()
    except OSError:
        pass
    return None


def _installed_llvm_hint() -> str:
    """What to tell the user when the backend is missing."""
    candidates = []
    for exe in ("llvm-config-19", "llvm-config"):
        if shutil.which(exe):
            try:
                out = subprocess.run(
                    [exe, "--version"], capture_output=True, text=True, timeout=5
                )
                candidates.append(f"{exe} reports {out.stdout.strip()}")
            except (OSError, subprocess.SubprocessError):
                pass
    if candidates:
        return (
            "LLVM appears installed (" + "; ".join(candidates) + ") but Dr.Jit did not "
            "load it. Try setting DRJIT_LIBLLVM_PATH to the unversioned "
            "libLLVM.so (e.g. /usr/lib/llvm-19/lib/libLLVM.so)."
        )
    return (
        "No LLVM found. Fix with:\n"
        "    sudo apt-get install -y llvm-19\n"
        "and — because this container's rootfs is ephemeral — make it survive a "
        "pod restart by ensuring 'llvm-19' is listed in "
        "/work/.bootstrap/apt-extra.txt"
    )


def collect(target_variant: str = DEFAULT_VARIANT) -> EnvReport:
    """Gather the environment report, running the checks that actually matter."""
    from celcam.manifest import RUN_ROOT

    problems: list[str] = []

    import drjit as dr
    import mitsuba as mi
    import numpy as np

    variants = list(mi.variants())
    target_ok = target_variant in variants
    if not target_ok:
        problems.append(f"Mitsuba was not built with {target_variant!r}. Available: {variants}")
    else:
        mi.set_variant(target_variant)

    llvm = llvm_backend_version() if target_variant.startswith("llvm") else None
    if target_variant.startswith("llvm") and llvm is None:
        problems.append(
            "Dr.Jit's LLVM backend is NOT loaded, so llvm_* variants will fall back "
            "to a drastically slower path without raising an error. " + _installed_llvm_hint()
        )

    accelerator_probe = None
    if target_ok and target_variant.startswith("cuda"):
        try:
            value = dr.sum(mi.Float([1.0, 2.0, 3.0]) ** 2)
            dr.eval(value)
            probe_value = float(np.asarray(value).reshape(-1)[0])
            accelerator_probe = f"CUDA kernel OK (sum of squares={probe_value:g})"
        except Exception as exc:
            problems.append(f"CUDA device computation failed: {exc}")
            accelerator_probe = "FAILED"

    return EnvReport(
        python=sys.version.split()[0],
        platform=platform.platform(),
        cpu=_cpu_model(),
        # ty: mi.__version__ is typed loosely by the generated stubs.
        mitsuba_version=mi.__version__,  # ty: ignore[invalid-argument-type]
        drjit_version=dr.__version__,
        numpy_version=np.__version__,
        variants=variants,
        target_variant=target_variant,
        target_variant_ok=target_ok,
        llvm_backend=llvm,
        llvm_library=_llvm_library_path(),
        accelerator_probe=accelerator_probe,
        thread_count=dr.thread_count(),
        uv_cache_dir=os.environ.get("UV_CACHE_DIR"),
        run_root=str(RUN_ROOT),
        problems=problems,
    )


def format_report(report: EnvReport) -> str:
    llvm = (
        ".".join(str(p) for p in report.llvm_backend) if report.llvm_backend else "NOT LOADED"
    )
    lines = [
        "celcam environment",
        "==================",
        f"  python            {report.python}",
        f"  platform          {report.platform}",
        f"  cpu               {report.cpu}",
        f"  threads (drjit)   {report.thread_count}",
        "",
        f"  mitsuba           {report.mitsuba_version}",
        f"  drjit             {report.drjit_version}",
        f"  numpy             {report.numpy_version}",
        "",
        f"  target variant    {report.target_variant} "
        f"({'available' if report.target_variant_ok else 'MISSING'})",
        f"  llvm backend      {llvm}",
        f"  llvm library      {report.llvm_library or '-'}",
        f"  accelerator       {report.accelerator_probe or '-'}",
        "",
        f"  UV_CACHE_DIR      {report.uv_cache_dir or '(unset)'}",
        f"  run root          {report.run_root}",
    ]
    if report.problems:
        lines += ["", "PROBLEMS", "--------"]
        lines += [f"  * {p}" for p in report.problems]
    else:
        lines += ["", "All checks passed."]
    return "\n".join(lines)
