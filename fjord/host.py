import platform
import re
import subprocess
from importlib import metadata
from .backend import CACHE


def command(*cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=3).strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def memory():
    swap = command("sysctl","-n","vm.swapusage") or ""
    match = re.search(r'used =\s*([\d.]+)M', swap)
    pressure = command("sysctl","-n","kern.memorystatus_vm_pressure_level")
    return dict(swap_mib=float(match[1]) if match else None,
                pressure={"1":"normal","2":"warning","4":"critical"}.get(pressure))


def doctor():
    packages = {}
    for pkg in ["mlx","mlx-lm","mlx-vlm","transformers"]:
        try:
            packages[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            packages[pkg] = None
    return dict(os=platform.platform(), python=platform.python_version(), packages=packages,
                chip=command("sysctl","-n","machdep.cpu.brand_string"),
                ram_bytes=command("sysctl","-n","hw.memsize"), power=command("pmset","-g","batt"),
                models=sorted({str(p.parent) for pattern in ['*.safetensors','*.gguf']
                               for p in CACHE.glob('*/snapshots/*/'+pattern) if p.is_file()}), **memory())


def load_guard(before, after):
    """Treat model loading as a separate measurement from each inference."""
    delta = None
    if before["swap_mib"] is not None and after["swap_mib"] is not None:
        delta = after["swap_mib"] - before["swap_mib"]
    reason = None
    if after["pressure"] == "critical":
        reason = "critical"
    elif delta is not None and delta > 512:
        reason = "swap"
    elif before["pressure"] == after["pressure"] == "warning":
        reason = "sustained warning"
    elif delta is None or after["pressure"] is None:
        reason = "monitor unavailable"
    return dict(after_load=after, load_swap_delta_mib=delta, halt_reason=reason)


class Watch:
    """Latch the first stop condition until the CLI process exits."""
    def __init__(self, baseline):
        self.base = baseline
        self.reason = self.warned = None
        self.peak_delta_mib = 0

    def observe(self, sample, now):
        if self.reason:
            return
        guard = load_guard(self.base, sample)
        self.reason = guard["halt_reason"]
        self.peak_delta_mib = max(self.peak_delta_mib, guard["load_swap_delta_mib"] or 0)
        if sample["pressure"] != "warning":
            self.warned = None
        elif self.warned is None:
            self.warned = now
        elif now - self.warned >= 2:
            self.reason = "sustained warning"

    def start(self):
        import threading
        import time

        def poll():
            while not self.reason:
                self.observe(memory(), time.monotonic())
                time.sleep(0.5)

        threading.Thread(target=poll, daemon=True).start()

    def check(self):
        if self.reason:
            raise RuntimeError("memory stop: " + self.reason)
