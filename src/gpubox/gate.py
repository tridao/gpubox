"""SSH access to a rented box, and the health gate that admits it.

The gate runs on the box with the image's own python3 and prints one JSON
line. It checks the machine, not the project: a bug in the code under test
must fail its tests, not get machines blocked. Compute checks use the image's
PyTorch when built for CUDA or ROCm.

A caller's own checks (`Spec.gate_script`) run after it passes, and speak the
same verdict protocol (`read_hook`).
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import gpus
from .policy import REASONS
from .onbox import LOAD_ENV

GATE_VERSION = 8  # 2: CUDA checks skipped without a CUDA build of PyTorch; 3: driver_too_old;
# 4: the model compared without case or punctuation, as the providers' searches compare it;
# 5: the model compared as gpus.py reads it, form factor and memory included;
# 6: recheck apparently stuck RTX 5090 utilization after a clean CUDA exit
# 7: GB10 unified memory; 8: AMD inventory and ROCm compute checks

# Verdicts the gate gives that are about the caller's choice, not the machine: the box
# fails, nobody is blamed. driver_too_old: the host's driver supports an older CUDA major
# version than the image's PyTorch was built for (CUDA 13 on a 12.x driver fails; any
# 13.x driver runs a 13.x build).
NO_BLAME = ("driver_too_old", "unverified_gpu", "wrong_image")

# The script, with gpus.py before it: the model is read on the box as the searches read it.
GATE_SCRIPT = (
    Path(gpus.__file__).read_text()
    + r"""
import json, os, re, shutil, subprocess, sys, time, urllib.error, urllib.request, warnings

want = json.loads(sys.argv[1])
out = {"ok": False}
# A share of a machine (a Slurm allocation): what is ours is the GPUs the scheduler gave
# us, named in CUDA_VISIBLE_DEVICES (nvidia-smi may list the others too), and the CPUs
# this process may run on. The machine's disk is not ours to judge.
scoped = want.get("scoped", False)
visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() if scoped else ""

def done(reason=None, detail=""):
    if reason:
        out["reason"], out["detail"] = reason, detail
    else:
        out["ok"] = True
    print(json.dumps(out))
    sys.exit(0)

selector = ["-i", visible] if visible else []
amd = is_amd(*want.get("gpus", []))
backend = "ROCm" if amd else "CUDA"

def amd_query(*args):
    r = subprocess.run(["amd-smi", *args, "--json"], capture_output=True, text=True, timeout=30)
    if r.returncode:
        done("runtime_error", "amd-smi failed: " + (r.stderr or r.stdout).strip()[:300])
    data = json.loads(r.stdout)
    # ROCm 7 wraps the list in gpu_data and quantities in {value, unit}.
    devices = data["gpu_data"] if isinstance(data, dict) else data
    by_id = {str(d["gpu"]): d for d in devices}
    if len(by_id) != len(devices):
        done("runtime_error", "duplicate GPU in amd-smi output")
    return by_id

def amd_value(x):
    return int(x["value"] if isinstance(x, dict) else x)

def amd_smi():
    # Match the column order of nvidia-smi below. Only the metrics change between samples.
    try:
        if not amd_cards:
            amd_cards.update(amd_query("static", "--asic", "--driver"))
        metrics = amd_query("metric", "--usage", "--mem-usage")
        if amd_cards.keys() != metrics.keys():
            done("runtime_error", "amd-smi inventory and metrics disagree")
        result = []
        for index, card in amd_cards.items():
            metric = metrics[index]
            mem = metric["mem_usage"]  # MiB, even when labelled MB
            result.append([
                index, card["asic"]["market_name"],
                amd_value(mem["total_vram"]), amd_value(mem["used_vram"]),
                amd_value(metric["usage"]["gfx_activity"]), "?",
                card.get("driver", {}).get("version"), None,
            ])
        return result
    except FileNotFoundError:
        done("wrong_image", "AMD GPUs need a ROCm image with amd-smi on PATH")
    except (OSError, subprocess.TimeoutExpired, ValueError, TypeError, KeyError) as exc:
        done("runtime_error", "cannot read amd-smi: " + str(exc)[:300])

def smi():
    if amd:
        return amd_smi()
    r = subprocess.run(
        ["nvidia-smi", "--format=csv,noheader,nounits", "--query-gpu="
         "index,name,memory.total,memory.used,utilization.gpu,power.draw,driver_version,pci.bus_id"]
        + selector,
        capture_output=True, text=True, timeout=30)
    if r.returncode:
        done("runtime_error", "nvidia-smi failed: " + (r.stderr or r.stdout).strip()[:300])
    return [[c.strip() for c in line.split(",")] for line in r.stdout.strip().splitlines()]

def driver_cuda():
    # (major, minor) of the newest CUDA the driver supports, from nvidia-smi's header.
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
        m = re.search(r"CUDA Version: *(\d+)\.(\d+)", r.stdout)
        return (int(m.group(1)), int(m.group(2))) if m else None
    except Exception:
        return None

def smi_int(name, val):
    # GB10 shares system memory. Its driver may omit VRAM and utilization.
    if val in ("[N/A]", "N/A") and matches("GB10", name):
        return None
    try:
        return int(val)
    except ValueError:
        done("unverified_gpu", "cannot read GPU measurement %r for %s" % (val, name))

def check_gpu(index, name, total_mib):
    memory_gb = total_mib / 1024 if total_mib is not None else None
    if want["gpus"] and not any(matches(m, name, memory_gb=memory_gb) for m in want["gpus"]):
        done("wrong_hardware", "GPU %s is %r, not %s" % (index, name, " or ".join(want["gpus"])))
    if total_mib is not None and total_mib < want["min_vram_mib"]:
        done("wrong_hardware", "GPU %s has %d MiB, need %d" % (index, total_mib, want["min_vram_mib"]))

def skip_compute(message):
    if need_vram:
        done("unverified_gpu", "GB10 memory requirement needs a CUDA build of PyTorch")
    out["checks"] = message
    done()


amd_cards = {}
rows = smi()
out["gpus"] = [r[1] for r in rows]
out["driver"] = rows[0][6] if rows else None
out["cpus"] = (len(os.sched_getaffinity(0)) if scoped and hasattr(os, "sched_getaffinity")
               else os.cpu_count())
out["disk_free_gb"] = shutil.disk_usage("/").free >> 30
if len(rows) != want["num_gpus"]:
    done("wrong_hardware", "expected %d GPUs, %s lists %d" %
         (want["num_gpus"], "amd-smi" if amd else "nvidia-smi", len(rows)))
# Only a requested memory size needs a second source when nvidia-smi has none.
need_vram = False
for index, name, total, *_ in rows:
    total_mib = smi_int(name, total)
    check_gpu(index, name, total_mib)
    if total_mib is None:
        models = [asked(m) for m in want["gpus"] if matches(m, name)]
        if want["min_vram_mib"] or (models and all(m and m.memory_gb for m in models)):
            need_vram = True
if not scoped and out["disk_free_gb"] < 10:
    done("wrong_hardware", "only %d GB of disk free" % out["disk_free_gb"])

# A box that cannot reach these would fail later, looking like a test failure.
for url in want["must_reach"]:
    for attempt in range(2):
        try:
            urllib.request.urlopen(url, timeout=15).close()
            break
        except urllib.error.HTTPError:
            break  # any HTTP answer means the network path works
        except Exception as exc:
            if attempt:
                done("no_network", "cannot reach %s: %s" % (url, str(exc)[:200]))

def sample_idle():
    util = used = 0
    watts = "?"
    history = {r[0]: [] for r in rows}
    for i in range(3):
        if i:
            time.sleep(2)
        sample = smi()
        if {r[0] for r in sample} != history.keys():
            done("runtime_error", "GPU list changed during idle check")
        for index, name, _, mib, pct, power, *_ in sample:
            pct = smi_int(name, pct)
            if pct is not None:
                history[index].append(pct)
                if pct >= util:
                    util, watts = pct, power
            used = max(used, smi_int(name, mib) or 0)
    return util, used, watts, history

# A normal primary-context teardown clears the stale reading without a kernel
# or a device reset. Use the driver directly (even images without PyTorch),
# in a child that inherits CUDA_VISIBLE_DEVICES. CUDA and nvidia-smi can
# number the same cards differently; look up only the suspects by PCI ID.
CONTEXT_CYCLE = '''
import ctypes as c, sys
def check(rc):
    if rc:
        sys.exit(1)
cuda = c.CDLL("libcuda.so.1")
check(cuda.cuInit(0))
for bus in sys.argv[1:]:
    device, context = c.c_int(), c.c_void_p()
    check(cuda.cuDeviceGetByPCIBusId(c.byref(device), bus.encode('ascii')))
    check(cuda.cuDevicePrimaryCtxRetain(c.byref(context), device))
    check(cuda.cuDevicePrimaryCtxRelease_v2(device))
'''

def retry_stuck(history):
    # NVIDIA 5446845: only retry if every busy GPU is a 5090 pinned at
    # 100% throughout, not a spike or different cards busy in turn.
    buses = []
    for index, name, *_, bus in rows:
        if not history[index] or max(history[index]) <= 20:
            continue
        if not matches("RTX 5090", name) or min(history[index]) != 100:
            return False
        buses.append(bus)
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"] + selector,
            capture_output=True, timeout=10)
        if apps.returncode or apps.stdout.strip():
            return False
        child = subprocess.run([sys.executable, "-c", CONTEXT_CYCLE, *buses],
                               capture_output=True, timeout=30)
        return child.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False

# Keep the gate process free of CUDA contexts until the idle check is over.
util, used, watts, history = sample_idle()
if not amd and util == 100 and used <= 8 and retry_stuck(history):
    time.sleep(2)  # let the driver's utilization window roll past our own work
    util, used, watts, _ = sample_idle()
out["idle_util"], out["idle_used_mib"], out["idle_watts"] = util, used, watts
if util > 20 or used > 512:
    done("busy_gpu", "GPU busy during idle check: util %d%%, %d MiB used, %s W"
         % (util, used, watts))

# From here on a failure we did not foresee (an import that dies on a broken
# driver, a CUDA error) is still a statement about this box, so it becomes a
# verdict instead of a traceback. done() leaves through SystemExit, untouched.
#
# ROCm builds expose the same torch.cuda operations and device names as CUDA
# builds. Only CUDA has the driver version and compute capability checks.
try:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise  # PyTorch is there, and something it needs is not
            skip_compute("no PyTorch in the image: %s checks skipped" % backend)
        out["torch"] = torch.__version__
        cuda_build = getattr(torch.version, "cuda", None)
        hip_build = getattr(torch.version, "hip", None)
        if not (cuda_build or hip_build):
            skip_compute("CPU-only PyTorch: %s checks skipped" % backend)
        if (cuda_build and amd) or (hip_build and not amd):
            done("wrong_image", "the image needs a %s build of PyTorch for this GPU" % backend)
        available = torch.cuda.is_available()
    init_error = "runtime_error" if amd else "cuda_init"
    if not available:
        if cuda_build:
            built = re.match(r"(\d+)\.(\d+)", str(cuda_build))
            drv = driver_cuda()
            if built and drv and drv[0] < int(built.group(1)):
                out["needs_cuda"] = int(built.group(1))
                done("driver_too_old", "the host's driver supports CUDA %d.%d, the image's PyTorch "
                     "is built for CUDA %s" % (drv[0], drv[1], cuda_build))
        done(init_error, backend + " unavailable: " + "; ".join(str(w.message) for w in caught)[:300])
    count = torch.cuda.device_count()
    if count != want["num_gpus"]:
        done(init_error, "torch sees %d GPUs, expected %d" % (count, want["num_gpus"]))

    gen = torch.Generator().manual_seed(0)
    a, b = torch.randn(1024, 1024, generator=gen), torch.randn(1024, 1024, generator=gen)
    ref = a.double() @ b.double()
    for i in range(want["num_gpus"]):
        dev = "cuda:%d" % i
        if want["capability"]:
            cap = list(torch.cuda.get_device_capability(i))
            if cap != want["capability"]:
                done("compute_mismatch", "%s has compute capability %s, expected %s"
                     % (dev, cap, want["capability"]))
        err = ((a.to(dev) @ b.to(dev)).cpu().double() - ref).abs().max().item()
        if not err < 1e-2:
            done("runtime_error", "%s: matmul differs from the CPU reference by %g" % (dev, err))
        # Most of the free VRAM must be allocatable and writable.
        free, total = torch.cuda.mem_get_info(i)
        if need_vram:
            # CUDA need not enumerate cards in nvidia-smi order.
            check_gpu(i, torch.cuda.get_device_name(i), total >> 20)
        x = torch.empty(int(free * 0.8), dtype=torch.uint8, device=dev)
        x.fill_(7)
        if int(x[-1]) != 7 or int(x[0]) != 7:
            done("runtime_error", "%s: memory read-back failed" % dev)
        del x
        torch.cuda.empty_cache()
    out["checks"] = "%s checks passed" % backend
except Exception as exc:
    done("runtime_error", "%s: %s" % (type(exc).__name__, str(exc)[:300]))
done()
"""
)


def _clean_report(raw: dict) -> dict:
    """The fields of the gate's report that callers print, in known types."""
    gpus = raw.get("gpus")
    text = lambda x: x if isinstance(x, str) else None
    return {
        "gpus": [g for g in gpus if isinstance(g, str)] if isinstance(gpus, list) else [],
        "cpus": raw.get("cpus") if type(raw.get("cpus")) is int else None,
        "driver": text(raw.get("driver")),
        "torch": text(raw.get("torch")),
        "checks": text(raw.get("checks")),
        # The CUDA major version the image needs, said only with driver_too_old.
        "needs_cuda": raw.get("needs_cuda") if type(raw.get("needs_cuda")) is int else None,
    }


class Prober:
    """SSH to candidate boxes with a throwaway key that belongs to one run."""

    # The box is a share of a machine (slurm.SlurmProber): the gate looks only at the
    # GPUs and CPUs given to it.
    scoped = False

    def __init__(self, key_dir: Path, create: bool = True):
        """`create=False` only loads: a run that has been torn down has no key,
        and looking for it must not bring one back."""
        self.checks: list[Check] = []  # every child process started, for kill_all
        self.key = Path(key_dir) / "id_ed25519"
        self.known_hosts = Path(key_dir) / "known_hosts"
        if not self.key.exists():
            if not create:
                raise FileNotFoundError(f"no SSH key in {key_dir}")
            Path(key_dir).mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "gpubox", "-f", self.key],
                check=True,
            )
        self.pubkey = self.key.with_name(self.key.name + ".pub").read_text().strip()

    def ssh(
        self,
        ep: tuple[str, int],
        remote: str | None,
        *,
        connect_timeout: int = 10,
        tty=None,
        identity: Path | None = None,
    ) -> list[str]:
        """ssh's argv for `remote` on the box; None for a login shell. `tty`: True to ask
        for a terminal, False to refuse one, None to let ssh decide. Only an initial
        bootstrap can need an identity other than the run's key."""
        opts = {
            "BatchMode": "yes",
            "IdentitiesOnly": "yes",
            "IdentityAgent": "none",  # never forward or offer the user's own keys
            "ForwardAgent": "no",
            # Trust on first use, into a file that lives with this run. The box
            # holds no secret of ours; the key is what authenticates us to it.
            "StrictHostKeyChecking": "accept-new",
            "UserKnownHostsFile": str(self.known_hosts),
            "ConnectTimeout": str(connect_timeout),
            "ServerAliveInterval": "15",
            "ServerAliveCountMax": "8",
            "LogLevel": "ERROR",
        }
        # -F /dev/null: nothing from the user's or the system's ssh_config
        # (SendEnv, extra identities, proxies) applies to these connections.
        argv = ["ssh", "-F", "/dev/null", "-i", str(identity or self.key), "-p", str(ep[1])]
        if tty is not None:
            argv.append("-t" if tty else "-T")
        for k, v in opts.items():
            argv += ["-o", f"{k}={v}"]
        return [*argv, f"root@{ep[0]}", *([] if remote is None else [remote])]

    def run(self, ep: tuple[str, int], remote: str, timeout: float = 60) -> int:
        """Run a short command on the box and wait for it. Returns ssh's exit code, 255 if
        it could not connect or did not finish in time."""
        try:
            return subprocess.run(
                self.ssh(ep, remote), stdin=subprocess.DEVNULL, timeout=timeout
            ).returncode
        except subprocess.TimeoutExpired:
            return 255

    def _start(self, argv: list[str], read, **kw) -> Check:
        """Start a child and remember it, as one step that a signal cannot split: a child
        that is running but that nobody knows about could not be stopped."""
        old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
        try:
            check = Check(Child(argv, **kw), read)
            self.checks.append(check)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, old)  # a pending signal arrives here
        return check

    def kill_all(self) -> None:
        """Stop every child this prober started. Safe to call at any time, and twice."""
        for check in self.checks:
            check.kill()

    def start_ready(self, ep: tuple[str, int]) -> Check:
        """Start an SSH probe. Its result is (ok, last words of ssh)."""
        argv = self.ssh(ep, "true", connect_timeout=8)
        return self._start(argv, read_ready, timeout=READY_TIMEOUT)

    def start_gate(self, ep: tuple[str, int], spec) -> Check:
        """Start the health gate. Its result is (ok, reason_code, detail, report)."""
        want = {
            "num_gpus": spec.num_gpus,
            "gpus": list(spec.gpus),
            "min_vram_mib": spec.min_vram_mib,
            "capability": list(spec.capability) if spec.capability else None,
            "must_reach": list(spec.must_reach),
        }
        if self.scoped:
            want["scoped"] = True
        # With the image's environment (its PATH may be where its python3 is).
        argv = self.ssh(ep, LOAD_ENV + "python3 - " + shlex.quote(json.dumps(want)))
        return self._start(argv, read_gate, stdin=GATE_SCRIPT, timeout=GATE_TIMEOUT)

    def start_hook(self, ep: tuple[str, int], spec) -> Check:
        """Start the caller's own gate script. Its result is (ok, reason_code, detail, {})."""
        argv = self.ssh(ep, HOOK_REMOTE)
        timeout = spec.gate_timeout
        read = lambda done: read_hook(done, timeout)
        return self._start(argv, read, stdin=spec.gate_script, timeout=timeout)


READY_TIMEOUT = 25
GATE_TIMEOUT = 240
# The caller's gate script is stored first, so nothing it runs can read it from
# stdin, then run: by its own #! line if it has one, else by bash.
HOOK_REMOTE = LOAD_ENV + (
    'f=$(mktemp /tmp/gpubox-gate.XXXXXX) && cat > "$f" && chmod 700 "$f" && '
    'if [ "$(head -c 2 "$f")" = "#!" ]; then exec "$f" </dev/null; '
    'else exec bash "$f" </dev/null; fi'
)
KEEP = 1 << 20  # bytes of a child's output that are read back


@dataclass
class Done:
    """How a child process ended."""

    rc: int | None  # None: it was killed at its deadline
    stdout: str
    stderr: str

    @property
    def timed_out(self) -> bool:
        return self.rc is None


class Child:
    """A process that is polled, never waited for.

    What it reads comes from a file and what it writes goes to files, so
    neither side can block on a pipe however much the box prints. It runs in
    a session of its own: a Ctrl-C at the terminal reaches the launcher, which
    decides what happens to its children.
    """

    def __init__(self, argv: list[str], *, stdin: str | None = None, timeout: float):
        self._out, self._err = tempfile.TemporaryFile(), tempfile.TemporaryFile()
        self._in = None
        if stdin is not None:
            self._in = tempfile.TemporaryFile()
            self._in.write(stdin.encode())
            self._in.seek(0)
        self.deadline = time.monotonic() + timeout
        self.done: Done | None = None
        try:
            self.proc = subprocess.Popen(
                argv,
                stdin=self._in if self._in is not None else subprocess.DEVNULL,
                stdout=self._out,
                stderr=self._err,
                start_new_session=True,
            )
        except BaseException:
            self._close()
            raise

    def _close(self) -> None:
        for f in (self._in, self._out, self._err):
            if f is not None:
                f.close()

    def _read(self, f) -> str:
        """The end of what was written, bounded: the gate's verdict is its last line."""
        size = f.seek(0, os.SEEK_END)
        f.seek(max(0, size - KEEP))
        return f.read(KEEP).decode("utf-8", errors="replace")  # whatever the box printed

    def poll(self) -> Done | None:
        """None while it runs. At its deadline it is killed, and that is its result."""
        if self.done is not None:
            return self.done
        rc = self.proc.poll()
        if rc is None:
            if time.monotonic() < self.deadline:
                return None
            self.kill()
            return self.done
        self.done = Done(rc, self._read(self._out), self._read(self._err))
        self._close()
        return self.done

    def kill(self) -> None:
        """Stop it now and collect it. Safe to call twice, and after it ended."""
        if self.done is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)  # its own session: ssh and anything it started
        except (ProcessLookupError, PermissionError):
            pass
        try:
            self.proc.wait(timeout=1)  # SIGKILL: this returns at once, or something is very wrong
        except subprocess.TimeoutExpired:
            pass
        self.done = Done(None, self._read(self._out), self._read(self._err))
        self._close()


class Check:
    """A child process together with how to read its result."""

    def __init__(self, child: Child, read):
        self.child, self._read = child, read

    def poll(self):
        done = self.child.poll()
        return None if done is None else self._read(done)

    def kill(self) -> None:
        self.child.kill()


def read_ready(done: Done) -> tuple[bool, str]:
    if done.timed_out:
        return False, "ssh timed out"
    return done.rc == 0, done.stderr.strip()[-200:]


def read_gate(done: Done) -> tuple[bool, str | None, str, dict]:
    """(ok, reason_code, detail, report) from how the gate's process ended.

    A box is admitted only on a clean exit with an explicit `ok: true`.
    A reason code is returned only for a verdict the script itself gave;
    output we cannot read (a crash, garbage, an unknown code) fails the
    box without a reason, so nobody is blamed for our own bugs.
    """
    if done.timed_out:
        return False, "unreachable", f"health gate hung for {GATE_TIMEOUT}s", _clean_report({})
    if done.rc == 255:
        detail = f"ssh dropped during gate: {done.stderr.strip()[-200:]}"
        return False, "unreachable", detail, _clean_report({})
    try:
        raw = json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raw = None
    if done.rc != 0 or not isinstance(raw, dict) or type(raw.get("ok")) is not bool:
        tail = (done.stderr or done.stdout).strip()[-300:]
        detail = f"health gate gave no verdict (rc={done.rc}): {tail}"
        return False, None, detail, _clean_report({})
    report = _clean_report(raw)
    if raw["ok"]:
        return True, None, "", report
    reason, detail = raw.get("reason"), str(raw.get("detail") or "")[:400]
    if reason in NO_BLAME:
        return False, None, detail, report
    if not isinstance(reason, str) or reason not in REASONS:
        return False, None, f"health gate gave an unknown reason {reason!r}: {detail}", report
    return False, reason, detail, report


def read_hook(done: Done, timeout: float) -> tuple[bool, str | None, str, dict]:
    """(ok, reason_code, detail, {}) from how the caller's gate script ended.

    It passes on exit 0. It blames the machine only with an explicit verdict,
    a last line `{"ok": false, "reason": CODE, "detail": TEXT}` naming a known
    reason code; any other failure (an exit code, a crash, a hang) fails the box
    and blames nobody, since the script is the caller's code, not ours. As for
    the built-in gate, exit 255 reads as a dropped connection.
    """
    if done.timed_out:
        return False, None, f"gate script did not finish within {timeout:g}s", {}
    if done.rc == 255:
        detail = f"ssh dropped during gate script: {done.stderr.strip()[-200:]}"
        return False, "unreachable", detail, {}
    try:
        raw = json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raw = None
    tail = (done.stderr or done.stdout).strip()[-300:]
    if isinstance(raw, dict) and raw.get("ok") is False:
        reason, detail = raw.get("reason"), str(raw.get("detail") or "")[:400]
        if isinstance(reason, str) and reason in REASONS:
            return False, reason, f"gate script: {detail}", {}
        return False, None, f"gate script failed (reason {reason!r}): {detail or tail}", {}
    if done.rc == 0:
        return True, None, "", {}
    return False, None, f"gate script exited {done.rc}: {tail}", {}
