"""The SSH wrapper and the reading of the health gate's verdict."""

import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gpubox import gate, policy
from gpubox.gate import Prober
from gpubox.launch import Spec

SPEC = Spec(image="img", gpus=("RTX 5090",), max_dph_per_gpu=1.25)
REFERENCE = json.loads((Path(__file__).parent / "fixtures/reference_requests.json").read_text())


def prober(tmp_path):
    (tmp_path / "id_ed25519").write_text("")
    (tmp_path / "id_ed25519.pub").write_text("ssh-ed25519 AAAA gpubox\n")
    return Prober(tmp_path)


def verdict(tmp_path, monkeypatch, rc, stdout, spec=SPEC):
    """What the gate's verdict is when its process ends this way."""
    return gate.read_gate(gate.Done(rc, stdout, "")), None


def finish(check, within=10):
    """Poll a check until it is done, as the launch loop does."""
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        result = check.poll()
        if result is not None:
            return result
        time.sleep(0.01)
    raise AssertionError("the child process did not finish")


def python(code, **kw):
    return gate.Child([sys.executable, "-c", code], **{"timeout": 10, **kw})


@pytest.mark.parametrize(
    "rc,stdout,expect",
    [
        (0, 'noise\n{"ok": true, "cpus": 32}\n', (True, None)),
        (0, '{"ok": false, "reason": "wrong_hardware", "detail": "GPU 0 is RTX 4090"}', (False, "wrong_hardware")),
        (0, '{"ok": false, "reason": "busy_gpu", "detail": "util 100%"}', (False, "busy_gpu")),
        (0, '{"ok": false, "reason": "runtime_error", "detail": "ImportError: libcuda"}', (False, "runtime_error")),
        (255, "", (False, "unreachable")),  # ssh itself failed
        # Output we cannot read fails the box and blames nobody.
        (0, '{"ok": false, "reason": "gremlins"}', (False, None)),
        (0, '{"ok": false, "reason": ["busy_gpu"]}', (False, None)),
        (0, '{"ok": false, "reason": {"a": 1}}', (False, None)),
        (0, '{"ok": false}', (False, None)),
        (0, "[1, 2]", (False, None)),
        (0, '{"ok": "yes"}', (False, None)),
        (0, '{"ok": 1}', (False, None)),
        (0, "", (False, None)),
        (1, "Traceback (most recent call last): ...", (False, None)),
        # A success is believed only from a process that exited cleanly.
        (1, '{"ok": true}', (False, None)),
        (137, '{"ok": true}', (False, None)),
    ],
)  # fmt: skip
def test_gate_verdicts(tmp_path, monkeypatch, rc, stdout, expect):
    (ok, reason, _, _), _ = verdict(tmp_path, monkeypatch, rc, stdout)
    assert (ok, reason) == expect


@pytest.mark.parametrize(
    "stdout",
    [
        '{"ok": true, "gpus": null, "cpus": "many", "driver": 5, "torch": []}',
        '{"ok": true, "gpus": "RTX 5090"}',
        '{"ok": true, "gpus": [1, null, "RTX 5090"]}',
        '{"ok": true}',
    ],
)
def test_the_report_handed_on_always_has_the_same_shape(tmp_path, monkeypatch, stdout):
    (ok, _, _, report), _ = verdict(tmp_path, monkeypatch, 0, stdout)
    assert ok and set(report) == {"gpus", "cpus", "driver", "torch", "checks", "needs_cuda"}
    assert isinstance(report["gpus"], list) and all(isinstance(g, str) for g in report["gpus"])
    assert report["cpus"] is None and report["driver"] is None and report["torch"] is None


def test_a_hung_gate_is_a_soft_failure():
    killed_at_its_deadline = gate.Done(None, "", "")
    assert gate.read_gate(killed_at_its_deadline)[:2] == (False, "unreachable")
    assert gate.read_ready(killed_at_its_deadline) == (False, "ssh timed out")


def test_the_gate_is_asked_exactly_what_the_reference_launcher_asked(tmp_path, monkeypatch):
    spec = Spec(
        image="img", gpus=("RTX 5090",), num_gpus=2, max_dph_per_gpu=1.25, capability=(12, 0),
        min_vram_mib=30000, must_reach=("https://github.com/", "https://pypi.org/simple/pip/"),
    )  # fmt: skip
    calls = []

    class Recorded:
        def __init__(self, argv, **kw):
            calls.append((argv, kw))

    monkeypatch.setattr(gate, "Child", Recorded)
    prober(tmp_path).start_gate(("10.0.0.1", 22), spec)
    argv, kw = calls[0]
    # The reference ran python3 directly; ours loads the image's environment first.
    prefix = gate.LOAD_ENV + REFERENCE["gate"]["remote_prefix"]
    assert argv[-1].startswith(prefix)
    (quoted,) = shlex.split(argv[-1][len(prefix) :])  # what the remote shell will pass on
    sent = json.loads(quoted)
    assert sent == REFERENCE["gate"]["want"]
    assert kw == {"stdin": gate.GATE_SCRIPT, "timeout": gate.GATE_TIMEOUT}


def test_gate_script_is_valid_python_and_names_only_known_reasons():
    compile(gate.GATE_SCRIPT, "gate", "exec")
    named = set(re.findall(r'done\("([a-z_]+)"', gate.GATE_SCRIPT))
    assert named and named <= set(policy.REASONS) | set(gate.NO_BLAME)
    assert not set(gate.NO_BLAME) & set(policy.REASONS)  # a verdict blames, or it does not


def run_script(tmp_path, body):
    """Run the gate's own verdict machinery around a stand-in for its checks."""
    head = gate.GATE_SCRIPT[: gate.GATE_SCRIPT.index("def smi():")]
    tail = gate.GATE_SCRIPT[gate.GATE_SCRIPT.index("# From here on") :]
    tail = tail[: tail.index("    with warnings")] + body + tail[tail.index("except Exception") :]
    path = tmp_path / "gate.py"
    path.write_text(head + tail)
    r = subprocess.run(["python3", str(path), "{}"], capture_output=True, text=True)
    return r.returncode, json.loads(r.stdout.strip().splitlines()[-1])


def test_an_unforeseen_failure_on_the_box_becomes_a_verdict_not_a_traceback(tmp_path):
    rc, out = run_script(tmp_path, "    import module_that_does_not_exist\n")
    assert rc == 0 and out["ok"] is False and out["reason"] == "runtime_error"
    assert "ModuleNotFoundError" in out["detail"]
    rc, out = run_script(tmp_path, '    done("cuda_init", "no CUDA")\n')
    assert (rc, out["reason"]) == (0, "cuda_init")  # done() is not swallowed
    rc, out = run_script(tmp_path, "    pass\n")
    assert rc == 0 and out["ok"] is True


def test_ssh_ignores_ambient_configuration(tmp_path):
    argv = prober(tmp_path).ssh(("10.0.0.1", 2222), "true")
    assert argv[:3] == ["ssh", "-F", "/dev/null"]
    joined = " ".join(argv)
    for opt in ("IdentitiesOnly=yes", "IdentityAgent=none", "ForwardAgent=no", "BatchMode=yes"):
        assert opt in joined
    assert f"UserKnownHostsFile={tmp_path}/known_hosts" in joined
    assert argv[-2:] == ["root@10.0.0.1", "true"]


def test_each_key_directory_gets_its_own_key(tmp_path):
    a, b = Prober(tmp_path / "run-a"), Prober(tmp_path / "run-b")
    assert a.pubkey != b.pubkey and a.known_hosts != b.known_hosts
    assert Prober(tmp_path / "run-a").pubkey == a.pubkey  # stable within a run


# ------------------------------------------------------ whatever the box prints


def test_whatever_bytes_the_box_prints_are_read_without_raising(tmp_path, monkeypatch):
    # For real: a process that emits bytes that are not UTF-8.
    p = prober(tmp_path)
    monkeypatch.setattr(
        p,
        "ssh",
        lambda ep, remote, **k: [
            sys.executable,
            "-c",
            "import sys; sys.stdout.buffer.write(b'\\xff\\xfe junk'); sys.stderr.buffer.write(b'\\xff')",
        ],
    )
    ok, reason, detail, report = finish(p.start_gate(("10.0.0.1", 22), SPEC))
    assert (ok, reason) == (False, None) and set(report) == {
        "gpus",
        "cpus",
        "driver",
        "torch",
        "checks",
        "needs_cuda",
    }
    assert finish(p.start_ready(("10.0.0.1", 22))) == (True, "\ufffd")


# --------------------------------------------------------- child processes


def test_a_child_is_polled_and_gets_its_input_from_a_file():
    child = python("import sys; print(sys.stdin.read().upper()); sys.exit(3)", stdin="hello")
    done = finish(child)
    assert (done.rc, done.stdout.strip(), done.timed_out) == (3, "HELLO", False)
    assert child.poll() is done  # asking again changes nothing


def test_a_child_that_prints_a_lot_never_blocks_on_a_pipe():
    # Far more than a pipe holds. With pipes that nobody drains, this would hang.
    done = finish(
        python("import sys; sys.stdout.write('x' * 5_000_000); sys.stderr.write('e' * 5_000_000)")
    )
    assert done.rc == 0 and len(done.stdout) == 1 << 20  # and what we keep of it is bounded


def test_what_is_kept_of_a_noisy_child_is_its_end_where_the_verdict_is():
    code = (
        "import sys; sys.stdout.write('noise\\n' * 500_000); print('{\"ok\": true, \"cpus\": 8}')"
    )
    ok, reason, _, report = finish(gate.Check(python(code), gate.read_gate))
    assert (ok, reason, report["cpus"]) == (True, None, 8)


def test_a_signal_cannot_come_between_starting_a_child_and_remembering_it(tmp_path, monkeypatch):
    import os
    import signal

    class Started:
        def __init__(self, argv, **kw):
            os.kill(os.getpid(), signal.SIGINT)  # as if Ctrl-C arrived right after the fork
            time.sleep(0.05)
            self.killed = False

        def kill(self):
            self.killed = True

    monkeypatch.setattr(gate, "Child", Started)
    p = prober(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        p.start_ready(("10.0.0.1", 22))
    assert len(p.checks) == 1  # the signal arrived after the child was on the list
    p.kill_all()
    assert p.checks[0].child.killed


def test_a_child_is_killed_at_its_deadline_and_that_is_its_result():
    child = python("import time; print('started', flush=True); time.sleep(60)", timeout=0.3)
    t0 = time.monotonic()
    done = finish(child)
    assert done.timed_out and done.rc is None and time.monotonic() - t0 < 5
    assert child.proc.poll() is not None  # collected, not left as a zombie


def test_killing_a_child_stops_what_it_started_and_is_safe_to_repeat(tmp_path):
    started, finished = tmp_path / "grandchild-started", tmp_path / "grandchild-finished"
    grandchild = tmp_path / "grandchild.py"
    grandchild.write_text(
        f"import time\nopen({str(started)!r}, 'w').close()\ntime.sleep(1)\n"
        f"open({str(finished)!r}, 'w').close()\n"
    )
    parent = tmp_path / "parent.py"
    parent.write_text(
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, {str(grandchild)!r}])\ntime.sleep(60)\n"
    )
    child = gate.Child([sys.executable, str(parent)], timeout=10)
    deadline = time.monotonic() + 10
    while not started.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert started.exists()  # there is something to stop
    child.kill()
    child.kill()
    assert child.poll().timed_out and child.proc.poll() is not None
    time.sleep(1.3)
    assert not finished.exists()  # its whole session went with it
    ended = python("pass")
    finish(ended)
    ended.kill()
    assert ended.poll().rc == 0  # killing something that already ended does not rewrite its result


def test_a_check_reads_the_result_of_its_child():
    check = gate.Check(python('print(\'{"ok": true, "cpus": 4}\')'), gate.read_gate)
    ok, reason, _, report = finish(check)
    assert (ok, reason, report["cpus"]) == (True, None, 4)


@pytest.mark.parametrize(
    "rc,stdout", [(255, ""), (1, "Traceback"), (0, "[1]"), (0, '{"ok": false, "reason": 5}')]
)
def test_every_outcome_carries_a_report_of_the_same_shape(tmp_path, monkeypatch, rc, stdout):
    (_, _, _, report), _ = verdict(tmp_path, monkeypatch, rc, stdout)
    assert report == {
        "gpus": [], "cpus": None, "driver": None, "torch": None, "checks": None, "needs_cuda": None
    }  # fmt: skip


def test_loading_a_key_never_creates_one(tmp_path):
    with pytest.raises(FileNotFoundError):
        Prober(tmp_path / "gone", create=False)
    assert not (tmp_path / "gone").exists()
    made = Prober(tmp_path / "run-a")
    assert Prober(tmp_path / "run-a", create=False).pubkey == made.pubkey


# ------------------------------------------------------- the gate, for real

SMI = """#!/bin/sh
if [ $# -eq 0 ]; then
  echo "| NVIDIA-SMI 570.86    Driver Version: 570.86    CUDA Version: $SMI_CUDA     |"
else
  echo "0, NVIDIA GeForce RTX 5090, 32607, 1, 0, 20.5, 570.86"
fi
"""
WANT = {
    "num_gpus": 1,
    "gpus": ["RTX 5090"],
    "min_vram_mib": 0,
    "capability": None,
    "must_reach": [],
}


def real_gate(
    tmp_path, torch_source=None, want=WANT, driver_cuda="12.8", smi=None, cuda=None, amd=None
):
    """Run the gate with fake GPU tools and, if given, a fake PyTorch package.
    The interpreter's own packages are out of reach (-S)."""
    bin_dir, lib = tmp_path / "bin", tmp_path / "lib"
    bin_dir.mkdir(parents=True)
    lib.mkdir()
    (bin_dir / "nvidia-smi").write_text(smi or SMI)
    (bin_dir / "nvidia-smi").chmod(0o755)
    if amd is not None:
        (bin_dir / "amd-smi").write_text(amd)
        (bin_dir / "amd-smi").chmod(0o755)
    if cuda is not None:
        (lib / "ctypes.py").write_text(cuda)
    if torch_source is not None:
        (lib / "torch").mkdir()
        (lib / "torch" / "__init__.py").write_text(torch_source)
    r = subprocess.run(
        [sys.executable, "-S", "-", json.dumps(want)],
        input=gate.GATE_SCRIPT,
        capture_output=True,
        text=True,
        env={"PATH": f"{bin_dir}:/usr/bin:/bin", "PYTHONPATH": str(lib), "SMI_CUDA": driver_cuda},
        timeout=60,
    )
    return gate.read_gate(gate.Done(r.returncode, r.stdout, r.stderr))


CPU_TORCH = """
__version__ = "2.7.1+cpu"
class version:
    cuda = None
"""
CUDA_TORCH_WITHOUT_GPU = """
__version__ = "2.7.1+cu128"
class version:
    cuda = "12.8"
class cuda:
    @staticmethod
    def is_available():
        return False
"""


def test_an_image_without_pytorch_skips_the_cuda_checks(tmp_path):
    ok, reason, detail, report = real_gate(tmp_path)
    assert (ok, reason) == (True, None), detail
    assert report["torch"] is None and "skipped" in report["checks"]
    assert report["gpus"] == ["NVIDIA GeForce RTX 5090"]


def test_a_cpu_only_pytorch_skips_the_cuda_checks(tmp_path):
    ok, reason, detail, report = real_gate(tmp_path, CPU_TORCH)
    assert (ok, reason) == (True, None), detail
    assert report["torch"] == "2.7.1+cpu" and "CPU-only" in report["checks"]


def test_a_cuda_build_of_pytorch_that_cannot_use_the_gpu_is_the_machine(tmp_path):
    ok, reason, detail, report = real_gate(tmp_path, CUDA_TORCH_WITHOUT_GPU)
    assert (ok, reason) == (False, "cuda_init")


CUDA13_TORCH_WITHOUT_GPU = CUDA_TORCH_WITHOUT_GPU.replace("12.8", "13.2")


def test_a_driver_for_an_older_cuda_than_pytorch_is_built_for_blames_nobody(tmp_path):
    # Seen on Vast: torch 2.15.0+cu132 on a 570 driver (CUDA 12.8).
    ok, reason, detail, report = real_gate(tmp_path, CUDA13_TORCH_WITHOUT_GPU, driver_cuda="12.8")
    assert (ok, reason) == (False, None)
    assert "CUDA 12.8" in detail and "13.2" in detail and report["needs_cuda"] == 13


def test_a_driver_for_an_older_minor_version_of_the_same_cuda_is_the_machine(tmp_path):
    # Any 13.x driver runs a 13.2 build (measured on 580 and 590 drivers), so if CUDA
    # does not work on one, the machine is at fault.
    ok, reason, detail, report = real_gate(tmp_path, CUDA13_TORCH_WITHOUT_GPU, driver_cuda="13.0")
    assert (ok, reason) == (False, "cuda_init") and report["needs_cuda"] is None


def test_a_driver_whose_cuda_version_cannot_be_read_leaves_the_verdict_with_the_machine(tmp_path):
    ok, reason, _, _ = real_gate(tmp_path, CUDA13_TORCH_WITHOUT_GPU, driver_cuda="unknown")
    assert (ok, reason) == (False, "cuda_init")


def test_a_pytorch_that_is_missing_a_part_is_not_taken_for_no_pytorch(tmp_path):
    ok, reason, detail, _ = real_gate(tmp_path, "import torch_part_that_is_missing\n")
    assert (ok, reason) == (False, "runtime_error") and "torch_part_that_is_missing" in detail


def test_the_nvidia_smi_checks_run_whatever_pytorch_there_is(tmp_path):
    ok, reason, detail, _ = real_gate(tmp_path, want={**WANT, "gpus": ["H100", "A100"]})
    assert (ok, reason) == (False, "wrong_hardware")


# Run the real child, recording the PCI IDs it touches instead of needing a GPU.
FAKE_CUDA = """
from pathlib import Path
from types import SimpleNamespace
c_int = c_void_p = SimpleNamespace
def byref(x): return x
def record(op, dev):
    with Path(__file__).with_name('calls').open('a') as f:
        print(op, dev.bus, file=f)
class CDLL:
    def __init__(self, name): assert name == 'libcuda.so.1'
    def cuInit(self, flags): return 0
    def cuDeviceGetByPCIBusId(self, dev, bus):
        dev.bus = bus.decode()
        return 0
    def cuDevicePrimaryCtxRetain(self, ctx, dev):
        record('retain', dev)
        return 0
    def cuDevicePrimaryCtxRelease_v2(self, dev):
        record('release', dev)
        return release_rc
"""


def idle_smi(first="100 100 100", after="0 0 0", peer=0, used=2, model="5090", apps=""):
    # Inventory, three idle samples, then three more if the CUDA child succeeded.
    return f"""#!/bin/sh
cd "$(dirname "$0")/.."
case "$*" in *--query-compute-apps=pid*) echo '{apps}'; exit 0;; esac
echo sample >> samples
set -- 0 {first} {after}
shift $(( $(wc -l < samples) - 1 ))
echo "3, RTX 5090, 32607, 1, {peer}, 18, 595.91.07, 00000000:CD:00.0"
echo "6, RTX {model}, 32607, {used}, $1, 100, 595.91.07, 00000000:AB:00.0"
"""


@pytest.mark.parametrize(
    "smi, release_rc, retry, ok",
    [
        ({}, 0, True, True),
        ({"after": "100 100 100"}, 0, True, False),
        ({"after": "0 0 21"}, 0, True, False),
        ({}, 1, True, False),
        ({"first": "0 100 0"}, 0, False, False),
        ({"used": 9}, 0, False, False),
        ({"used": 513}, 0, False, False),
        ({"apps": "1234"}, 0, False, False),
        ({"model": "4090"}, 0, False, False),
        ({"peer": 40}, 0, False, False),
    ],
)
def test_stuck_5090(tmp_path, monkeypatch, smi, release_rc, retry, ok):
    monkeypatch.setattr(gate, "GATE_SCRIPT", gate.GATE_SCRIPT.replace("time.sleep(2)", "pass"))
    want = {**WANT, "gpus": [], "num_gpus": 2}
    cuda = FAKE_CUDA + f"release_rc = {release_rc}\n"
    result = real_gate(tmp_path, want=want, smi=idle_smi(**smi), cuda=cuda)
    assert result[:2] == ((True, None) if ok else (False, "busy_gpu")), result
    calls = tmp_path / "lib/calls"
    if retry:
        assert calls.read_text().splitlines() == [
            "retain 00000000:AB:00.0",
            "release 00000000:AB:00.0",
        ]
    else:
        assert not calls.exists()
    expected = 7 if retry and not release_rc else 4
    assert len((tmp_path / "samples").read_text().splitlines()) == expected


# ------------------------------------------------------- the caller's gate script


@pytest.mark.parametrize(
    "rc,stdout,expect",
    [
        (0, "", (True, None)),
        (0, "all good\n", (True, None)),
        (0, '{"ok": true}', (True, None)),
        (1, "", (False, None)),  # the caller's code failed: nobody is blamed
        (3, '{"ok": true}', (False, None)),
        (0, '{"ok": false, "reason": "no_network", "detail": "storage at 3 MB/s"}', (False, "no_network")),
        (1, '{"ok": false, "reason": "runtime_error", "detail": "missing library"}', (False, "runtime_error")),
        (0, '{"ok": false, "reason": "gremlins"}', (False, None)),
        (0, '{"ok": false}', (False, None)),
        (255, "", (False, "unreachable")),
    ],
)  # fmt: skip
def test_gate_script_verdicts(rc, stdout, expect):
    ok, reason, _, _ = gate.read_hook(gate.Done(rc, stdout, ""), 600)
    assert (ok, reason) == expect


def test_a_hung_gate_script_blames_nobody():
    ok, reason, detail, _ = gate.read_hook(gate.Done(None, "", ""), 600)
    assert (ok, reason) == (False, None) and "600" in detail


def test_the_gate_script_is_sent_on_stdin_with_its_own_timeout(tmp_path, monkeypatch):
    calls = []

    class Recorded:
        def __init__(self, argv, **kw):
            calls.append((argv, kw))

    monkeypatch.setattr(gate, "Child", Recorded)
    spec = Spec(image="img", gpus=("RTX 5090",), max_dph_per_gpu=1, gate_script="echo hi\n",
                gate_timeout=42)  # fmt: skip
    prober(tmp_path).start_hook(("10.0.0.1", 22), spec)
    argv, kw = calls[0]
    assert argv[-1] == gate.HOOK_REMOTE
    assert kw == {"stdin": "echo hi\n", "timeout": 42}


@pytest.mark.parametrize(
    "script,expect",
    [
        ("echo from bash; read x && echo stdin was readable\nexit 4\n", (4, "from bash")),
        ("#!/usr/bin/env python3\nimport sys\nprint('from python', sys.stdin.read() == '')\n",
         (0, "from python True")),
    ],
)  # fmt: skip
def test_the_remote_side_runs_the_script_by_its_interpreter_with_no_stdin(script, expect):
    r = subprocess.run(["sh", "-c", gate.HOOK_REMOTE], input=script, capture_output=True,
                       text=True, timeout=30)  # fmt: skip
    assert (r.returncode, r.stdout.splitlines()[0]) == expect
    assert "stdin was readable" not in r.stdout


@pytest.mark.parametrize(
    "gpu, mib, asked, ok",
    [
        ("NVIDIA H100 80GB HBM3", 81559, "H100-SXM", True),
        ("NVIDIA H100 PCIe", 81559, "H100-SXM", False),  # another chip
        ("NVIDIA H100 PCIe", 81559, "H100", True),
        ("NVIDIA A100-SXM4-40GB", 40960, "A100 80GB", False),
        ("NVIDIA H200", 143771, "H200 141GB", True),
        ("NVIDIA GeForce RTX 4090", 49140, "RTX 4090 24GB", False),  # a 48 GB one
    ],
)  # fmt: skip
def test_the_box_reads_its_gpu_as_the_searches_read_the_offer(tmp_path, gpu, mib, asked, ok):
    smi = SMI.replace("NVIDIA GeForce RTX 5090, 32607", f"{gpu}, {mib}")
    got, reason, detail, _ = real_gate(tmp_path, want={**WANT, "gpus": [asked]}, smi=smi)
    assert (got, reason) == ((True, None) if ok else (False, "wrong_hardware")), detail


def test_the_model_is_matched_as_the_searches_match_it(tmp_path):
    # "NVIDIA GeForce RTX 5090" in the stand-in
    for i, model in enumerate(("rtx5090", "GeForce 5090")):
        ok, reason, detail, _ = real_gate(tmp_path / str(i), want={**WANT, "gpus": [model]})
        assert (ok, reason) == (True, None), detail
    ok, reason, _, _ = real_gate(tmp_path / "x", want={**WANT, "gpus": ["5090 RTX"]})
    assert reason == "wrong_hardware"


def fake_torch(*, hip=False, available=True, count=1, error=0.0, readback=True):
    return f"""
__version__ = "2.10.0"
class version:
    cuda = {None if hip else "13.0"!r}
    hip = {"7.1" if hip else None!r}
class Generator:
    def manual_seed(self, _): return self
class _T:
    def __init__(self, n=1): self._n = n
    def to(self, _): return self
    def cpu(self): return self
    def double(self): return self
    def __matmul__(self, _): return self
    def __sub__(self, _): return self
    def abs(self): return self
    def max(self): return self
    def item(self): return {error}
    def fill_(self, v): self._v = v
    def __getitem__(self, _): return self._v if {readback} else 0
def randn(*_, **__): return _T()
def empty(n, **__): return _T(n)
uint8 = "u8"
class cuda:
    @staticmethod
    def is_available(): return {available}
    @staticmethod
    def device_count(): return {count}
    @staticmethod
    def get_device_capability(_):
        assert not version.hip
        return (12, 1)
    @staticmethod
    def get_device_name(_): return "NVIDIA GB10"
    @staticmethod
    def mem_get_info(_): return (100 * 1024**3, 122 * 1024**3)
    @staticmethod
    def empty_cache(): pass
"""


@pytest.mark.parametrize(
    "gpu, minimum, torch, expected",
    [
        ("GB10", 0, False, (True, None)),
        ("GB10", 65536, False, (False, None)),
        ("GB10 128GB", 0, False, (False, None)),
        ("GB10", 100000, True, (True, None)),
        ("GB10", 200000, True, (False, "wrong_hardware")),
        ("GB10 128GB", 0, True, (True, None)),
        ("GB10 64GB", 0, True, (False, "wrong_hardware")),
    ],
)
def test_gb10_unified_memory(tmp_path, monkeypatch, gpu, minimum, torch, expected):
    monkeypatch.setattr(gate, "GATE_SCRIPT", gate.GATE_SCRIPT.replace("time.sleep(2)", "pass"))
    smi = SMI.replace("NVIDIA GeForce RTX 5090, 32607, 1, 0", "NVIDIA GB10, [N/A], [N/A], [N/A]")
    want = {
        **WANT,
        "gpus": [gpu],
        "min_vram_mib": minimum,
        "capability": [12, 1] if torch else None,
    }
    ok, reason, detail, _ = real_gate(tmp_path, fake_torch() if torch else None, want=want, smi=smi)
    assert (ok, reason) == expected, detail
    if expected == (False, None):
        assert "memory requirement" in detail


@pytest.mark.parametrize(
    "gpu, readings, outcome",
    [
        ("GB10", "[N/A], [N/A], 45", "busy_gpu"),
        ("GB10", "[N/A], 600, [N/A]", "busy_gpu"),
        ("GB10", "invalid, 0, 0", None),
        ("RTX 5090", "[N/A], 0, 0", None),
        ("RTX 5090", "32607, [N/A], 0", None),
        ("RTX 5090", "32607, 0, unknown", None),
    ],
)
def test_only_gb10_can_skip_unavailable_measurements(tmp_path, monkeypatch, gpu, readings, outcome):
    monkeypatch.setattr(gate, "GATE_SCRIPT", gate.GATE_SCRIPT.replace("time.sleep(2)", "pass"))
    smi = SMI.replace("NVIDIA GeForce RTX 5090, 32607, 1, 0", f"NVIDIA {gpu}, {readings}")
    ok, reason, detail, _ = real_gate(tmp_path, want={**WANT, "gpus": [gpu]}, smi=smi)
    assert (ok, reason) == (False, outcome), detail
    if outcome is None:
        assert "cannot read GPU measurement" in detail


def amd_smi(util=0, used=3, index=3, duplicate=False):
    card = {"gpu": 3, "asic": {"market_name": "AMD Instinct MI355X"}, "driver": {"version": "6.14"}}
    metric = {
        "gpu": index,
        "usage": {"gfx_activity": {"value": util, "unit": "%"}},
        "mem_usage": {"total_vram": {"value": 294900, "unit": "MB"}, "used_vram": used},
    }
    metrics = [metric, metric] if duplicate else [metric]
    return f"""#!/bin/sh
case "$*" in
  'static --asic --driver --json') echo '{json.dumps({"gpu_data": [card]})}' ;;
  'metric --usage --mem-usage --json') echo '{json.dumps({"gpu_data": metrics})}' ;;
  *) exit 1 ;;
esac
"""


@pytest.fixture
def amd_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "GATE_SCRIPT", gate.GATE_SCRIPT.replace("time.sleep(2)", "pass"))

    def run(*, smi=amd_smi(), torch=None, **changes):
        want = {**WANT, "gpus": ["AMD MI 355X"], **changes}
        return real_gate(tmp_path, torch, want=want, amd=smi)

    return run


@pytest.mark.parametrize("hip", [True, False])
def test_amd_gate_reports_the_checks_it_ran(amd_gate, hip):
    ok, _, detail, report = amd_gate(torch=fake_torch(hip=True) if hip else None)
    assert ok, detail
    assert report["checks"] == (
        "ROCm checks passed" if hip else "no PyTorch in the image: ROCm checks skipped"
    )
    assert report["gpus"] == ["AMD Instinct MI355X"] and report["driver"] == "6.14"


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"gpus": ["MI350X"]}, "wrong_hardware"),
        ({"num_gpus": 2}, "wrong_hardware"),
        ({"min_vram_mib": 300000}, "wrong_hardware"),
        ({"smi": amd_smi(util=21)}, "busy_gpu"),
        ({"smi": amd_smi(used=513)}, "busy_gpu"),
        ({"smi": amd_smi(util="N/A")}, "runtime_error"),
    ],
)
def test_amd_gate_checks_hardware_without_torch(amd_gate, changes, reason):
    ok, actual, detail, _ = amd_gate(**changes)
    assert (ok, actual) == (False, reason), detail


@pytest.mark.parametrize(
    "metrics, message",
    [({"index": 4}, "inventory and metrics disagree"), ({"duplicate": True}, "duplicate GPU")],
)
def test_amd_gate_checks_hardware_indices(amd_gate, metrics, message):
    ok, reason, detail, _ = amd_gate(smi=amd_smi(**metrics))
    assert (ok, reason) == (False, "runtime_error") and message in detail


@pytest.mark.parametrize(
    "failure, message",
    [
        ({"available": False}, "ROCm unavailable"),
        ({"count": 2}, "torch sees 2 GPUs"),
        ({"error": 1.0}, "matmul differs"),
        ({"readback": False}, "memory read-back failed"),
    ],
)
def test_amd_gate_rejects_broken_rocm(amd_gate, failure, message):
    ok, reason, detail, _ = amd_gate(torch=fake_torch(hip=True, **failure))
    assert (ok, reason) == (False, "runtime_error") and message in detail


@pytest.mark.parametrize("image", [{"torch": fake_torch()}, {"smi": None}])
def test_amd_gate_wrong_image_blames_nobody(amd_gate, image):
    ok, reason, detail, report = amd_gate(**image)
    assert (ok, reason) == (False, None) and "ROCm" in detail
    assert report["needs_cuda"] is None


def test_the_gate_script_is_python_an_old_image_can_run():
    import ast

    ast.parse(gate.GATE_SCRIPT, feature_version=(3, 7))  # no walrus, no match, no 3.8+ syntax
