"""A Vast Linux VM, reached directly, without running a user container as its shell.

Vast's KVM image imports the user's personal SSH keys at creation. The first
SSH session installs this run's public key, then every normal session uses only
the run's key. Nothing registers an account key or sends a private key to a VM.
Only an external reaper or down ends a rental: no account API key goes on it.
"""

import base64
import hashlib
import os
import shlex
import subprocess
from pathlib import Path

from ..errors import ConfigError
from ..gate import READY_TIMEOUT, Check, Done, Prober, read_ready
from . import vast

IMAGE = "docker.io/vastai/kvm:ubuntu_terminal"
PERSONAL_PIN = "GPUBOX_VAST_VM_PERSONAL_FINGERPRINT"

# The Ubuntu VM image ships Docker but not always the NVIDIA runtime. Only a
# fresh VM that passed the native gate gets configured, before any user job.
DOCKER_GATE = r"""set -euo pipefail
export LC_ALL=C DEBIAN_FRONTEND=noninteractive
host=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sort)
test -n "$host" || { echo 'no GPU UUIDs on the VM' >&2; exit 1; }
runtime=$(docker info --format '{{json .Runtimes}}')
if ! grep -q '"nvidia"' <<<"$runtime"; then
    if ! command -v nvidia-ctk >/dev/null; then
        repo=https://nvidia.github.io/libnvidia-container
        key=/usr/share/keyrings/gpubox-nvidia.asc
        list=/etc/apt/sources.list.d/gpubox-nvidia.list
        tmp=$(mktemp)
        trap 'rm -f "$tmp"' EXIT
        curl -fsSL --retry 2 --max-time 25 "$repo/gpgkey" -o "$tmp"
        echo "c880576d6cf75a48e5027a871bac70fd0421ab07d2b55f30877b21f1c87959c9  $tmp" | sha256sum -c -
        install -m 644 "$tmp" "$key"
        echo "deb [signed-by=$key] $repo/stable/deb/$(dpkg --print-architecture) /" > "$list"
        apt-get -o Dir::Etc::sourcelist="$list" -o Dir::Etc::sourceparts=- \
            -o APT::Update::Error-Mode=any update -qq
        apt-get -o DPkg::Lock::Timeout=60 install -y --no-install-recommends nvidia-container-toolkit
    fi
    nvidia-ctk runtime configure --runtime=docker
    systemctl restart docker
fi
guest=$(docker run --rm --gpus all ubuntu:22.04 nvidia-smi --query-gpu=uuid --format=csv,noheader | sort)
if [ "$guest" != "$host" ]; then
    echo 'Docker and the VM see different GPUs' >&2
    exit 1
fi
echo 'Docker GPU check passed'
"""


def docker_result(done: Done, report: dict):
    """A toolkit or image pull failure rejects this VM without blocking the host."""
    if done.timed_out or done.rc == 124:
        return False, None, "Docker GPU setup timed out", report
    if done.rc != 0 or done.stdout.strip().splitlines()[-1:] != ["Docker GPU check passed"]:
        tail = (done.stderr or done.stdout).strip()[-300:]
        return False, None, f"Docker GPU check failed (rc={done.rc}): {tail}", report
    checks = [report.get("checks"), "Docker GPU check passed"]
    return True, None, "", {**report, "checks": "; ".join(filter(None, checks))}


class VMGate:
    """Poll the host gate first and then the Docker probe. Both subprocesses
    belong to the prober, so cancellation stops either phase of the check."""

    def __init__(self, native: Check, start_docker):
        self.native = native
        self.start_docker = start_docker
        self.docker = None

    def poll(self):
        if self.docker is None:
            result = self.native.poll()
            if result is None:
                return None
            ok, _, _, report = result
            if not ok:
                return result
            self.docker = self.start_docker(report)
        return self.docker.poll()

    def kill(self):
        (self.docker or self.native).kill()


def identity() -> tuple[Path, list[str]]:
    """The local identity and its public key without the comment. The bootstrap
    cannot prompt for a passphrase or use an SSH agent."""
    value = os.environ.get("GPUBOX_VAST_VM_IDENTITY")
    if not value:
        raise ConfigError("set GPUBOX_VAST_VM_IDENTITY to a local Vast account SSH identity")
    key = Path(value).expanduser().absolute()
    try:
        public = Path(f"{key}.pub").read_text().split()[:2]
        derived = subprocess.run(
            ["ssh-keygen", "-y", "-P", "", "-f", str(key)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        raise ConfigError("cannot read GPUBOX_VAST_VM_IDENTITY and its .pub file") from None
    if derived.returncode or len(public) != 2 or derived.stdout.split()[:2] != public:
        raise ConfigError("GPUBOX_VAST_VM_IDENTITY needs a usable private key and matching .pub")
    return key, public


def fingerprint(public: list[str]) -> str:
    """OpenSSH's SHA256 fingerprint of the public key verified by ssh-keygen."""
    digest = hashlib.sha256(base64.b64decode(public[1], validate=True)).digest()
    return "SHA256:" + base64.b64encode(digest).decode("ascii").rstrip("=")


def registered(rows: list[dict], public: list[str]) -> bool:
    for row in rows:
        if row.get("deleted_at"):
            continue
        key = row.get("key") or row.get("public_key")
        if isinstance(key, str) and key.split()[:2] == public:
            return True
    return False


class VMProber(Prober):
    def __init__(self, key_dir: Path, bootstrap: Path):
        super().__init__(key_dir)
        self.bootstrap = bootstrap

    def start_ready(self, ep):
        # A retry after a dropped reply must not append the same key twice.
        key = shlex.quote(self.pubkey)
        remote = (
            "test ! -e /.dockerenv && test ! -e /run/.containerenv && "
            "systemd-detect-virt --vm --quiet && "
            "umask 077 && mkdir -p ~/.ssh && cd ~/.ssh && touch authorized_keys && "
            f"(grep -Fqx -- {key} authorized_keys || printf '\\n%s\\n' {key} >> authorized_keys)"
        )
        argv = self.ssh(ep, remote, connect_timeout=8, identity=self.bootstrap)
        return self._start(argv, read_ready, timeout=READY_TIMEOUT)

    def start_gate(self, ep, spec):
        def start_docker(report):
            argv = self.ssh(ep, "timeout -k 5 210 bash -s", tty=False)
            return self._start(
                argv, lambda done: docker_result(done, report), stdin=DOCKER_GATE, timeout=240
            )

        return VMGate(super().start_gate(ep, spec), start_docker)


class VastVM(vast.VastProvider):
    name = "vast-vm"
    vm_only = True
    own_sshd = False
    self_destroy = False
    lease = "reaper"
    default_spare = 0
    features = frozenset({"image", "price_cap", "exclude_country", "ssh_config"})

    _bootstrap: Path | None = None

    def bootstrap_key(self) -> Path:
        """Check once per launch, before recording a create. Neither search nor
        teardown needs the account's SSH identity."""
        if self._bootstrap is not None:
            return self._bootstrap
        key, public = identity()
        pin = os.environ.get(PERSONAL_PIN)
        if pin is not None and pin != fingerprint(public):
            raise ConfigError(f"{PERSONAL_PIN} does not match GPUBOX_VAST_VM_IDENTITY")
        rows = self.client.ssh_keys()
        # A team API key can return [] even though the VM imports personal keys.
        # A pin attests to registration in the personal UI only in that case.
        missing = "the Vast account does not list the local VM bootstrap public key"
        if rows:
            if not registered(rows, public):
                raise ConfigError(missing)
        elif not pin:
            raise ConfigError(
                f"{missing}. For a team, confirm the key in Individual > SSH Keys, then set "
                f"{PERSONAL_PIN} to its SHA256 fingerprint"
            )
        self._bootstrap = key
        return key

    def launch_prober(self, key_dir: Path) -> VMProber:
        return VMProber(key_dir, self.bootstrap_key())

    def create(self, offer, spec, label, pubkey, expiry, avoid=()):
        if spec.image != IMAGE or offer.get("vms_enabled") is not True:
            raise ConfigError(f"Vast VMs require a verified VM offer and --image {IMAGE}")
        self.bootstrap_key()  # Direct callers must pass the same preflight as the launcher.
        return self.client.create(
            offer["id"],
            {
                "image": IMAGE,
                "disk": spec.disk_gb,
                "label": label,
                "target_state": "running",
                "runtype": "ssh_direct",
            },
        )
