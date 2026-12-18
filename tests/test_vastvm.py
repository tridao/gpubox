"""Vast VMs: search and teardown need no account SSH identity, creating a VM does."""

import subprocess
from dataclasses import replace

import pytest
from fakes import FAST, FakeCheck, FakeProber, FakeVast, offer

from gpubox import api, cli, policy, providers
from gpubox.errors import ConfigError
from gpubox.gate import Done, Prober
from gpubox.launch import Attempt, Result, Spec, reap
from gpubox.providers import vast, vastvm as vm
from gpubox.state import parse_tag


class Client(vast.Vast):
    def __init__(self):
        self.keys = []
        self.sent = []

    def _call(self, method, path):
        assert (method, path) == ("GET", "/v0/ssh/")
        return self.keys

    def create(self, offer_id, payload):
        self.sent.append((offer_id, payload))
        return 12


@pytest.fixture
def setup(tmp_path, monkeypatch):
    bootstrap = Prober(tmp_path / "bootstrap")
    monkeypatch.delenv(vm.PERSONAL_PIN, raising=False)
    monkeypatch.setenv("GPUBOX_VAST_VM_IDENTITY", str(bootstrap.key))
    cl = Client()
    cl.keys = [{"key": bootstrap.pubkey}]
    return vm.VastVM(cl), cl, Spec(image=vm.IMAGE, gpus=("RTX 4090",), max_dph_per_gpu=1)


def test_vm_offer_requires_returned_flag_and_lifetime(tmp_path, monkeypatch):
    spec = Spec(image="", gpus="RTX 5090", max_dph_per_gpu=1)
    client = FakeVast(
        {},
        offers=[
            {**offer(1), "vms_enabled": True},
            {**offer(2), "vms_enabled": False},
            {**offer(3), "vms_enabled": True, "end_date": 1},
            {**offer(4), "vms_enabled": True},
            offer(5),
        ],
    )
    monkeypatch.delenv("GPUBOX_VAST_VM_IDENTITY", raising=False)
    monkeypatch.delenv("GPUBOX_STORE_URL", raising=False)
    settings = api.Settings(provider="vast-vm", state_dir=tmp_path, api_key="k")
    monkeypatch.setattr(vast, "Vast", lambda key: client)
    policy.Observations(settings.observations_path).add(
        policy.observation("failed_admission", 4, 4, "test", reason="wrong_hardware")
    )
    result, blocked = api.search(spec, settings=settings)
    assert 4 in blocked and [r["machine_id"] for r in result] == [1]
    assert client.queries[0]["vms_enabled"] == {"eq": True}
    assert "vms_enabled" not in vast.offer_query(spec)


def test_vm_requires_registered_bootstrap_key(setup):
    provider, cl, spec = setup
    public = cl.keys[0]["key"]
    offer = {"id": 5, "vms_enabled": True}
    for rows in (
        [],
        [{"key": "ssh-ed25519 unrelated"}],
        [{"public_key": public, "deleted_at": "yesterday"}],
    ):
        cl.keys = rows
        with pytest.raises(ConfigError, match="does not list"):
            provider.create(offer, spec, "tag", "run-public", 100)
    assert not cl.sent
    cl.keys = [{"public_key": public.rsplit(" ", 1)[0] + " other-comment"}]
    assert provider.create(offer, spec, "tag", "run-public", 100) == 12
    assert cl.sent == [
        (
            5,
            {
                "image": vm.IMAGE,
                "disk": spec.disk_gb,
                "label": "tag",
                "runtype": "ssh_direct",
                "target_state": "running",
            },
        )
    ]


def test_vm_personal_pin_only_accepts_a_verified_key_and_empty_listing(setup, monkeypatch):
    provider, cl, spec = setup
    key, _ = vm.identity()
    pin = subprocess.check_output(
        ["ssh-keygen", "-l", "-E", "sha256", "-f", str(key.with_suffix(".pub"))], text=True
    ).split()[1]
    monkeypatch.setenv(vm.PERSONAL_PIN, pin + "x")
    with pytest.raises(ConfigError, match="does not match"):
        provider.bootstrap_key()
    monkeypatch.setenv(vm.PERSONAL_PIN, pin)
    for rows in ([{**cl.keys[0], "deleted_at": "yesterday"}], [{"key": "ssh-ed25519 other"}]):
        cl.keys = rows
        with pytest.raises(ConfigError, match="does not list"):
            provider.bootstrap_key()
    cl.keys = [None]
    with pytest.raises(vast.VastError, match="SSH key listing"):
        provider.bootstrap_key()
    with monkeypatch.context() as m:

        def unavailable():
            raise vast.VastError(503, "unavailable")

        m.setattr(cl, "ssh_keys", unavailable)
        with pytest.raises(vast.VastError, match="unavailable"):
            provider.bootstrap_key()
    assert not cl.sent
    cl.keys = []
    assert provider.bootstrap_key() == key
    assert provider.create({"id": 5, "vms_enabled": True}, spec, "tag", "key", 100) == 12
    assert pin not in str(cl.sent) and not provider.options()


def test_vm_unanswered_create_warns_about_billing(setup, capsys):
    _, _, spec = setup
    attempt = Attempt(1, "tag", 1, 1, 1, 0.1)
    result = Result([], [attempt], 1, unanswered=[attempt])
    cli.report_result(spec, result, "test", 100, vm.VastVM)
    out = capsys.readouterr().out
    assert "expiry alone does not stop billing" in out and "gpubox down" in out


def test_vm_refuses_wrong_image_missing_identity_or_non_vm(setup, monkeypatch):
    provider, cl, spec = setup
    with pytest.raises(ConfigError, match="VM offer"):
        provider.create({"id": 5}, spec, "tag", "key", 100)
    with pytest.raises(ConfigError, match="VM offer"):
        provider.create(
            {"id": 5, "vms_enabled": True}, replace(spec, image="ubuntu"), "t", "k", 100
        )
    monkeypatch.delenv("GPUBOX_VAST_VM_IDENTITY")
    with pytest.raises(ConfigError, match="IDENTITY"):
        provider.create({"id": 5, "vms_enabled": True}, spec, "tag", "key", 100)
    assert not cl.sent


def test_vm_refuses_a_mismatched_bootstrap_identity(setup, tmp_path):
    provider, cl, spec = setup
    other = Prober(tmp_path / "other")
    key, _ = vm.identity()
    key.with_suffix(".pub").write_text(other.pubkey)
    cl.keys = [{"key": other.pubkey}]
    with pytest.raises(ConfigError, match="matching"):
        provider.create({"id": 5, "vms_enabled": True}, spec, "tag", "key", 100)
    assert not cl.sent


def test_vm_bootstrap_identity_is_only_used_for_first_ssh(setup, tmp_path, monkeypatch):
    provider, _, _ = setup
    prober = provider.launch_prober(tmp_path / "run")
    monkeypatch.setattr(prober, "_start", lambda argv, *a, **k: argv)
    ep = ("192.0.2.1", 2022)
    argv = prober.start_ready(ep)
    assert argv[argv.index("-i") + 1] == str(vm.identity()[0])
    assert "ForwardAgent=no" in argv and "IdentityAgent=none" in argv
    assert "systemd-detect-virt" in argv[-1] and prober.pubkey in argv[-1]
    argv = prober.ssh(ep, "true")
    assert argv[argv.index("-i") + 1] == str(prober.key)
    assert providers.kind_of({"provider": "vast-vm"}).lease == "reaper"


def test_vm_docker_gate_follows_native_success_once(setup, tmp_path, monkeypatch):
    provider, _, spec = setup
    prober = provider.launch_prober(tmp_path / "run")
    ep = ("192.0.2.1", 2022)
    native = None
    docker = None
    calls = []

    def start(argv, read, **kw):
        assert argv[argv.index("-i") + 1] == str(prober.key)
        calls.append(kw["stdin"])
        if kw["stdin"] == vm.DOCKER_GATE:
            return FakeCheck(lambda: read(docker) if docker else None)
        return FakeCheck(lambda: native)

    monkeypatch.setattr(prober, "_start", start)
    check = prober.start_gate(ep, spec)
    assert check.poll() is None and len(calls) == 1
    native = (False, "busy_gpu", "busy", {})
    assert check.poll() == native and len(calls) == 1
    native = (True, None, "", {"checks": "native", "gpus": ["RTX 4090"]})
    check = prober.start_gate(ep, spec)
    assert check.poll() is None and check.poll() is None
    assert calls.count(vm.DOCKER_GATE) == 1
    docker = Done(0, "Docker GPU check passed\n", "")
    ok, _, _, report = check.poll()
    assert ok and report["checks"] == "native; Docker GPU check passed"
    assert report["gpus"] == ["RTX 4090"]


@pytest.mark.parametrize("rc", [None, 0, 124, 125, 255])
def test_vm_docker_gate_requires_clean_exit_and_confirmation(rc):
    stdout = "Docker GPU check passed" if rc else "partial output"
    ok, reason, detail, _ = vm.docker_result(Done(rc, stdout, "x" * 500 + "last line"), {})
    assert not ok and reason is None
    assert ("timed out" if rc in (None, 124) else "last line") in detail


# Only shell functions and the two read-only utilities linked into the test
# directory are on PATH. The test never reaches a real Docker daemon or apt.
FAKE_VM = r"""
nvidia-smi() { printf 'GPU-B\nGPU-A\n'; }
docker() {
    if [ "$1" = info ]; then echo "$runtimes"; return; fi
    echo "$*" >> calls
    if [ "$fail" = yes ]; then echo 'could not select device driver' >&2; return 125; fi
    printf '%b\n' "$devices"
}
curl() { echo curl >> calls; }
mktemp() { echo test-key; }
rm() { :; }
sha256sum() { read -r hash file; echo check-key >> calls; test "$trusted" = yes; }
install() { echo install-key >> calls; }
dpkg() { echo amd64; }
apt-get() {
    echo "apt-get $*" >> calls
    nvidia-ctk() { echo "ctk $*" >> calls; }
}
systemctl() { echo "$*" >> calls; }
"""


@pytest.mark.parametrize(
    "mode", ["ready", "unconfigured", "missing", "bad-key", "wrong-gpu", "failed"]
)
def test_vm_docker_setup(tmp_path, mode):
    import shutil

    for tool in ("sort", "grep"):
        (tmp_path / tool).symlink_to(shutil.which(tool))
    script = vm.DOCKER_GATE.replace("/etc/apt/sources.list.d/", "./").replace(
        "/usr/share/keyrings/", "./"
    )
    ready = mode in ("ready", "wrong-gpu", "failed")
    tools = FAKE_VM
    if mode == "unconfigured":
        tools += 'nvidia-ctk() { echo "ctk $*" >> calls; }\n'
    result = subprocess.run(
        ["/bin/bash", "-s"],
        input=tools + script,
        text=True,
        capture_output=True,
        cwd=tmp_path,
        env={
            "PATH": str(tmp_path),
            "runtimes": '{"nvidia":{}}' if ready else "{}",
            "devices": "GPU-A\\nGPU-C" if mode == "wrong-gpu" else "GPU-A\\nGPU-B",
            "trusted": "no" if mode == "bad-key" else "yes",
            "fail": "yes" if mode == "failed" else "no",
        },
        timeout=5,
    )
    calls = (tmp_path / "calls").read_text().splitlines()
    if mode == "bad-key":
        assert result.returncode and calls == ["curl", "check-key"]
        return
    assert calls[-1].startswith("run --rm --gpus all ubuntu:22.04 nvidia-smi --query-gpu=uuid")
    if ready:
        assert len(calls) == 1
    else:
        assert calls[-3:-1] == ["ctk runtime configure --runtime=docker", "restart docker"]
        if mode == "missing":
            assert calls[:3] == ["curl", "check-key", "install-key"]
            assert "signed-by=" in (tmp_path / "gpubox-nvidia.list").read_text()
            assert calls[-4].endswith("install -y --no-install-recommends nvidia-container-toolkit")
        else:
            assert len(calls) == 3
    expected = mode not in ("wrong-gpu", "failed")
    assert (result.returncode == 0) == expected, result.stderr
    assert ("Docker GPU check passed" in result.stdout) == expected


@pytest.fixture
def rental(setup, tmp_path, monkeypatch, capsys):
    _, cl, spec = setup
    client = FakeVast({1: "ok"}, offers=[{**offer(1, gpu="RTX 4090"), "vms_enabled": True}])
    monkeypatch.setattr(vast, "Vast", lambda key: client)
    monkeypatch.setattr(client, "ssh_keys", cl.ssh_keys, raising=False)
    monkeypatch.setattr(vm, "VMProber", lambda key_dir, bootstrap: FakeProber(client))
    monkeypatch.delenv("GPUBOX_STORE_URL", raising=False)
    monkeypatch.delenv("GPUBOX_ACCOUNT_ID", raising=False)
    settings = api.Settings(provider="vast-vm", state_dir=tmp_path, api_key="k")
    run = api.up(spec, namespace="dev", name="vm", settings=settings, policy=FAST)
    monkeypatch.delenv("GPUBOX_VAST_VM_IDENTITY")
    return run, settings, client


def test_vm_launch_and_teardown_use_the_same_provider(rental):
    run, settings, client = rental
    assert run.kind is vm.VastVM and client.payloads[0]["runtype"] == "ssh_direct"
    api.down(settings=settings, policy=FAST)
    assert not client.ours()


def test_vm_renew_and_reap_need_no_ssh(rental, capsys):
    run, settings, client = rental
    assert "gpubox reap --provider vast-vm --namespace dev --destroy" in capsys.readouterr().out
    (box,) = run.boxes
    with pytest.raises(ConfigError, match="cannot destroy itself"):
        box.start("true", destroy_after=True)
    original = run.expiry
    renewed = run.renew(ttl_min=180)
    assert renewed > original and parse_tag(client.live[box.instance_id]["label"]).expiry == renewed

    # A separate reaper knows only the provider and namespace, not the run's state.
    provider = settings.named_provider()
    after = renewed + FAST.expiry_margin + 1
    assert reap(provider, FAST, "dev", destroy=True, now=original + FAST.expiry_margin + 1) == 0
    assert reap(provider, FAST, "other", destroy=True, now=after) == 0
    assert reap(provider, FAST, "dev", now=after) == 0
    assert client.ours() == [box.instance_id] and not client.destroyed
    assert reap(provider, FAST, "dev", destroy=True, now=after) == 0
    assert client.destroyed == [box.instance_id]
    api.down(settings=settings, policy=FAST)
