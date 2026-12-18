"""Lium: how its API is asked and read, a launch on it, and its CLI options.

`FakeApi` stands in for `lium.Client`: it answers `call(method, path, ...)` as the API
does, from a list of nodes and a dict of pods, and `fail` makes chosen calls answer
otherwise first (PASS: that call is answered as usual).
"""

import shlex
import time

import pytest
from fakes import FAST
from test_runpod import PodProber

from gpubox import cli
from gpubox import launch as L
from gpubox.errors import ConfigError
from gpubox.providers import base as prov
from gpubox.providers import httpapi
from gpubox.providers import lium as lm
from gpubox.onbox import CONTAINER_INIT
from gpubox.state import State, make_tag, parse_tag

RUN_ID = "dev.lium.0123456789ab"
EXPIRY = int(time.time()) + 3600
SPEC = L.Spec(image="img:1", gpus=("RTX 4090",), max_dph_per_gpu=1.0)
KIB = 1024**2  # per GB
PASS = object()


def uid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def node(n, gpu="NVIDIA GeForce RTX 4090", price=0.35, total=1, free=1, least=1, **kw):
    """A node as /executors lists it: by default one 4090 that a gpubox Spec accepts."""
    x = {
        "id": uid(n), "machine_name": gpu, "gpu_class": gpu, "price_per_gpu": price,
        "gpu_count": total, "available_gpu_count": free, "tier": "secure",
        "min_gpu_count_for_rental": least, "min_gpu_count_for_ssh_only_rental": least,
        "frequent_rent_failures": False, "disk_health_ok": True, "is_slow_machine": False,
        "removal_at": None, "scheduled_notice": None, "reliability_score": 99.5,
        "effective_download_speed_mbps": 800.0, "max_cuda_version": 13.0,
        "free_port_count": 99, "provider_key": f"provider-{n}",
        "location": {"country_code": "US", "city": "Austin"},
        "specs": {
            "is_spot": False,
            "cpu": {"count": 24 * total},
            "ram": {"total": (64 * total + 8) * KIB, "pod_reserve": 8 * KIB},
            "hard_disk": {"free": 500 * total * KIB},
            "gpu": {"details": [{"capacity": 24564}] * total},
        },
    }  # fmt: skip
    for k, v in kw.items():
        if k in ("is_spot", "cpu", "ram", "hard_disk", "gpu"):
            x["specs"][k] = v
        else:
            x[k] = v
    return x


NODES = [
    node(1, price=0.40),
    node(2, price=0.30, total=4, free=3, least=1),  # holds three single-GPU boxes
    node(3, price=0.10, gpu="NVIDIA H100 80GB HBM3"),  # not the model asked for
    node(4, price=1.50),  # above the cap
    node(5, price=0.20, is_spot=True),  # interruptible
    node(6, price=0.20, tier="spot"),
    node(7, price=0.20, total=2, free=2, least=None),  # rents only whole
    node(8, price=0.20, max_cuda_version=12.8),
    node(10, price=0.20, reliability_score=90.0),
    node(11, price=0.20, frequent_rent_failures=True),
    node(12, price=0.20, cpu={"count": 8}),  # too few CPUs for the default 16
    node(13, price=0.20, effective_download_speed_mbps=None),
    node(14, price=0.20, scheduled_notice={"starting_at": "2026-01-01T00:00:00Z"}),
    node(24, price=0.20, scheduled_notice={"starting_at": None}),  # a start not said: now
    node(15, price=0.20, free_port_count=0),
    node(16, price=0.20, ram={"total": 36 * KIB, "pod_reserve": 8 * KIB}),
    node(17, price=0.20, available_gpu_count=0),
    node(18, price=0.995),  # within the cap, but not the cent Lium may add
    node(19, price=0.20, reliability_score=None),  # a new node: not yet known to be reliable
    node(20, price=0.20, removal_at="2026-01-01T00:00:00"),
    node(21, price=0.20, location={"country_code": "", "city": "x"}),
    node(22, price=0.20, total=8, hard_disk={"free": 300 * KIB}),  # 37 GB of it for one GPU
]


class FakeApi:
    def __init__(self, nodes=None):
        self.nodes = list(NODES if nodes is None else nodes)
        self.pods, self.templates, self.calls, self.fail = {}, {}, [], {}
        self.full = set()  # nodes that refuse a rent: rented since the listing
        self.stuck = set()  # nodes whose running pods refuse a removal time
        self.closing = set()  # nodes whose provider closes a pod as it starts (a spot node's may)
        self.lose = 0  # rents that rent, then lose their answer
        self.n = 0

    def call(self, method, path, *, body=None, query=None, retries=2, timeout=None, headers=None):
        self.calls.append((method, path, body, retries, headers))
        parts = path.split("/")
        key = f"{method} {parts[0]}" + (f" {parts[-1]}" if len(parts) > 2 else "")
        if len(parts) == 2:
            key = f"{method} {parts[0]} {parts[1]}"
        if self.fail.get(key):
            answer = self.fail[key].pop(0)
            if isinstance(answer, Exception):
                raise answer
            if answer is not PASS:
                return answer
        if path == "executors":
            return self.nodes
        if path == "users/me":
            return {"id": uid(999), "balance": 10.0, "workspace": {"id": uid(998)}}
        if path == "templates" and method == "POST":
            self.n += 1
            self.templates[uid(5000 + self.n)] = body
            return {"id": uid(5000 + self.n), **body}
        if parts[0] == "templates" and method == "DELETE":
            self.templates.pop(parts[1], None)
            return {"success": True}
        if parts[0] == "executors" and parts[2] == "rent":
            return self.rent(parts[1], body, headers["Idempotency-Key"])
        if path == "pods" and method == "GET":
            return [dict(p) for p in self.pods.values()]
        pid = parts[1]
        if pid not in self.pods:
            raise err(404, "pod_not_found")
        pod = self.pods[pid]
        if parts[-1] == "schedule-removal":
            if pod["status"] == "RUNNING" and pod["node"] in self.stuck:
                raise err(500, "internal_error")
            pod["removal_scheduled_at"] = body["removal_scheduled_at"].rstrip("Z")  # as shown
            return dict(pod)
        if method == "GET":
            pod["gets"] += 1
            if pod["status"] == "PENDING" and pod["gets"] > 1 and pod["node"] in self.closing:
                pod["status"] = "BROKEN"
            if pod["status"] == "PENDING" and pod["gets"] > 1:
                # It starts after the rent's own lookup, and Lium sets its removal time then.
                hours = pod["body"]["termination_hours"]
                pod["status"] = "RUNNING"
                pod["removal_scheduled_at"] = lm.rfc3339(int(time.time()) + hours * 3600)[:-1]
            return dict(pod)
        if method == "DELETE":
            pod["status"] = "DELETING"
            return {"success": True, "message": "Pod deletion started"}
        if method == "PATCH":
            pod["pod_name"] = body["pod_name"]
            return dict(pod)
        raise AssertionError((method, path))

    def rent(self, nid, body, key):
        if nid in self.full:
            raise err(400, "node_unavailable")
        for p in self.pods.values():  # the same key: the first answer, for the same body
            if p["key"] == key:
                if p["body"] != body:
                    raise err(422, "idempotency_key_reused")
                return {"success": True, "pod_id": p["id"]}
        self.n += 1
        pid = uid(9000 + self.n)
        self.pods[pid] = {
            "id": pid, "pod_name": body["pod_name"], "status": "PENDING", "node": nid,
            "ssh_connect_cmd": f"ssh root@203.0.113.{self.n} -p {20000 + self.n}",
            "removal_scheduled_at": None, "key": key, "body": body, "gets": 0,
        }  # fmt: skip
        if self.lose:
            self.lose -= 1
            raise lm.LiumError(0, "POST: timed out")
        return {"success": True, "pod_id": pid, "phase": "queued"}


def err(status, code):
    e = lm.LiumError(status, f"HTTP {status}: {code}")
    e.code = code
    return e


def make(api=None):
    api = api or FakeApi()
    return lm.Lium(api), api


def rents(api):
    return [c for c in api.calls if c[1].endswith("/rent")]


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(lm.time, "sleep", lambda s: None)


# ------------------------------------------------------------------ offers


def test_offers_are_nodes_that_can_take_the_box_cheapest_first_each_once_per_slot():
    p, api = make()
    offers, note = p.candidates(SPEC, {}, L.Policy(spare=1))
    # Node 2 holds three boxes, node 1 one; the race has two slots.
    assert [(o["_node"], o["dph_total"]) for o in offers] == [
        (uid(2), 0.30), (uid(1), 0.40), (uid(2), 0.30),
    ]  # fmt: skip
    assert len({o["id"] for o in offers}) == len(offers) and "Lium" in note
    o = offers[0]
    assert o["machine_id"] == uid(2) and o["cuda_max_good"] == 13.0
    assert o["geolocation"] == "Austin, US" and o["gpu_name"] == "NVIDIA GeForce RTX 4090"
    assert (o["cpu_cores_effective"], o["cpu_ram"] / 1024) == (24, 64)  # a quarter of the node
    assert o["failure_domain"] == "provider-2"  # the image rule's witness


def test_spot_nodes_only_for_an_interruptible_box_and_then_beside_the_others():
    spot = L.Spec(image="i", gpus=("RTX 4090",), max_dph_per_gpu=1.0, interruptible=True)
    p, _ = make(FakeApi([*NODES, node(23, price=0.30, is_spot=True)]))
    offers = p.candidates(spot, {}, L.Policy(spare=0))[0]
    # The spot nodes 5 and 6 are cheapest; at a tie, the node that is not spot goes first.
    assert [o["_node"] for o in offers] == [uid(5), uid(6), uid(2), uid(23), uid(1)]
    assert offers[0]["geolocation"] == "Austin, US (spot)"
    assert "(spot)" not in offers[2]["geolocation"]
    assert uid(5) not in {o["_node"] for o in p.candidates(SPEC, {}, L.Policy())[0]}


def test_a_spot_node_is_not_held_to_a_reliability_score_it_does_not_have():
    spot = L.Spec(image="i", gpus=("RTX 4090",), max_dph_per_gpu=1.0, interruptible=True)
    nodes = [node(1, is_spot=True, reliability_score=None), node(2, reliability_score=None),
             node(3, is_spot=True, reliability_score=90.0)]  # fmt: skip
    p, _ = make(FakeApi(nodes))
    assert [o["_node"] for o in p.candidates(spot, {}, L.Policy(spare=0))[0]] == [uid(1)]


def test_a_node_offers_no_more_boxes_than_it_has_free_ports():
    p, _ = make(FakeApi([node(2, total=4, free=3, free_port_count=1)]))
    assert len(p.candidates(SPEC, {}, L.Policy(spare=2))[0]) == 1


def test_a_node_that_rents_only_whole_is_offered_only_for_all_its_free_gpus():
    p, _ = make(FakeApi([node(7, total=2, free=2, least=None)]))
    assert p.candidates(SPEC, {}, L.Policy())[0] == []
    two = L.Spec(image="i", gpus=("4090",), max_dph_per_gpu=1.0, num_gpus=2)
    (offer,) = p.candidates(two, {}, L.Policy(spare=3))[0]  # one box, however many slots
    assert offer["dph_total"] == 0.7


def test_the_disk_is_judged_by_the_share_of_the_gpus_rented():
    p, _ = make(FakeApi([node(22, total=8, hard_disk={"free": 300 * KIB})]))
    assert p.candidates(SPEC, {}, L.Policy())[0] == []  # 300 GB, of which 37 for one GPU
    small = L.Spec(image="i", gpus=("4090",), max_dph_per_gpu=1.0, disk_gb=30)
    assert len(p.candidates(small, {}, L.Policy())[0]) == 1


def test_what_is_not_stated_does_not_meet_a_minimum():
    nodes = [node(1, max_cuda_version=None), node(2, location={}),
             node(3, price_per_gpu="cheap"), node(4, ram=None),
             node(5, reliability_score=None), node(6, scheduled_notice={})]  # fmt: skip
    nodes.append({**node(7), "specs": None})
    p, _ = make(FakeApi(nodes))
    assert p.candidates(SPEC, {}, L.Policy())[0] == []
    # Without a minimum, an unknown reliability or country is no reason to leave one out.
    spec = L.Spec(image="i", gpus=(), max_dph_per_gpu=1.0, min_reliability=0,
                  exclude_countries=())  # fmt: skip
    assert {o["_node"] for o in p.candidates(spec, {}, L.Policy())[0]} == {uid(2), uid(5)}


def test_a_removal_or_maintenance_after_the_lease_is_no_reason_to_leave_a_node_out():
    later = lm.rfc3339(int(time.time()) + 6 * 3600)
    nodes = [node(1, removal_at=later), node(2, scheduled_notice={"starting_at": later})]
    p, _ = make(FakeApi(nodes))
    assert len(p.candidates(SPEC, {}, L.Policy(spare=0))[0]) == 2
    long = L.Spec(image="i", gpus=("4090",), max_dph_per_gpu=1.0, ttl_min=8 * 60)
    assert p.candidates(long, {}, L.Policy())[0] == []


def test_lium_includes_cn_by_default_but_not_unknown_countries():
    p, _ = make(FakeApi([*NODES, node(9, location={"country_code": "CN"})]))
    found = {o["_node"] for o in p.candidates(SPEC, {}, L.Policy())[0]}
    assert uid(9) in found and uid(21) not in found
    skip = L.Spec(image="i", gpus=(), max_dph_per_gpu=1.0, exclude_countries=("cn",))
    assert not {uid(9), uid(21)} & {o["_node"] for o in p.candidates(skip, {}, L.Policy())[0]}
    spec = L.Spec(image="i", gpus=(), max_dph_per_gpu=1.0, exclude_countries=("US",))
    (only,) = p.candidates(spec, {}, L.Policy())[0]  # all in the US, but one in CN
    assert only["_node"] == uid(9)  # and one that does not say where it is: left out
    spec = L.Spec(image="i", gpus=(), max_dph_per_gpu=1.0, exclude_countries=())
    found = {o["_node"] for o in p.candidates(spec, {}, L.Policy())[0]}
    assert {uid(3), uid(9), uid(21)} <= found


# ------------------------------------------------------------------ the rent


def test_lium_mirror_is_per_node_and_a_miss_is_local():
    nodes = [node(1, location={"country_code": "cn"}, is_spot=True), node(2)]
    p, api = make(FakeApi(nodes))
    spec = L.Spec(image="python:3", gpus=(), max_dph_per_gpu=1, interruptible=True)
    offers, _ = p.candidates(spec, {}, L.Policy(spare=0))
    assert len(offers) == 2
    for i, offer in enumerate(offers, 1):
        pid = p.create(offer, spec, make_tag(RUN_ID, i, EXPIRY), "k", EXPIRY)
        image = api.templates[api.pods[pid]["body"]["template_id"]]["docker_image"]
        cn = offer["_node"] == uid(1)
        assert image == ("mirror.gcr.io/library/python:3" if cn else "python:3")
        view = p.view({"id": pid, "actual_status": "PENDING", "phase": "manifest unknown"})
        assert view.problem == ("pull" if cn else "image")
    assert spec.image == "python:3"


@pytest.mark.parametrize("call", ["POST templates", "POST executors rent"])
def test_lium_mirror_refusal_does_not_stop_a_direct_pull(call):
    p, api = make(FakeApi([node(1, location={"country_code": "CN"})]))
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    api.fail[call] = [err(400, "image_not_found")]
    with pytest.raises(prov.CreateRefused):
        p.create(offer, SPEC, make_tag(RUN_ID, 1, EXPIRY), "k", EXPIRY)
    assert not api.templates and not api.pods


@pytest.mark.parametrize("image", ["ghcr.io/org/img:1", "-x"])
def test_lium_mirror_leaves_other_registries_and_invalid_inputs_alone(image):
    p, api = make(FakeApi([node(1, location={"country_code": "CN"})]))
    spec = L.Spec(image=image, gpus=(), max_dph_per_gpu=1)
    offer = p.candidates(spec, {}, L.Policy())[0][0]
    if image == "-x":
        with pytest.raises(ConfigError, match="not an image"):
            p.create(offer, spec, make_tag(RUN_ID, 1, EXPIRY), "k", EXPIRY)
        assert not api.templates
    else:
        p.create(offer, spec, make_tag(RUN_ID, 1, EXPIRY), "k", EXPIRY)
        (template,) = api.templates.values()
        assert template["docker_image"] == image


def test_a_pod_is_rented_with_a_template_of_the_image_the_runs_key_and_its_lease():
    p, api = make()
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    tag = make_tag(RUN_ID, 1, EXPIRY)
    pid = p.create(offer, SPEC, tag, "ssh-ed25519 AAAA gpubox", EXPIRY)
    (t,) = api.templates.values()
    assert t["docker_image"] == "img:1" and t["one_time_template"] and t["is_private"]
    assert t["internal_ports"] == [22] and t["entrypoint"] == "/usr/bin/env"
    assert shlex.split(t["startup_commands"]) == ["bash", "-c", CONTAINER_INIT]
    ((_, path, body, retries, headers),) = rents(api)
    assert path == f"executors/{uid(2)}/rent" and body["pod_name"] == tag
    assert body["user_public_key"] == ["ssh-ed25519 AAAA gpubox"] and body["gpu_count"] == 1
    assert body["skip_add_agent_ssh_key"] is True and body["expected_price_per_gpu_hour"] == 0.30
    assert body["template_id"] in api.templates
    # The backstop the rent carries: the lease in whole hours, from when the pod runs.
    assert body["termination_hours"] == 1
    assert headers == {"Idempotency-Key": tag} and retries == 0  # sent again by create
    assert lm.same_time(api.pods[pid]["removal_scheduled_at"], EXPIRY)


def test_a_rent_whose_answer_was_lost_is_sent_again_and_is_the_same_pod(no_sleep):
    p, api = make()
    api.lose = 1
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    pid = p.create(offer, SPEC, make_tag(RUN_ID, 1, EXPIRY), "k", EXPIRY)
    first, again = rents(api)
    assert first[2] == again[2] and first[4] == again[4]  # the same body, the same key
    assert list(api.pods) == [pid] and len(api.templates) == 1


def test_once_an_answer_was_lost_a_refusal_does_not_show_that_nothing_was_rented(no_sleep):
    p, api = make()
    api.lose = 1
    api.fail["POST executors rent"] = [PASS, err(429, "rate_limited"), err(400, "node_unavailable")]
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    with pytest.raises(prov.CreateUnknown, match="not settled"):
        p.create(offer, SPEC, make_tag(RUN_ID, 1, EXPIRY), "k", EXPIRY)
    assert len(api.pods) == 1 and len(api.templates) == 1  # it holds the template


@pytest.mark.parametrize(
    "answer, outcome",
    [
        (err(400, "node_unavailable"), prov.CreateRefused),
        (err(409, "price_changed"), prov.CreateRefused),
        (err(429, "rate_limited"), prov.CreateRefused),
        (err(409, "idempotency_in_progress"), prov.CreateUnknown),
        (err(409, "idempotency_outcome_unknown"), prov.CreateUnknown),
        (err(400, "own_rent_in_progress"), prov.CreateUnknown),
        (err(500, "internal_error"), prov.CreateUnknown),
        (lm.LiumError(302, "redirect refused"), prov.CreateUnknown),
        (lm.LiumError(0, "timed out"), prov.CreateUnknown),
        (err(408, None), prov.CreateUnknown),  # a timeout is no answer
        (err(401, "unauthorized"), ConfigError),
        (err(402, "account_unfunded"), ConfigError),
        (err(403, "insufficient_balance"), ConfigError),
        (err(400, "image_not_found"), ConfigError),
        ({"success": True}, prov.CreateUnknown),
        ({"success": False, "pod_id": uid(7)}, prov.CreateUnknown),
        ({"success": True, "pod_id": "not-a-pod"}, prov.CreateUnknown),
    ],
)
def test_a_pod_id_only_from_an_explicit_yes(answer, outcome, no_sleep):
    p, api = make()
    api.fail["POST executors rent"] = [answer] * lm.RENT_TRIES
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    with pytest.raises(outcome):
        p.create(offer, SPEC, make_tag(RUN_ID, 1, EXPIRY), "k", EXPIRY)
    if outcome is not prov.CreateUnknown:
        assert api.templates == {}  # nothing was rented from it
    elif not isinstance(answer, dict):
        assert len(api.templates) == 1  # a pod may hold it


def test_a_rent_that_names_another_pod_is_not_taken_and_that_pod_is_not_touched():
    p, api = make()
    api.pods[uid(7)] = {"id": uid(7), "pod_name": "someone-else", "status": "RUNNING",
                        "node": uid(2), "removal_scheduled_at": None, "gets": 0}  # fmt: skip
    api.fail["POST executors rent"] = [{"success": True, "pod_id": uid(7)}]
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    with pytest.raises(prov.CreateUnknown, match="someone-else"):
        p.create(offer, SPEC, make_tag(RUN_ID, 1, EXPIRY), "k", EXPIRY)
    assert api.pods[uid(7)]["removal_scheduled_at"] is None


@pytest.mark.parametrize("lookup", [err(500, "internal_error"), None])
def test_a_rented_pod_not_seen_under_our_name_is_left_alone(lookup, monkeypatch):
    p, api = make()

    def instance(pod_id, **kw):
        if lookup is None:
            return None
        raise lookup

    monkeypatch.setattr(p, "instance", instance)
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    with pytest.raises(prov.CreateUnknown, match="unseen|not listed"):
        p.create(offer, SPEC, make_tag(RUN_ID, 1, EXPIRY), "k", EXPIRY)
    (pod,) = api.pods.values()
    assert pod["removal_scheduled_at"] is None  # nothing done to it: the sweep finds its tag


def test_the_backstop_is_the_lease_rounded_up_to_whole_hours():
    p, api = make()
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    soon = int(time.time()) + 61 * 60
    p.create(offer, SPEC, make_tag(RUN_ID, 1, soon), "k", soon)
    assert rents(api)[0][2]["termination_hours"] == 2


def test_a_removal_time_refused_at_the_rent_leaves_the_backstop():
    p, api = make()
    api.fail["POST pods schedule-removal"] = [err(500, "internal_error")]
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    pid = p.create(offer, SPEC, make_tag(RUN_ID, 1, EXPIRY), "k", EXPIRY)
    assert api.pods[pid]["body"]["termination_hours"] == 1


def test_a_lease_longer_than_lium_keeps_a_pod_is_refused():
    p, api = make()
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    far = int(time.time()) + 721 * 3600
    with pytest.raises(ConfigError, match="720 hours"):
        p.create(offer, SPEC, make_tag(RUN_ID, 1, far), "k", far)
    assert api.templates == {}


def test_a_node_that_failed_in_this_launch_is_not_rented_again():
    p, api = make()
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    with pytest.raises(prov.CreateRefused):
        p.create(offer, SPEC, make_tag(RUN_ID, 1, EXPIRY), "k", EXPIRY, frozenset({uid(2)}))
    assert api.calls[1:] == []


def test_a_template_lium_refuses_stops_the_launch_and_a_lost_one_rents_nothing():
    p, api = make()
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    api.fail["POST templates"] = [err(400, "bad_request")]
    with pytest.raises(ConfigError):
        p.create(offer, SPEC, make_tag(RUN_ID, 1, EXPIRY), "k", EXPIRY)
    api.fail["POST templates"] = [lm.LiumError(0, "timed out")]
    with pytest.raises(prov.CreateRefused):
        p.create(offer, SPEC, make_tag(RUN_ID, 1, EXPIRY), "k", EXPIRY)
    assert rents(api) == []
    with pytest.raises(ConfigError, match="not an image"):
        p.create(offer, L.Spec(image="-x", gpus=(), max_dph_per_gpu=1), "t", "k", EXPIRY)


# ------------------------------------------------------------------ the pods


def test_a_pod_being_deleted_is_gone_and_an_error_never_is():
    p, api = make()
    assert p.instance(uid(1)) is None
    api.pods[uid(1)] = {"id": uid(1), "pod_name": "n", "status": "RUNNING", "gets": 0}
    assert p.instance(uid(1))["label"] == "n"
    api.pods[uid(1)]["status"] = "DELETING"  # billing stops at the delete request
    assert p.instance(uid(1)) is None
    for answer in (err(500, "internal_error"), lm.LiumError(0, "x"), {"id": uid(2)},
                   {"id": uid(1), "pod_name": "n", "status": "WEIRD"}, [],
                   err(404, "not_found"), lm.LiumError(404, "<html>")):  # fmt: skip
        api.fail[f"GET pods {uid(1)}"] = [answer]
        with pytest.raises(lm.LiumError):
            p.instance(uid(1))


def test_the_listing_is_every_pod_or_an_error():
    p, api = make()
    for i in range(3):
        api.pods[uid(i)] = {"id": uid(i), "pod_name": f"n{i}", "status": "RUNNING"}
    api.pods[uid(9)] = {"id": uid(9), "pod_name": "x", "status": "DELETING"}
    assert [r["id"] for r in p.instances()] == [uid(0), uid(1), uid(2)]
    for answer in ([{"id": uid(1), "status": "RUNNING"}],  # no name
                   [{"id": uid(1), "pod_name": "a", "status": "RUNNING"}] * 2,  # twice
                   {"pods": []}, err(500, "internal_error")):  # fmt: skip
        api.fail["GET pods"] = [answer]
        with pytest.raises(lm.LiumError):
            p.instances()
    # Said only to an account with no balance and no pods.
    api.fail["GET pods"] = [err(402, "BALANCE_REQUIRED")]
    assert p.instances() == []
    api.fail["GET pods"] = [err(402, "account_unfunded")]
    with pytest.raises(lm.LiumError):
        p.instances()


def test_deleting_a_pod_that_is_gone_is_not_an_error_and_a_refusal_is():
    p, api = make()
    p.destroy(uid(1))
    for answer in (err(400, "pod_state_conflict"), err(404, "not_found")):
        api.fail[f"DELETE pods {uid(1)}"] = [answer]
        with pytest.raises(lm.LiumError):
            p.destroy(uid(1))


def test_the_account_is_the_user_and_its_workspace():
    p, api = make()
    assert p.account() == f"{uid(999)}/{uid(998)}"
    api.fail["GET users me"] = [{"id": uid(999)}]
    with pytest.raises(lm.LiumError):
        p.account()


def test_a_relabel_moves_liums_removal_time_and_is_believed_once_read_back():
    p, api = make()
    api.pods[uid(1)] = {"id": uid(1), "pod_name": "old", "status": "RUNNING", "node": uid(1),
                        "removal_scheduled_at": None, "gets": 0}  # fmt: skip
    tag = make_tag(RUN_ID, 1, EXPIRY + 600)
    p.relabel(uid(1), tag)
    assert api.pods[uid(1)]["pod_name"] == tag
    assert lm.same_time(api.pods[uid(1)]["removal_scheduled_at"], EXPIRY + 600)
    ops = [(c[0], c[1].split("/")[-1]) for c in api.calls]
    assert ops.index(("POST", "schedule-removal")) < ops.index(("PATCH", uid(1)))
    api.fail["POST pods schedule-removal"] = [{}]  # said yes, did nothing
    with pytest.raises(lm.LiumError, match="not confirmed"):
        p.relabel(uid(1), make_tag(RUN_ID, 1, EXPIRY + 900))


@pytest.fixture
def far_from_utc(monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_liums_times_without_an_offset_are_utc(far_from_utc):
    t = 1795502400  # 2026-11-24T06:40:00Z
    assert lm.same_time("2026-11-24T06:40:00", t) and lm.same_time("2026-11-24T06:40:00.4", t)
    assert lm.same_time("2026-11-24T08:40:00+02:00", t)
    assert not lm.same_time("2026-11-24T06:41:00", t) and not lm.same_time(None, t)
    assert lm._after("2026-11-24T06:40:01", t) and not lm._after("2026-11-24T06:39:59", t)
    # Any number of digits of a second, which Python 3.10's fromisoformat does not take.
    for frac in ("4", "45", "4545", "545999", "123456789"):
        assert lm.same_time(f"2026-11-24T06:40:00.{frac}", t)
    assert lm.same_time("2026-11-24T06:40:00.5Z", t)
    for bad in ("2026-11-24", "2026-11-24T06:40:00 junk", "2026-13-24T06:40:00", 1795502400):
        assert not lm.same_time(bad, t) and not lm._after(bad, 0)


def test_a_pod_is_running_for_us_once_lium_shows_how_root_gets_in_directly():
    p, _ = make()
    row = lm._row({"id": uid(1), "pod_name": "n", "status": "PENDING", "ssh_connect_cmd": "",
                   "create_progress": {"message": "Pulling docker image img:1"}})  # fmt: skip
    assert (p.view(row).state, p.view(row).msg) == ("loading", "Pulling docker image img:1")
    row["actual_status"] = "RUNNING"
    assert p.view(row).state == "loading"  # no address yet
    row["ssh_connect_cmd"] = "ssh root@203.0.113.5 -p 20010"
    assert (p.view(row).state, p.view(row).endpoint) == ("running", ("203.0.113.5", 20010))
    for cmd in ("ssh -J root@gw.example root@198.51.100.1", "ssh ubuntu@203.0.113.5 -p 22",
                "ssh root@203.0.113.5 -p 22 -o ProxyCommand=x"):  # fmt: skip
        row["ssh_connect_cmd"] = cmd
        assert (p.view(row).state, p.view(row).problem) == ("exited", "machine")
    row["create_progress"] = {"message": "Error response from daemon: manifest unknown"}
    for status in ("PENDING", "CREATION_FAILED"):
        row["actual_status"] = status
        assert p.view(row).problem == "image"
    for status in ("FAILED", "BROKEN", "STOPPED", "REBOOT_FAILED"):
        row["actual_status"], row["create_progress"] = status, None
        assert p.view(row).state == "exited"


# ------------------------------------------------------------------ a launch


def launch(tmp_path, api=None, expiry=EXPIRY, **kw):
    p, api = make(api)
    state = State.begin(tmp_path, RUN_ID, expiry, None, {"provider": "lium"})
    policy = L.Policy(**{**FAST.__dict__, **kw})
    return L.Launch(p, SPEC, policy, state, PodProber()), p, api, state


def test_a_launch_rents_a_pod_skips_a_node_rented_since_and_keeps_the_winner(tmp_path):
    run, p, api, state = launch(tmp_path, spare=0)
    api.full.add(uid(2))
    (w,) = run.run({}).winners
    assert api.pods[w.instance_id]["node"] == uid(1)
    (box,) = State.load(tmp_path).winners
    assert box["id"] == w.instance_id and box["host"].startswith("203.0.113.")


def test_a_pods_removal_time_is_set_again_once_it_runs_before_it_is_admitted(tmp_path):
    soon = int(time.time()) + 1800  # half an hour: the backstop is a whole one
    run, p, api, state = launch(tmp_path, spare=0, expiry=soon)
    (w,) = run.run({}).winners
    # Lium replaced it with the backstop when the pod started; the launcher set it back.
    assert lm.same_time(api.pods[w.instance_id]["removal_scheduled_at"], soon)


def test_a_pod_whose_removal_time_cannot_be_set_once_it_runs_is_not_admitted(tmp_path):
    run, p, api, state = launch(tmp_path, spare=0)
    api.stuck.add(uid(2))
    (w,) = run.run({}).winners
    assert api.pods[w.instance_id]["node"] == uid(1)
    (lost,) = [x for x in api.pods.values() if x["node"] == uid(2)]
    assert lost["status"] == "DELETING"


def test_the_advice_after_a_failed_teardown_says_how_late_liums_lease_may_end_a_pod(
    tmp_path, capsys
):
    run, p, api, state = launch(tmp_path, spare=0)
    (w,) = run.run({}).winners
    capsys.readouterr()
    L.explain_leftovers(p, state, [w.instance_id])
    out = capsys.readouterr().out
    assert (
        "lium deletes each box when its lease ends" in out
        and "up to 60 min after it started running" in out
    )


def test_an_interruptible_pod_closed_by_its_provider_is_replaced_and_not_blamed(tmp_path):
    api = FakeApi([node(5, price=0.20, is_spot=True), node(1, price=0.40)])
    api.closing.add(uid(5))
    p, _ = make(api)
    state = State.begin(tmp_path, RUN_ID, EXPIRY, None, {"provider": "lium"})
    spot = L.Spec(image="img:1", gpus=("RTX 4090",), max_dph_per_gpu=1.0, interruptible=True)
    policy = L.Policy(**{**FAST.__dict__, "spare": 0})
    result = L.Launch(p, spot, policy, state, PodProber()).run({})
    (w,) = result.winners
    assert api.pods[w.instance_id]["node"] == uid(1)
    lost = result.attempts[0]
    assert lost.reason is None and "closed by the node's provider" in lost.detail
    assert [x["status"] for x in api.pods.values() if x["node"] == uid(5)] == ["DELETING"]


@pytest.mark.parametrize("closed", ["BROKEN", None])  # None: gone from the listing
def test_a_box_lost_to_its_provider_closing_it_says_it_was_most_likely_interrupted(
    tmp_path, monkeypatch, closed
):
    from gpubox import api as gapi

    fake = FakeApi()
    if closed:
        fake.pods[uid(1)] = {"id": uid(1), "pod_name": make_tag(RUN_ID, 1, EXPIRY),
                             "status": closed, "node": uid(5), "gets": 0}  # fmt: skip
    monkeypatch.setenv("LIUM_API_KEY", "k")
    monkeypatch.setattr(lm, "Client", lambda key: fake)
    state = State.begin(tmp_path, RUN_ID, EXPIRY, None,
                        {"provider": "lium", "options": {}, "interruptible": True})  # fmt: skip
    state.publish([{"id": uid(1), "attempt": 1, "host": "203.0.113.9", "port": 20001}])
    (box,) = gapi.attach(state_dir=tmp_path).boxes
    lost = box._lost()
    assert "most likely interrupted" in str(lost) and (closed or "gone") in str(lost)


def test_down_deletes_by_id_and_by_tag(tmp_path):
    run, p, api, state = launch(tmp_path)
    run.run({})
    offer = p.candidates(SPEC, {}, L.Policy())[0][0]
    stray = p.create(offer, SPEC, make_tag(RUN_ID, 9, EXPIRY), "k", EXPIRY)
    other = p.create(offer, SPEC, make_tag("dev.other.0123456789ab", 1, EXPIRY), "k", EXPIRY)
    assert L.down(p, state, FAST) == []
    assert api.pods[stray]["status"] == "DELETING" and api.pods[other]["status"] != "DELETING"


def test_renew_moves_liums_removal_time_and_touches_nothing_on_the_box(tmp_path):
    run, p, api, state = launch(tmp_path, spare=0)
    run.run({})
    later = EXPIRY + 7200
    run.prober.run = lambda *a, **k: 255  # the box cannot be reached: no matter, here
    L.renew(p, state, run.prober, later)
    assert run.prober.ran == []
    (pod,) = api.pods.values()
    assert parse_tag(pod["pod_name"]).expiry == later
    assert lm.same_time(pod["removal_scheduled_at"], later)


# ------------------------------------------------------------------ the command line


def test_lium_needs_an_image_and_a_price_and_refuses_what_it_cannot_do(tmp_path, capsys):
    base = ["up", "--provider", "lium", "--namespace", "dev", "--name", "p",
            "--state-dir", str(tmp_path)]  # fmt: skip
    assert cli.main([*base, "--max-dph-per-gpu", "1"]) == cli.EXIT_CONFIG
    assert "lium needs --image" in capsys.readouterr().out
    for extra in (["--registry-user", "u"], ["--runpod-cloud", "secure"]):
        argv = [*base, "--image", "i", "--max-dph-per-gpu", "1", *extra]
        assert cli.main(argv) == cli.EXIT_CONFIG
        assert "not on lium" in (out := capsys.readouterr().out) or "not for lium" in out


def test_lium_search_lists_the_nodes_up_would_try_for_the_lease(tmp_path, capsys, monkeypatch):
    later = lm.rfc3339(int(time.time()) + 6 * 3600)
    api = FakeApi([*NODES, node(30, price=0.25, removal_at=later)])
    monkeypatch.setenv("LIUM_API_KEY", "k")
    monkeypatch.setattr(lm, "Client", lambda key: api)
    argv = ["search", "--provider", "lium", "--gpu", "RTX 4090", "--max-dph-per-gpu", "1",
            "--state-dir", str(tmp_path)]  # fmt: skip
    assert cli.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "3 offer(s)" and uid(30) in lines[1] and uid(2) in lines[2]
    assert cli.main([*argv, "--ttl-min", str(8 * 60)]) == 0  # node 30 leaves before then
    assert capsys.readouterr().out.splitlines()[0] == "2 offer(s)"


def test_the_key_goes_in_its_header_and_an_error_says_its_code():
    import http.server
    import threading

    body = '{"success": false, "error": {"code": "node_unavailable", "message": "Node is gone."}}'
    seen = []

    class Refuse(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append({k.lower(): v for k, v in self.headers.items()})
            self.rfile.read(int(self.headers["Content-Length"]))  # else the close resets it
            self.send_response(400)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Refuse)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = lm.Client("secret", base=f"http://127.0.0.1:{server.server_port}")
        with pytest.raises(lm.LiumError) as exc:
            client.call("POST", "executors/x/rent", body={}, headers={"Idempotency-Key": "t"})
    finally:
        server.shutdown()
    assert (exc.value.status, exc.value.code) == (400, "node_unavailable")
    assert seen[0]["x-api-key"] == "secret" and seen[0]["idempotency-key"] == "t"
    assert httpapi.error_code(body) == "node_unavailable"
    assert httpapi.describe_error(body) == "Node is gone.: node_unavailable"
    assert httpapi.error_code('{"code": "x"}') == "x" and httpapi.error_code("<html>") is None
