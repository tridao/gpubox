"""Vast.ai: the HTTP client and everything that is specific to that provider.

Standard library only. The official `vastai` SDK was considered and not used:
its high-level calls do not send the payloads below, and it retries the create
request (see the design notes). Read its source when the API changes.
"""

from __future__ import annotations

import http.client
import json
import math
import re
import shlex
import time
import urllib.error
import urllib.parse
import urllib.request

from .. import gpus
from .. import policy as pol
from ..onbox import set_expiry_command
from . import base as prov
from . import container
from .container import classify_status

API_BASE = "https://console.vast.ai/api"
MAX_PAGES = 400  # 10,000 instances; a listing longer than this is a loop
# Vast's names for its GPUs (`gpu_name`, seen 2026-11), which its search takes only as
# they are written: a model asked for is searched as the ones of these it matches
# (gpus.py), and as written, in case it is a name of Vast's that is not here yet.
GPU_NAMES = (
    "A10", "A100 PCIE", "A100 SXM4", "A100X", "A16", "A40", "A800 PCIE", "B200", "B300",
    "GB10", "GB200", "GB300", "GH200", "GTX 1060", "GTX 1070", "GTX 1080", "GTX 1080 Ti",
    "GTX 1660", "GTX 1660 S", "GTX 1660 Ti", "GTX TITAN X", "H100 NVL", "H100 PCIE",
    "H100 SXM", "H200", "H200 NVL", "L4", "L40", "L40S", "Q RTX 4000", "Q RTX 5000",
    "Q RTX 6000", "Q RTX 8000", "RTX 2000Ada", "RTX 2060", "RTX 2060S", "RTX 2070",
    "RTX 2070S", "RTX 2080", "RTX 2080 Ti", "RTX 3050", "RTX 3060", "RTX 3060 Ti",
    "RTX 3060 laptop", "RTX 3070", "RTX 3070 Ti", "RTX 3070 laptop", "RTX 3080",
    "RTX 3080 Ti", "RTX 3090", "RTX 3090 Ti", "RTX 4000Ada", "RTX 4060", "RTX 4060 Ti",
    "RTX 4060 laptop", "RTX 4070", "RTX 4070 Ti", "RTX 4070 laptop", "RTX 4070S",
    "RTX 4070S Ti", "RTX 4080", "RTX 4080S", "RTX 4090", "RTX 4090D", "RTX 4500Ada",
    "RTX 5000Ada", "RTX 5060", "RTX 5060 Ti", "RTX 5070", "RTX 5070 Ti", "RTX 5080",
    "RTX 5090", "RTX 5090D", "RTX 5880Ada", "RTX 6000Ada", "RTX 6000D", "RTX A2000",
    "RTX A4000", "RTX A4500", "RTX A5000", "RTX A6000", "RTX PRO 4000", "RTX PRO 4500",
    "RTX PRO 5000", "RTX PRO 6000 Max-Q", "RTX PRO 6000 S", "RTX PRO 6000 WS",
    "Tesla P100", "Tesla P40", "Tesla T4", "Tesla V100", "Tesla V100S", "Titan RTX",
)  # fmt: skip


def search_names(asked) -> list[str]:
    """Vast's names to search for these models: those that match each, and each as it is
    written."""
    out = []
    for model in asked:
        for name in [*(n for n in GPU_NAMES if gpus.matches(model, n)), model]:
            if name not in out:
                out.append(name)
    return out


def _gpu_gb(o: dict) -> float | None:
    ram = o.get("gpu_ram")  # MB
    return ram / 1024 if type(ram) in (int, float) and ram > 0 else None


class VastError(prov.ProviderError):
    pass


class CreateRefused(VastError, prov.CreateRefused):
    """The provider answered and did not rent a box (stale offer, bad request)."""


class CreateThrottled(CreateRefused, prov.CreateThrottled):
    """Vast explicitly refused this create at its rate limit."""


class CreateUnknown(VastError, prov.CreateUnknown):
    """No usable answer: a box may or may not exist."""


def create_error_code(exc) -> str | None:
    """Only recognized create errors are safe to report. Messages can echo credentials."""
    try:
        body = exc.read(8193)
        if len(body) > 8192:
            return None
        text = body.decode().strip()
        if exc.code == 429:
            # Vast documents both a plain-text throttle and a JSON detail or msg.
            if text.startswith("{"):
                data = json.loads(text)
                if data.get("success", False) is not False or "new_contract" in data:
                    return None
                text = data.get("detail", data.get("msg", data.get("message")))
            if isinstance(text, str) and re.fullmatch(
                r"API requests too frequent(?::? endpoint threshold=[0-9]+(?:\.[0-9]+)?)?", text
            ):
                return "rate_limited"
            return None
        data = json.loads(text)
    except (ValueError, OSError, http.client.HTTPException, RecursionError):
        return None
    code = data.get("error") if isinstance(data, dict) else None
    if code in (
        "spend_limit_reached",
        "no_such_ask",
        "invalid_args",
        "invalid_price",
        "no_ssh_key_for_vm",
    ):
        return code
    return None


class Vast:
    def __init__(self, key: str, base: str = API_BASE, timeout: float = 20):
        self.key, self.base, self.timeout = key, base, timeout

    def _call(self, method, path, *, body=None, query=None, retries=2, timeout=None):
        """The parsed JSON answer, of whatever shape. Callers validate it.

        `timeout` is for one request. A caller with a deadline passes what it
        has left and `retries=0`, and does its own retrying.
        """
        timeout = self.timeout if timeout is None else max(0.5, min(self.timeout, timeout))
        url = self.base + path
        if query:
            url += "?" + urllib.parse.urlencode(
                {k: v if isinstance(v, str) else json.dumps(v) for k, v in query.items()}
            )
        headers = {
            "Authorization": f"Bearer {self.key}",
            "Accept": "application/json",
            "User-Agent": "gpubox",
        }
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        for attempt in range(retries + 1):
            req = urllib.request.Request(url, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read() or b"{}")
            except urllib.error.HTTPError as exc:
                code = None
                if method == "PUT" and path.startswith("/v0/asks/") and 400 <= exc.code < 500:
                    code = create_error_code(exc)
                exc.close()
                if (exc.code == 429 or exc.code >= 500) and attempt < retries:
                    time.sleep(2**attempt)
                    continue
                suffix = f" ({code})" if code else ""
                error = VastError(exc.code, f"{method} {path}: HTTP {exc.code}{suffix}")
                error.code = code
                raise error from None
            except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
                # Includes a body cut short or one that is not JSON.
                if attempt < retries:
                    time.sleep(2**attempt)
                    continue
                raise VastError(0, f"{method} {path}: {type(exc).__name__}") from None
        raise AssertionError("unreachable")

    def offers(self, query: dict) -> list[dict]:
        data = self._call("POST", "/v0/bundles/", body=query)
        offers = data.get("offers") if isinstance(data, dict) else None
        if not isinstance(offers, list):
            raise VastError(200, "unexpected answer to the offer search")
        # An offer we cannot identify or price is simply not a candidate.
        return [
            o
            for o in offers
            if isinstance(o, dict)
            and type(o.get("id")) is int
            and o["id"] > 0
            and type(o.get("machine_id")) is int
            and o["machine_id"] > 0
            and type(o.get("dph_total")) in (int, float)
            and 0 < o["dph_total"] < float("inf")
        ]

    def create(self, offer_id: int, payload: dict) -> int:
        """Rent a box. Sent exactly once: a retry could rent a second one.

        A documented throttle is CreateThrottled, a refusal the launcher can
        wait out. A 408 or an unrecognized 429 is CreateUnknown, as is a lost,
        malformed or 5xx reply: a billable box may exist. Other 4xx replies
        and explicit negative answers are refusals. Only a yes with an ID wins.
        """
        try:
            data = self._call("PUT", f"/v0/asks/{offer_id}/", body=payload, retries=0)
        except VastError as exc:
            if exc.status == 429 and exc.code == "rate_limited":
                raise CreateThrottled(exc.status, str(exc)) from None
            refused = 400 <= exc.status < 500 and exc.status not in (408, 429)
            raise (CreateRefused if refused else CreateUnknown)(exc.status, str(exc)) from None
        if isinstance(data, dict):
            if data.get("success") is False:
                raise CreateRefused(200, f"create on offer {offer_id} refused")
            contract = data.get("new_contract")
            if data.get("success") is True and type(contract) is int and contract > 0:
                return contract
        raise CreateUnknown(200, f"create on offer {offer_id}: unusable answer")

    def account(self) -> str:
        """The id of the account this key belongs to."""
        data = self._call("GET", "/v0/users/current/")  # no `owner`: the API refuses it here
        if (
            isinstance(data, dict)
            and data.get("success", True) is True
            and type(data.get("id")) is int
            and data["id"] > 0
        ):
            return str(data["id"])
        raise VastError(200, "unexpected answer to the account lookup")

    def ssh_keys(self) -> list[dict]:
        """Return the account listing intact. A team can report an empty list,
        which is different from an unreadable listing or a deleted key."""
        rows = self._call("GET", "/v0/ssh/")
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise VastError(200, "unexpected answer to the SSH key listing")
        return rows

    def instance(self, instance_id: int, **call) -> dict | None:
        """The instance, or None only when the provider says it does not exist.

        Absence is a 404 or an explicit `"instances": null`. Any other answer
        that is not an instance row is an error, never evidence of absence:
        callers use None to confirm a delete and free a slot.
        """
        try:
            data = self._call("GET", f"/v0/instances/{instance_id}/", query={"owner": "me"}, **call)
        except VastError as exc:
            if exc.status == 404:
                return None
            raise
        # The real answers are {"instances": null} and {"instances": {...}}; a
        # `success` field, if there is one, must say true.
        if isinstance(data, dict) and "instances" in data and data.get("success", True) is True:
            row = data["instances"]
            if row is None:
                return None
            if isinstance(row, dict) and type(row.get("id")) is int and row["id"] == instance_id:
                return row
        raise VastError(200, f"unexpected answer for instance {instance_id}")

    def instances(self, **call) -> list[dict]:
        """Every instance of the account, or an error: never a partial list.

        Callers conclude "no box carries this tag" from this, so a page or a
        row that cannot be read fails the whole listing. So does a row
        without a `label` field (null or empty means untagged; absent means
        we were not told), an id that appears twice, and a row count that
        differs from a `total_instances` that any page states.

        A `timeout` given here is for the whole listing, all pages together.
        """
        rows, query = [], {"select_filters": {}, "order_by": [{"col": "id", "dir": "asc"}]}
        query["limit"] = 25
        seen_tokens, seen_ids, totals = set(), set(), set()
        deadline = time.monotonic() + call["timeout"] if "timeout" in call else None
        for _ in range(MAX_PAGES):
            if deadline is not None:
                call["timeout"] = deadline - time.monotonic()
                if call["timeout"] <= 0:
                    raise VastError(0, "instance listing did not finish in time")
            data = self._call("GET", "/v1/instances/", query=query, **call)
            page = data.get("instances") if isinstance(data, dict) else None
            if not isinstance(page, list) or data.get("success", True) is not True:
                raise VastError(200, "unexpected answer to the instance listing")
            for row in page:
                if not isinstance(row, dict) or type(row.get("id")) is not int or row["id"] <= 0:
                    raise VastError(200, "unreadable row in the instance listing")
                label = row.get("label", ...)
                if label is ... or not (label is None or isinstance(label, str)):
                    raise VastError(200, f"instance {row['id']} is listed without a usable label")
                if row["id"] in seen_ids:
                    raise VastError(200, f"instance {row['id']} is listed twice")
                seen_ids.add(row["id"])
            rows.extend(page)
            if data.get("total_instances") is not None:
                totals.add(repr(data["total_instances"]))
            if "next_token" not in data:
                # The last page says `"next_token": null`. A page without the
                # field has not told us whether more follow.
                raise VastError(200, "instance listing page has no next_token")
            token = data["next_token"]
            if token is None:
                if totals - {repr(len(rows))}:
                    raise VastError(
                        200, f"instance listing has {len(rows)} rows but states a different total"
                    )
                return rows
            if not isinstance(token, str) or not token or token in seen_tokens:
                raise VastError(200, "instance listing does not advance")
            seen_tokens.add(token)
            query["after_token"] = token
        raise VastError(200, f"instance listing has more than {MAX_PAGES} pages")

    def relabel(self, instance_id: int, label: str) -> None:
        """Set an instance's label. Raises unless the provider says it did."""
        data = self._call("PUT", f"/v0/instances/{instance_id}/", body={"label": label})
        if not isinstance(data, dict) or data.get("success") is not True:
            raise VastError(200, f"relabel of instance {instance_id} refused")

    def destroy(self, instance_id: int, **call) -> None:
        """Ask for destruction. An instance that is already gone is not an error."""
        try:
            data = self._call("DELETE", f"/v0/instances/{instance_id}/", body={}, **call)
        except VastError as exc:
            if exc.status != 404:
                raise
            return
        if not isinstance(data, dict) or data.get("success", True) is not True:
            raise VastError(200, f"destroy of instance {instance_id} refused")


def offer_query(spec) -> dict:
    n = spec.num_gpus
    return {
        "gpu_name": {"in": search_names(spec.gpus)},
        "num_gpus": {"eq": n},
        "cuda_max_good": {"gte": spec.min_cuda},
        "reliability": {"gte": spec.min_reliability},
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "duration": {"gte": spec.ttl_min * 60},
        "direct_port_count": {"gte": 1},
        "inet_down": {"gte": spec.min_inet_down_mbps},
        # By default, cores for a compile pool on top of one worker per GPU.
        "cpu_cores_effective": {"gte": max(16, 8 * n) if spec.min_cpus is None else spec.min_cpus},
        "cpu_ram": {"gte": (32 * n if spec.min_ram_gb is None else spec.min_ram_gb) * 1024},
        "dph_total": {"lte": spec.max_dph_per_gpu * n},
        "disk_space": {"gte": spec.disk_gb},
        # Price the offer with the disk we will actually allocate.
        "allocated_storage": spec.disk_gb,
        "type": "bid" if spec.interruptible else "on-demand",
        "order": [["dph_total", "asc"]],
        "limit": 200,
    }


# Vast gives every container CONTAINER_API_KEY, a key confined to that one
# instance, which is enough for a box to destroy itself.
SELF_DESTROY = (
    "import os, urllib.request as u; u.urlopen(u.Request("
    "'https://console.vast.ai/api/v0/instances/' + os.environ['CONTAINER_ID'] + '/', "
    "method='DELETE', data=b'{}', headers={'Content-Type': 'application/json', "
    "'Authorization': 'Bearer ' + os.environ['CONTAINER_API_KEY']}), timeout=30)"
)


DESTROY = f"python3 -c {shlex.quote(SELF_DESTROY)}"


def bootstrap_script(pubkey: str, expiry: int) -> str:
    """Vast's box: the container's start-up command (container.py), deleting itself with
    the container's own key."""
    return container.bootstrap_script(pubkey, expiry, DESTROY)


def bootstrap_command(pubkey: str, expiry: int) -> str:
    """The bootstrap as one shell command line, for a person to read or run."""
    return container.bootstrap_command(pubkey, expiry, DESTROY)


def registry_of(image: str) -> str:
    """The registry an image reference names, as docker reads it: the first path component
    if it looks like a host (has a dot or a port, or is localhost), else Docker Hub."""
    first, slash, _ = image.partition("/")
    if slash and ("." in first or ":" in first or first == "localhost"):
        return first
    return "docker.io"


def create_payload(
    spec, label: str, pubkey: str, expiry: int, *, offer: dict | None = None
) -> dict:
    offer = offer or {}
    payload = {
        "image": pull_image(spec, offer),
        "disk": spec.disk_gb,
        "label": label,
        "target_state": "running",
        "runtype": "args",
        "env": {"-p 22:22": "1"},
        # In the args launch mode, `onstart` replaces the image's ENTRYPOINT (as
        # `vastai create instance --entrypoint` sends it) and `args` are its arguments.
        "onstart": "bash",
        "args": ["-c", bootstrap_script(pubkey, expiry)],
    }
    if spec.interruptible:
        bid = offer.get("_bid")
        if bid is None:
            raise ValueError("an interruptible box needs a bid")
        payload["price"] = bid  # $/hr for the machine, the disk not included
    if spec.registry_user is not None:
        # Vast's form: `docker login` arguments, in one string.
        login = f"-u {spec.registry_user} -p {spec.registry_token} {registry_of(spec.image)}"
        payload["image_login"] = login
    return payload


def country_of(offer: dict) -> str | None:
    """The country code an offer's location ends in ("Anhui, CN" -> "CN"), if it has one."""
    geo = offer.get("geolocation")
    if not isinstance(geo, str):
        return None
    code = geo.rsplit(",", 1)[-1].strip().upper()
    return code if len(code) == 2 and code.isalpha() else None


def pull_image(spec, offer: dict) -> str:
    """Use Google's public Docker Hub cache on mainland hosts, never for a login."""
    image = spec.image
    if country_of(offer) != "CN" or spec.registry_user is not None:
        return image
    registry = registry_of(image)
    if registry not in ("docker.io", "index.docker.io", "registry-1.docker.io"):
        return image
    path = image.removeprefix(registry + "/")
    if "/" not in path:  # official images, e.g. python:3.12-slim
        path = "library/" + path
    return "mirror.gcr.io/" + path


def in_allowed_country(offers: list[dict], excluded) -> list[dict]:
    """Offers not located in an excluded country. An offer without a location is kept."""
    excluded = {c.upper() for c in excluded}
    return [o for o in offers if country_of(o) not in excluded]


def endpoint_of(instance: dict) -> tuple[str, int] | None:
    """Where the box's sshd is, or None if the row does not say so in a form we can use.
    A row we cannot read is one box's problem, never an error for the whole launch."""
    try:
        ip = str(instance["public_ipaddr"]).strip()
        port = int(instance["ports"]["22/tcp"][0]["HostPort"])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    usable = ip and not ip.startswith("-") and not any(c.isspace() for c in ip)
    return (ip, port) if usable and 0 < port < 65536 else None


def priced_bids(vast, spec, found: list[dict]) -> list[dict]:
    """Interruptible offers, each with what we would bid (`_bid`, at least the minimum,
    rounded up) and what that costs an hour with the disk (`dph_total`; the disk's price
    is what the offer's total says beyond its minimum bid). An offer that cannot be priced
    so is left out, and so is any machine this account already has an instance on: two
    bids of ours on one machine outbid each other. A listing row that does not say its
    machine fails the launch rather than let such a bid through."""
    ours = set()
    for r in vast.instances():
        if type(r.get("machine_id")) is not int:
            raise VastError(200, f"instance {r.get('id')} is listed without its machine")
        ours.add(r["machine_id"])
    priced = []
    for o in found:
        min_bid, total = o.get("min_bid"), o["dph_total"]
        if type(min_bid) not in (int, float) or not 0 < min_bid <= total < 1e4:
            continue
        if o["machine_id"] in ours:
            continue
        bid = max(min_bid, math.ceil(min_bid * spec.bid_markup * 1e4) / 1e4)
        priced.append({**o, "_bid": bid, "dph_total": bid + (total - min_bid)})
    return priced


def candidates(vast, spec, blocked: dict[int, dict], want: int, *, vm_only=False):
    """(offers to try, in order; the offers within the price cap; those also in an allowed
    country). All must cover the lease. What `up` rents from and `search` shows."""
    min_end = int(time.time()) + spec.ttl_min * 60
    # The search may return an offer that cannot cover the lease. Vast sets the
    # contract's end date from the offer, independent of our cleanup timer.
    query = offer_query(spec)
    if vm_only:
        query["vms_enabled"] = {"eq": True}
    found = [
        o
        for o in vast.offers(query)
        if type(end := o.get("end_date")) in (int, float)
        and min_end <= end < math.inf
        and (not vm_only or o.get("vms_enabled") is True)
        # The search took names; the model (its form, its memory) is checked here.
        and any(gpus.matches(m, o.get("gpu_name"), memory_gb=_gpu_gb(o)) for m in spec.gpus)
    ]
    if spec.interruptible:
        found = priced_bids(vast, spec, found)
    # The search is asked for the price cap and the order; neither is taken
    # on trust, since what comes back is what gets rented.
    cap = spec.max_dph_per_gpu * spec.num_gpus + 1e-9
    found = sorted((o for o in found if o["dph_total"] <= cap), key=lambda o: o["dph_total"])
    allowed = in_allowed_country(found, spec.exclude_countries or ())
    return pol.select_offers(allowed, blocked, want), found, allowed


class VastProvider:
    """The launcher's view of Vast (provider.py): the HTTP client above, plus how offers
    are chosen and how a row is read."""

    name = "vast"
    vm_only = False
    noun = "instance"
    credential = "VASTAI_API_KEY"
    access = "ssh"
    spawn = "setsid"
    # A box runs an sshd that gpubox starts with the run's key: one that refuses the key
    # shows that the image did not run our start-up command.
    own_sshd = True
    self_destroy = True  # with the container's own key (bootstrap_script)
    lease = "box"
    observes_machines = True
    creates_per_poll = 1
    default_spare = 1
    renewable = True  # its lease can be moved (relabel)
    requires = frozenset({"image", "price_cap"})
    features = frozenset(
        {"image", "price_cap", "interruptible", "registry_login", "exclude_country", "ssh_config"}
    )
    searchable = True
    lease_slack = 0  # its lease ends a box at the tag's expiry
    searches_lease = True  # an offer's contract must outlast the lease

    def __init__(self, client):
        self.client = client
        self._mirrored: set[int] = set()

    @classmethod
    def from_options(cls, options: dict, key: str) -> VastProvider:
        return cls(Vast(key))

    def options(self) -> dict:
        return {}

    def candidates(self, spec, blocked: dict, policy) -> tuple[list[dict], str]:
        if not spec.gpus:
            raise ValueError("a Vast search needs at least one GPU model")
        offers, found, allowed = candidates(
            self.client, spec, blocked, policy.max_live, vm_only=self.vm_only
        )
        # A host's machines share its network, its disks and its operator.
        offers = [{**o, "failure_domain": o.get("host_id")} for o in offers]
        note = (
            f"{len(offers)} candidate host(s) for {spec.gpu_text} with at least "
            f"{spec.ttl_min} min of Vast lifetime "
            f"({len(blocked)} machine(s) blocked, {len(found) - len(allowed)} offer(s) in "
            "excluded countries)"
        )
        return offers, note

    def create(self, offer: dict, spec, label: str, pubkey: str, expiry: int, avoid=()) -> int:
        # `avoid` is for providers that choose the machine themselves; here the offer is one.
        payload = create_payload(spec, label, pubkey, expiry, offer=offer)
        iid = self.client.create(offer["id"], payload)
        if payload["image"] != spec.image:
            self._mirrored.add(iid)
        return iid

    def view(self, row: dict) -> prov.View:
        status = str(row.get("actual_status") or "none")
        msg = str(row.get("status_msg") or "")
        state = {"running": "running", "exited": "exited"}.get(status, "loading")
        endpoint = endpoint_of(row) if state == "running" else None
        problem = classify_status(msg)
        # A cache miss or a datacenter that forbids external registries says
        # nothing about whether the original image can be pulled elsewhere.
        if (problem == "image" and row.get("id") in self._mirrored) or "外部镜像源未获授权" in msg:
            problem = "pull"
        return prov.View(state, status, msg, problem, endpoint)

    def instance(self, instance_id: int, **call):
        return self.client.instance(instance_id, **call)

    def instances(self, **call):
        return self.client.instances(**call)

    def destroy(self, instance_id: int, **call) -> None:
        self.client.destroy(instance_id, **call)

    def relabel(self, instance_id: int, label: str) -> None:
        self.client.relabel(instance_id, label)

    def account(self) -> str:
        return self.client.account()

    def admit(self, instance_id, label: str) -> None:
        """Nothing to do before a box is handed over: its lease came with its create."""

    def expiry_command(self, expiry: int) -> str:
        return set_expiry_command(expiry)

    def manual_hint(self, run_id: str, ids) -> str:
        return "Or destroy them at https://cloud.vast.ai/instances/ (their labels start with the run id)"

    def describe(self, a) -> str:
        mirror = ", via mirror.gcr.io" if a.instance_id in self._mirrored else ""
        return f"${a.dph:.2f}/hr, host {a.host_id}, {a.geo}{mirror}"
