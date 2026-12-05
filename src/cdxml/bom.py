"""CycloneDX 1.6 ML-BOM: components, datasets, model cards and policy."""

from __future__ import annotations

import re

ERROR = "invalid ml bom"
STAGES = ("parse", "link", "classify", "policy", "report")
BOM_FORMAT = "CycloneDX"
SPEC_VERSION = "1.6"
COMPONENT_TYPES = ("machine-learning-model", "dataset", "library")
MODEL = "machine-learning-model"
DATASET = "dataset"
LIBRARY = "library"
MODEL_LICENSES = ("Apache-2.0", "MIT")
DATASET_LICENSES = ("CC-BY-4.0", "CDLA-Permissive-2.0", "MIT", "Apache-2.0")
METRICS = ("accuracy", "recall")
HASH_ALG = "SHA-256"
POLICIES = ("strict", "relaxed")
DEFAULT_POLICY = "strict"
MAX_COMPONENTS = 12
MAX_DEPENDENCIES = 12
MAX_DATASETS = 4
MAX_NAME = 64
MAX_REF = 64
REF_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{2,63}")
SHA_PATTERN = re.compile(r"[0-9a-f]{64}")
SERIAL_PATTERN = re.compile(
    r"urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)


def _text(value, limit):
    if not isinstance(value, str) or not value.isascii():
        raise ValueError(ERROR)
    if not 1 <= len(value) <= limit:
        raise ValueError(ERROR)
    return value


def _reject(stage, reason):
    return {
        "state": "rejected",
        "stage": stage,
        "reason": reason,
        "stages": list(STAGES[: STAGES.index(stage) + 1]),
        "components": [],
        "models": [],
        "denied": [],
    }


def profile(policy=DEFAULT_POLICY):
    """Report the component budget and license vocabulary."""
    if policy not in POLICIES:
        raise ValueError(ERROR)
    return {
        "policy": policy,
        "bomFormat": BOM_FORMAT,
        "specVersion": SPEC_VERSION,
        "component_types": list(COMPONENT_TYPES),
        "model_licenses": list(MODEL_LICENSES),
        "dataset_licenses": list(DATASET_LICENSES),
        "max_components": MAX_COMPONENTS,
        "stages": list(STAGES),
    }


def bom_ref(value):
    """Check one component reference against the local identifier form."""
    if not isinstance(value, str) or not REF_PATTERN.fullmatch(value):
        raise ValueError(ERROR)
    return value


def sha256(value):
    """Check one lowercase SHA-256 content hash."""
    if not isinstance(value, str) or not SHA_PATTERN.fullmatch(value):
        raise ValueError(ERROR)
    return value


def parse_bom(document):
    """Read components and dependency entries without resolving references."""
    if not isinstance(document, dict):
        raise ValueError(ERROR)
    if set(document) != {
        "bomFormat",
        "specVersion",
        "serialNumber",
        "version",
        "components",
        "dependencies",
    }:
        raise ValueError(ERROR)
    if document["bomFormat"] != BOM_FORMAT or document["specVersion"] != SPEC_VERSION:
        raise ValueError(ERROR)
    if not isinstance(document["serialNumber"], str) or not SERIAL_PATTERN.fullmatch(
        document["serialNumber"]
    ):
        raise ValueError(ERROR)
    if not isinstance(document["version"], int) or isinstance(document["version"], bool):
        raise ValueError(ERROR)
    if document["version"] < 1:
        raise ValueError(ERROR)
    components = document["components"]
    dependencies = document["dependencies"]
    if not isinstance(components, list) or not 1 <= len(components) <= MAX_COMPONENTS:
        raise ValueError(ERROR)
    if not isinstance(dependencies, list) or len(dependencies) > MAX_DEPENDENCIES:
        raise ValueError(ERROR)
    parsed = []
    refs = set()
    for item in components:
        if not isinstance(item, dict):
            raise ValueError(ERROR)
        allowed = {"bom-ref", "type", "name", "version", "hashes"}
        if not allowed <= set(item) <= allowed | {"modelCard", "licenses"}:
            raise ValueError(ERROR)
        ident = bom_ref(item["bom-ref"])
        if ident in refs:
            raise ValueError(ERROR)
        refs.add(ident)
        if item["type"] not in COMPONENT_TYPES:
            raise ValueError(ERROR)
        hashes = item["hashes"]
        if not isinstance(hashes, list) or not 1 <= len(hashes) <= 2:
            raise ValueError(ERROR)
        checked = []
        for entry in hashes:
            if not isinstance(entry, dict) or set(entry) != {"alg", "content"}:
                raise ValueError(ERROR)
            if entry["alg"] != HASH_ALG:
                raise ValueError(ERROR)
            checked.append({"alg": HASH_ALG, "content": sha256(entry["content"])})
        record = {
            "bom-ref": ident,
            "type": item["type"],
            "name": _text(item["name"], MAX_NAME),
            "version": _text(item["version"], MAX_NAME),
            "hashes": checked,
        }
        if "modelCard" in item:
            card = item["modelCard"]
            if not isinstance(card, dict) or set(card) != {"datasets", "metrics"}:
                raise ValueError(ERROR)
            card_datasets = card["datasets"]
            metrics = card["metrics"]
            if not isinstance(card_datasets, list) or not 1 <= len(card_datasets) <= MAX_DATASETS:
                raise ValueError(ERROR)
            if not isinstance(metrics, list) or not 1 <= len(metrics) <= MAX_DATASETS:
                raise ValueError(ERROR)
            parsed_metrics = []
            for metric in metrics:
                if not isinstance(metric, dict) or set(metric) != {"type", "value"}:
                    raise ValueError(ERROR)
                if metric["type"] not in METRICS:
                    raise ValueError(ERROR)
                value = metric["value"]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(ERROR)
                parsed_metrics.append({"type": metric["type"], "value": value})
            record["modelCard"] = {
                "datasets": sorted({bom_ref(ref) for ref in card_datasets}),
                "metrics": sorted(parsed_metrics, key=lambda entry: entry["type"]),
            }
        if "licenses" in item:
            licences = item["licenses"]
            if not isinstance(licences, list) or not 1 <= len(licences) <= 4:
                raise ValueError(ERROR)
            record["licenses"] = sorted({_text(entry, 32) for entry in licences})
        parsed.append(record)
    parsed_deps = []
    entry_refs = set()
    for item in dependencies:
        if not isinstance(item, dict) or set(item) != {"ref", "dependsOn"}:
            raise ValueError(ERROR)
        ident = bom_ref(item["ref"])
        if ident in entry_refs:
            raise ValueError(ERROR)
        entry_refs.add(ident)
        targets = item["dependsOn"]
        if not isinstance(targets, list) or len(targets) > MAX_DEPENDENCIES:
            raise ValueError(ERROR)
        parsed_deps.append({"ref": ident, "dependsOn": sorted({bom_ref(target) for target in targets})})
    state = {
        "state": "parsed",
        "serial": document["serialNumber"],
        "version": document["version"],
        "components": sorted(parsed, key=lambda item: item["bom-ref"]),
        "dependencies": sorted(parsed_deps, key=lambda item: item["ref"]),
        "refs": sorted(refs),
    }
    state["stage"] = "parse"
    state["stages"] = list(STAGES[:1])
    return state


def link_dependencies(parsed):
    """Resolve every dependency target and build the adjacency map."""
    if parsed.get("state") != "parsed":
        return parsed
    known = set(parsed["refs"])
    graph = {ref: [] for ref in parsed["refs"]}
    for entry in parsed["dependencies"]:
        if entry["ref"] not in known:
            raise ValueError(ERROR)
        for target in entry["dependsOn"]:
            if target not in known or target == entry["ref"]:
                raise ValueError(ERROR)
            graph[entry["ref"]].append(target)
    state = dict(parsed)
    state["graph"] = {key: sorted(value) for key, value in graph.items()}
    state["state"] = "linked"
    state["stage"] = "link"
    state["stages"] = list(STAGES[:2])
    return state


def classify_models(linked):
    """Check model cards, dataset references and metric ranges."""
    if linked.get("state") != "linked":
        return linked
    components = {item["bom-ref"]: item for item in linked["components"]}
    datasets = {
        ref for ref, item in components.items() if item["type"] == DATASET
    }
    graph = linked["graph"]
    models = []
    used = set()
    for ref, item in components.items():
        card = item.get("modelCard")
        if item["type"] == MODEL:
            if card is None:
                raise ValueError(ERROR)
            for dataset in card["datasets"]:
                if dataset not in datasets or dataset not in graph[ref]:
                    raise ValueError(ERROR)
                used.add(dataset)
            for metric in card["metrics"]:
                if not 0 <= metric["value"] <= 1:
                    raise ValueError(ERROR)
            models.append(ref)
        elif card is not None:
            raise ValueError(ERROR)
    state = dict(linked)
    state["models"] = sorted(models)
    state["used_datasets"] = sorted(used)
    state["state"] = "classified"
    state["stage"] = "classify"
    state["stages"] = list(STAGES[:3])
    return state


def evaluate_policy(classified, policy=DEFAULT_POLICY):
    """Judge model and dataset licenses under a policy."""
    if policy not in POLICIES:
        raise ValueError(ERROR)
    if classified.get("state") != "classified":
        return classified
    denied = []
    unknown = []
    for item in classified["components"]:
        licences = item.get("licenses", [])
        if item["type"] == MODEL:
            if not licences:
                denied.append(item["bom-ref"])
                continue
            for licence in licences:
                if licence not in MODEL_LICENSES:
                    denied.append(item["bom-ref"])
                    break
        elif item["type"] == DATASET:
            if not licences:
                denied.append(item["bom-ref"])
                continue
            for licence in licences:
                if licence not in DATASET_LICENSES:
                    if policy == "strict":
                        denied.append(item["bom-ref"])
                        break
                    unknown.append(item["bom-ref"])
    if denied:
        raise ValueError(ERROR)
    state = dict(classified)
    state["denied"] = []
    state["unknown"] = sorted(set(unknown))
    state["policy"] = policy
    state["state"] = "cleared"
    state["stage"] = "policy"
    state["stages"] = list(STAGES[:4])
    return state


def run_bom(document, policy=DEFAULT_POLICY):
    """Walk parse, link, classify, policy and report over one ML-BOM."""
    if policy not in POLICIES:
        raise ValueError(ERROR)
    try:
        parsed = parse_bom(document)
    except ValueError:
        return _reject("parse", "malformed_bom")
    try:
        linked = link_dependencies(parsed)
    except ValueError:
        return _reject("link", "bad_dependency")
    try:
        classified = classify_models(linked)
    except ValueError:
        return _reject("classify", "bad_model_card")
    try:
        cleared = evaluate_policy(classified, policy)
    except ValueError:
        return _reject("policy", "license_denied")
    return {
        "state": "reported",
        "stage": "report",
        "reason": "",
        "stages": list(STAGES),
        "components": list(cleared["refs"]),
        "models": list(cleared["models"]),
        "datasets": list(cleared["used_datasets"]),
        "unknown": list(cleared["unknown"]),
        "denied": [],
        "policy": policy,
    }