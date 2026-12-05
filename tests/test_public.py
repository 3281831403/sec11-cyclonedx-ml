"""Public smoke tests for CycloneDX ML-BOM evaluation."""

from __future__ import annotations

import pytest

from cdxml import (
    STAGES,
    bom_ref,
    classify_models,
    evaluate_policy,
    link_dependencies,
    parse_bom,
    profile,
    run_bom,
    sha256,
)

D1 = "a" * 64
SERIAL = "urn:uuid:12345678-1234-1234-1234-123456789abc"


def card(datasets=("ds-1",), metrics=None):
    return {
        "datasets": list(datasets),
        "metrics": [{"type": "accuracy", "value": 0.9}] if metrics is None else list(metrics),
    }


def component(ref, kind="library", licences=None, model_card=None, name=None):
    item = {
        "bom-ref": ref,
        "type": kind,
        "name": name or ref,
        "version": "1.0.0",
        "hashes": [{"alg": "SHA-256", "content": D1}],
    }
    if licences is not None:
        item["licenses"] = list(licences)
    if model_card is not None:
        item["modelCard"] = model_card
    return item


def bom(components=None, dependencies=None):
    if components is None:
        components = [
            component("ml-1", "machine-learning-model", ["Apache-2.0"], card()),
            component("ds-1", "dataset", ["CC-BY-4.0"]),
        ]
    if dependencies is None:
        dependencies = [{"ref": "ml-1", "dependsOn": ["ds-1"]}]
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "serialNumber": SERIAL,
        "version": 3,
        "components": list(components),
        "dependencies": list(dependencies),
    }


def linked(value=None):
    return link_dependencies(parse_bom(bom() if value is None else value))


def classified(value=None):
    return classify_models(linked(value))


def test_profile_and_identifier_shapes():
    front = profile()
    assert front["bomFormat"] == "CycloneDX" and front["specVersion"] == "1.6"
    assert front["stages"] == list(STAGES)
    assert front["model_licenses"] == ["Apache-2.0", "MIT"]
    assert bom_ref("ml-1") == "ml-1"
    assert bom_ref("team:model.v2") == "team:model.v2"
    for bad in ("ab", "ml 1", "ml/1", "-ml", "a" * 65):
        with pytest.raises(ValueError):
            bom_ref(bad)
    assert sha256(D1) == D1
    for bad in (D1.upper(), D1[:63], D1 + "a", "g" * 64):
        with pytest.raises(ValueError):
            sha256(bad)
    with pytest.raises(ValueError):
        profile("loose")


def test_duplicate_references_are_refused():
    twice = bom(
        components=[
            component("ds-1", "dataset", ["CC-BY-4.0"]),
            component("ds-1", "dataset", ["CC-BY-4.0"]),
        ],
        dependencies=[],
    )
    with pytest.raises(ValueError):
        parse_bom(twice)
    repeated = bom(dependencies=[{"ref": "ml-1", "dependsOn": ["ds-1"]}] * 2)
    with pytest.raises(ValueError):
        parse_bom(repeated)
    assert parse_bom(bom())["state"] == "parsed"


def test_dependencies_resolve_and_never_self_loop():
    dangling = bom(dependencies=[{"ref": "ml-1", "dependsOn": ["ds-9"]}])
    with pytest.raises(ValueError):
        linked(dangling)
    self_loop = bom(dependencies=[{"ref": "ml-1", "dependsOn": ["ml-1"]}])
    with pytest.raises(ValueError):
        linked(self_loop)
    graph = linked()
    assert graph["graph"]["ml-1"] == ["ds-1"]
    assert graph["stages"] == ["parse", "link"]


def test_model_cards_are_required_and_bounded():
    missing = bom(
        components=[
            component("ml-1", "machine-learning-model", ["Apache-2.0"]),
            component("ds-1", "dataset", ["CC-BY-4.0"]),
        ],
        dependencies=[{"ref": "ml-1", "dependsOn": []}],
    )
    with pytest.raises(ValueError):
        classified(missing)
    ghost = bom(
        components=[
            component("ml-1", "machine-learning-model", ["Apache-2.0"], card(("ds-9",))),
            component("ds-1", "dataset", ["CC-BY-4.0"]),
        ],
        dependencies=[{"ref": "ml-1", "dependsOn": ["ds-9"]}],
    )
    with pytest.raises(ValueError):
        classified(ghost)
    high = bom(
        components=[
            component(
                "ml-1",
                "machine-learning-model",
                ["Apache-2.0"],
                card(metrics=[{"type": "accuracy", "value": 1.5}]),
            ),
            component("ds-1", "dataset", ["CC-BY-4.0"]),
        ]
    )
    with pytest.raises(ValueError):
        classified(high)
    assert classified()["models"] == ["ml-1"]
    assert classified()["used_datasets"] == ["ds-1"]


def test_licenses_gate_the_final_report():
    no_model_license = bom(
        components=[
            component("ml-1", "machine-learning-model", model_card=card()),
            component("ds-1", "dataset", ["CC-BY-4.0"]),
        ]
    )
    with pytest.raises(ValueError):
        evaluate_policy(classified(no_model_license))
    bad_dataset = bom(
        components=[
            component("ml-1", "machine-learning-model", ["Apache-2.0"], card()),
            component("ds-1", "dataset", ["GPL-3.0"]),
        ]
    )
    with pytest.raises(ValueError):
        evaluate_policy(classified(bad_dataset))
    relaxed = evaluate_policy(classified(bad_dataset), "relaxed")
    assert relaxed["unknown"] == ["ds-1"]
    assert run_bom(bom())["stages"] == list(STAGES)
