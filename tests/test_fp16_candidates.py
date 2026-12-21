"""An old FP16 audit decision must never transfer to a different checkpoint."""

import pytest

from fp16_candidates import audited, same_file


@pytest.mark.parametrize("reverse", [True, False])
def test_audit_is_variant_specific_and_rejects_conflicts(tmp_path, reverse):
    rows = [
        "depth\tsmall metric ambiguous\tok\tApache-2.0",
        "depth\tlarge ambiguous\tok-labelled-nc\tCC-BY-NC-4.0",
        "other\tsmall\texcluded-gated\tMIT",
        "other\tmedium\tok\tLicenseRef-Restricted",
        "camera\tpinhole\tok\tCC-BY-4.0",
        "camera\trestricted\tok\tCC-BY-NC-4.0",
        "camera\tderivative\tok\tCC-BY-SA-4.0",
    ]
    if reverse:
        rows.reverse()
    (tmp_path / "licence_audit.tsv").write_text(
        "model\tvariants\tverdict\tweights_licence\n" + "\n".join(rows),
        encoding="utf-8",
    )
    assert audited(tmp_path) == {
        ("depth", "small"): "Apache-2.0",
        ("camera", "pinhole"): "CC-BY-4.0",
        ("depth", "metric"): "Apache-2.0",
    }


@pytest.mark.parametrize("field", ["url", "sha256", "size", "member"])
def test_audit_does_not_transfer_to_replacement(field):
    original = {"url": "source", "sha256": "abc", "size": 42}
    assert same_file(original, original)
    assert not same_file(original, {})
    assert not same_file(original | {field: "changed"}, original)
