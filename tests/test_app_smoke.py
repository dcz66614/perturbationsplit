"""T009 Streamlit AppTest smoke tests for app.py.

Uses the real ``streamlit.testing.v1.AppTest`` (no mocking): the app
must load without exception, and the background_dominant +
baseline_only flow must land a report with the locked failure flags
in session state, with all five downloads offered.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
EXPECTED_FLAGS = ["BACKGROUND_DOMINATED", "PERTURBATION_SIGNAL_MISSED", "OOD_FAIL"]  # ADR-22


def _app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=60)


def test_app_loads_without_exception() -> None:
    at = _app().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    # A default run is generated on load and cached by (preset, seed).
    run = at.session_state["run"]
    assert run.manifest.generator_config.preset.value == "background_dominant"
    assert at.session_state["run_key"] == ("background_dominant", 20261129)
    assert ("background_dominant", 20261129) in at.session_state["run_cache"]
    # No audit has run yet, so no downloads are offered.
    assert len(at.download_button) == 0


def test_baseline_audit_flow_produces_flagged_report() -> None:
    at = _app().run()
    assert not at.exception

    at.get_by_key("preset_select").set_value("background_dominant").run()
    at.get_by_key("generate_button").click().run()
    assert not at.exception
    assert at.session_state["run_key"] == ("background_dominant", 20261129)

    at.get_by_key("baseline_select").set_value("baseline_only").run()
    at.get_by_key("audit_baseline_button").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]

    report = at.session_state["report"]
    assert report["failure_flags"] == EXPECTED_FLAGS
    assert report["model_label"] == "baseline_only"
    assert report["aggregate_metrics"]["signal_f1"] == {"value": 0.0, "status": "OK"}
    assert report["aggregate_metrics"]["ood_additive_pearson_r"] == {
        "value": None,
        "status": "UNDEFINED",
    }
    # The flags are also visible in the rendered page text.
    rendered = "\n".join(str(m.value) for m in at.markdown)
    assert "BACKGROUND_DOMINATED" in rendered
    assert "PERTURBATION_SIGNAL_MISSED" in rendered
    # All five export artifacts are offered as downloads.
    assert len(at.download_button) == 5
    artifacts = at.session_state["artifacts"]
    assert set(artifacts) == {
        "predictions.csv",
        "report.json",
        "report.html",
        "model_input.zip",
        "run_with_oracle_audit_side_only.zip",
    }


def test_upload_flow_rejects_bad_csv_and_audits_good_csv() -> None:
    at = _app().run()
    assert not at.exception

    # Auditing with no file chosen is an error message, not a crash.
    at.get_by_key("audit_upload_button").click().run()
    assert not at.exception
    assert any("Choose a predictions.csv" in str(e.value) for e in at.error)

    # A malformed upload is rejected with the reader's message.
    at.get_by_key("upload_input").set_value(
        ("predictions.csv", b"garbage", "text/csv")
    ).run()
    at.get_by_key("audit_upload_button").click().run()
    assert not at.exception
    assert any("Upload rejected" in str(e.value) for e in at.error)
    assert "report" not in at.session_state

    # A valid upload (the baseline's own predictions.csv) audits cleanly.
    at.get_by_key("audit_baseline_button").click().run()
    csv_bytes = at.session_state["artifacts"]["predictions.csv"]
    at.get_by_key("upload_input").set_value(
        ("predictions.csv", csv_bytes, "text/csv")
    ).run()
    at.get_by_key("audit_upload_button").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    report = at.session_state["report"]
    assert report["model_label"] == "uploaded_predictions"
    assert report["failure_flags"] == EXPECTED_FLAGS
