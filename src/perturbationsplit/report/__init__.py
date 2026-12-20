"""Audit-report serialization: JSON + HTML (P058-T008)."""

from perturbationsplit.report.html_report import (
    FLAG_EXPLANATIONS,
    METRIC_GLOSSES,
    render_html_report,
    write_html_report,
)
from perturbationsplit.report.json_report import (
    LIMITATIONS,
    build_report_dict,
    serialize_report_dict,
    validate_report_dict,
    write_json_report,
)

__all__ = [
    "FLAG_EXPLANATIONS",
    "LIMITATIONS",
    "METRIC_GLOSSES",
    "build_report_dict",
    "render_html_report",
    "serialize_report_dict",
    "validate_report_dict",
    "write_html_report",
    "write_json_report",
]
