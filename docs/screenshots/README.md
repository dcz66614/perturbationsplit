# UI screenshots

Captured 2026-12-20 by `scripts/capture_screenshots.py`, which starts
the real Streamlit app headless on port 8765 and drives the actual
widgets with Playwright (select preset/baseline, click "Generate run"
and "Audit baseline", switch tabs, scroll the relevant panel into
view). No app code was modified for capture; seed is fixed at
20261129 and the viewport at 1600×1000, so re-running the script
reproduces the same content.

This capture refreshes the T011 set after the T014 fixes: shot 01 now
shows three failure flags because ADR-22 makes zero-variance additive
combination predictions raise `OOD_FAIL`, and shot 05's HTML report
reflects the ADR-23 report fields. The capture script asserts that
shot 01 waits for `OOD_FAIL` and that shot 04 shows
`INTERACTION_UNIDENTIFIABLE` with no `OOD_FAIL`.

Tool versions: Python 3.12.3, Streamlit 1.68.0, Playwright 1.66.1,
Chromium headless shell 161.0.8219.4 (playwright chromium v1260),
Pillow 13.0.0 (verification only). Playwright and its Chromium build
were installed into the project venv / user cache for this capture;
they are not runtime dependencies of the app.

Each PNG is verified by the script after capture: file size > 20 KB,
width ≥ 1000 px, and non-uniform pixels (grayscale extrema span).

| File | Preset | Baseline / source | Seed | Size | Flags / status visible | What it shows |
|---|---|---|---|---|---|---|
| `01_overview_baseline_only.png` | background_dominant | baseline_only | 20261129 | 1600×1000, 129040 bytes | BACKGROUND_DOMINATED, PERTURBATION_SIGNAL_MISSED, OOD_FAIL | Run summary + audit results: raw R² 0.9842 with signal F1 0.0000 and additive OOD r UNDEFINED; the three failure flags are listed under the KPI cards — the trap this bench exists to catch, including the ADR-22 zero-variance OOD failure. |
| `02_exact_oracle.png` | background_dominant | exact_oracle | 20261129 | 1600×1000, 103475 bytes | No failure flags | Clean ceiling audit: "No failure flags", all aggregate metrics 1.0000/0.0000, Overview tab table and bar chart. |
| `03_signal_split.png` | background_dominant | baseline_only | 20261129 | 1600×1000, 107542 bytes | (same audit as shot 01) | Signal split tab: true-delta heatmap (sparse red/blue signal by target × gene) above the predicted-delta heatmap, which is blank because baseline_only predicts no effect anywhere (same colour scale). |
| `04_ood_interaction.png` | interaction_ood | additive_composer | 20261129 | 1600×1000, 134090 bytes | INTERACTION_UNIDENTIFIABLE; no OOD_FAIL; "No failure flags" | OOD combinations tab: every combination cell marked INTERACTION_UNIDENTIFIABLE (cell status and OOD Pearson r), no OOD_FAIL, plus the run-summary banner listing the unidentifiable targets. |
| `05_html_report.png` | background_dominant | baseline_only (exported `report.html`) | 20261129 | 1830×2877, 591044 bytes | BACKGROUND_DOMINATED, PERTURBATION_SIGNAL_MISSED, OOD_FAIL | The standalone, self-contained HTML report rendered in the browser: run header, aggregate metrics, failure flags, split summary, per-context/per-condition table, frozen thresholds, warnings and limitations. |

Reproduce with:

```bash
python scripts/capture_screenshots.py
```
