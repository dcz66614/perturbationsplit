"""Capture real UI screenshots for T011 evidence (docs/screenshots/).

Launches the Streamlit app headless on a fixed port, drives the
actual widgets with Playwright (select preset/baseline, click audit
buttons and tabs), and screenshots each required state. Also renders
the standalone HTML report in the same browser for shot 05.

Deterministic in content: fixed seed 20261129, fixed port 8765,
fixed viewport 1600x1000. Re-runnable: overwrites the five PNGs.

Usage:
    python scripts/capture_screenshots.py

Requires Playwright + a Chromium build in the venv
(``pip install playwright && python -m playwright install chromium``).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "docs" / "screenshots"
PORT = 8765
BASE_URL = f"http://127.0.0.1:{PORT}"
SEED = 20261129
VIEWPORT = {"width": 1600, "height": 1000}

SHOTS = {
    "01_overview_baseline_only.png": "background_dominant + baseline_only, flags visible",
    "02_exact_oracle.png": "background_dominant + exact_oracle, clean metrics",
    "03_signal_split.png": "signal-split tab (baseline_only), delta heatmaps",
    "04_ood_interaction.png": "interaction_ood + additive_composer, IU status visible",
    "05_html_report.png": "standalone HTML report rendered",
}


def _wait_health(timeout_s: float = 60.0) -> None:
    deadline = time.time() + timeout_s
    last: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/_stcore/health", timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # server not up yet
            last = exc
        time.sleep(0.5)
    raise RuntimeError(f"streamlit health check failed: {last}")


def _wait_idle(page, timeout_ms: int = 30000) -> None:
    """Wait until Streamlit stops showing its running indicator."""
    page.wait_for_function(
        """() => {
            const el = document.querySelector('[data-testid="stStatusWidget"]');
            return !el || !/running/i.test(el.textContent || '');
        }""",
        timeout=timeout_ms,
    )
    page.wait_for_timeout(400)


def _select_option(page, selectbox_index: int, option_text: str) -> None:
    """Choose ``option_text`` in the nth sidebar selectbox, with retries."""
    box = page.locator('[data-testid="stSelectbox"]').nth(selectbox_index)
    combobox = box.locator('[role="combobox"]')

    def _current() -> str:
        return combobox.input_value(timeout=3000)

    for attempt in range(5):
        try:
            if _current() == option_text:
                return
            box.click(timeout=5000)
            option = page.locator('[role="option"]', has_text=option_text).first
            option.wait_for(state="visible", timeout=5000)
            option.click(timeout=5000)
            _wait_idle(page)
            if _current() == option_text:
                return
        except Exception:
            page.keyboard.press("Escape")
            page.wait_for_timeout(600)
    raise RuntimeError(f"could not select {option_text!r} in selectbox {selectbox_index}")


def _click_button(page, text: str) -> None:
    page.get_by_role("button", name=text, exact=True).first.click(timeout=10000)
    _wait_idle(page)


def _click_tab(page, text: str) -> None:
    page.get_by_role("tab", name=text, exact=True).first.click(timeout=10000)
    page.wait_for_timeout(800)


def _wait_text(page, text: str, timeout_ms: int = 30000) -> None:
    page.wait_for_function(
        "(t) => document.body && document.body.innerText.includes(t)",
        arg=text,
        timeout=timeout_ms,
    )


def _wait_plotly(page, min_count: int = 1, timeout_ms: int = 30000) -> None:
    page.wait_for_function(
        "(n) => document.querySelectorAll('.js-plotly-plot').length >= n",
        arg=min_count,
        timeout=timeout_ms,
    )
    page.wait_for_timeout(1200)  # let traces finish painting


def _shot(page, name: str, full_page: bool = True) -> Path:
    path = OUT_DIR / name
    page.screenshot(path=str(path), full_page=full_page)
    print(f"  {name}: {path.stat().st_size} bytes")
    return path


def _scroll_into_view(page, locator) -> None:
    locator.scroll_into_view_if_needed(timeout=10000)
    page.wait_for_timeout(600)


def _verify(path: Path) -> None:
    size = path.stat().st_size
    assert size > 20_000, f"{path.name} too small ({size} bytes) — likely blank"
    try:
        from PIL import Image
    except ImportError:
        print(f"  {path.name}: PIL unavailable, size check only")
        return
    with Image.open(path) as img:
        width, height = img.size
        assert width >= 1000, f"{path.name} width {width} < 1000"
        gray = img.convert("L")
        lo, hi = gray.getextrema()
        assert hi - lo > 20, f"{path.name} looks blank (extrema {lo}..{hi})"
        print(f"  {path.name}: {width}x{height}, {size} bytes, extrema {lo}..{hi}")


def _render_html_report(tmp: Path) -> Path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from perturbationsplit.ui import state as ui_state

    run = ui_state.make_run("background_dominant", SEED)
    pred, _report = ui_state.run_baseline_audit(run, "baseline_only")
    artifacts = ui_state.export_artifacts(run, pred, "baseline_only")
    html_path = tmp / "report.html"
    html_path.write_bytes(artifacts["report.html"])
    return html_path


def main() -> int:
    from playwright.sync_api import sync_playwright

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(REPO_ROOT / "app.py"),
        "--server.address", "127.0.0.1",
        "--server.port", str(PORT),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]
    print("starting streamlit:", " ".join(cmd))
    server = subprocess.Popen(
        cmd, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        _wait_health()
        print("streamlit healthy")
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport=VIEWPORT)
            page.goto(BASE_URL, wait_until="domcontentloaded")
            _wait_text(page, "PerturbationSplit — perturbation-signal audit")
            _wait_idle(page)

            # 01: background_dominant + baseline_only (defaults, set explicitly).
            _select_option(page, 0, "background_dominant")
            _click_button(page, "Generate run")
            _select_option(page, 1, "baseline_only")
            _click_button(page, "Audit baseline")
            _wait_text(page, "BACKGROUND_DOMINATED")
            _wait_text(page, "PERTURBATION_SIGNAL_MISSED")
            _wait_text(page, "OOD_FAIL")
            _wait_plotly(page, 1)
            _scroll_into_view(
                page, page.get_by_text("Overall expression fit is high").first
            )
            _shot(page, "01_overview_baseline_only.png", full_page=False)

            # 03: signal-split tab in the same baseline_only state;
            # frame the delta heatmaps. Plotly order in the DOM:
            # overview bars, delta scatter, true heatmap, predicted
            # heatmap — scroll the true-delta heatmap into view.
            _click_tab(page, "Signal split")
            _wait_plotly(page, 4)
            _scroll_into_view(page, page.locator(".js-plotly-plot").nth(2))
            _shot(page, "03_signal_split.png", full_page=False)

            # 02: exact_oracle, clean metrics.
            _select_option(page, 1, "exact_oracle")
            _click_button(page, "Audit baseline")
            _wait_text(page, "No failure flags")
            _click_tab(page, "Overview")
            _wait_plotly(page, 1)
            _shot(page, "02_exact_oracle.png")

            # 04: interaction_ood + additive_composer, IU status visible.
            _select_option(page, 0, "interaction_ood")
            _click_button(page, "Generate run")
            _wait_text(page, "INTERACTION_UNIDENTIFIABLE")
            _select_option(page, 1, "additive_composer")
            _click_button(page, "Audit baseline")
            _wait_text(page, "Audit results")
            _click_tab(page, "OOD combinations")
            _wait_text(page, "INTERACTION_UNIDENTIFIABLE")
            page.wait_for_timeout(800)
            assert "OOD_FAIL" not in page.locator("body").inner_text(), (
                "shot 04 must show INTERACTION_UNIDENTIFIABLE with no OOD_FAIL"
            )
            _shot(page, "04_ood_interaction.png")

            # 05: standalone HTML report.
            with tempfile.TemporaryDirectory() as tmp:
                html_path = _render_html_report(Path(tmp))
                page.goto(html_path.as_uri(), wait_until="load")
                _wait_text(page, "PerturbationSplit audit report")
                _shot(page, "05_html_report.png")

            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()

    print("verifying screenshots:")
    for name in SHOTS:
        _verify(OUT_DIR / name)
    print("all screenshots OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
