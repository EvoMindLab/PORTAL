"""Automated GUI tests for PORTAL Studio.

Covers input validation, layout and chart rendering, unsaved-work tracking,
ELA Level-set sample-size guidance, Pending Tasks widget cleanup,
duplicate-algorithm SA labels, onboarding persistence, optional-dependency
warnings, and plot exports.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest

from portal_studio.gui.analysis.plot_dialog import PlotDialog
from portal_studio.gui.educational import figure_io
from portal_studio.gui.educational.builder import _XYParenEdit
from portal_studio.gui.experimental.task_model import Task
from portal_studio.gui.main_window import PortalStudioMainWindow


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def isolated_window(app, tmp_path, monkeypatch):
    settings_path = tmp_path / "settings.ini"
    settings_path.write_text("[onboarding]\nguided_tour_seen=true\n", encoding="utf-8")
    monkeypatch.setenv("PORTAL_STUDIO_SETTINGS_PATH", str(settings_path))
    win = PortalStudioMainWindow()
    win._skip_close_prompt = True
    yield win
    win.generator_tab._has_unsaved_changes = False
    win.builder_tab._has_unsaved_changes = False
    win.experimentation_tab.completed_panel._has_unexported_results = False
    win.close()
    app.processEvents()


def test_education_xy_validation_and_out_of_domain_notice(app, isolated_window):
    b = isolated_window.builder_tab
    b.add_block_btn.click()
    plus = [
        btn for btn in b.findChildren(QtWidgets.QPushButton)
        if btn.objectName() == "nodeActionBtn" and btn.text().strip() == "+"
    ]
    assert plus
    plus[0].click()
    app.processEvents()

    c_field = b.findChildren(_XYParenEdit)[0]

    for valid_txt in ("(-100, -100)", "(0.15, -2.5)", "(1e-3, -5e1)", "(400, 300)"):
        c_field.setText(valid_txt)
        assert b._parse_xy_strict(c_field.text()) is not None

    for invalid_txt in ("(10)", "(0, 0-30 -25)", "(nan, 0)", "(inf, 1)", "(abc, 2)"):
        c_field.setText(invalid_txt)
        assert b._parse_xy_strict(c_field.text()) is None

    c_field.setText("(400, 300)")
    c_field.editingFinished.emit()
    app.processEvents()
    assert b.centre_domain_notice.isHidden() is False
    assert "400" in b.centre_domain_notice.text()


def test_acceptance_threshold_validation_experiment_and_education(isolated_window):
    sa = isolated_window.experimentation_tab.sa_panel
    edu = isolated_window.education_tab

    # Blank is allowed in both (Experiment: None; Education: default 1e-8)
    sa.acceptance_edit.setText("")
    val, err = sa._parse_acceptance_threshold()
    assert err is None and val is None
    edu.acceptance_edit.setText("")
    val, err = edu._parse_acceptance_value()
    assert err is None and val == pytest.approx(1e-8)

    for ok_txt, expected in (("1e-12", 1e-12), ("0.05", 0.05), ("100", 100.0)):
        sa.acceptance_edit.setText(ok_txt)
        val, err = sa._parse_acceptance_threshold()
        assert err is None and val == pytest.approx(expected)
        edu.acceptance_edit.setText(ok_txt)
        val, err = edu._parse_acceptance_value()
        assert err is None and val == pytest.approx(expected)

    for bad_txt in ("0", "-1e-8", "nan", "inf", "abc"):
        sa.acceptance_edit.setText(bad_txt)
        _val, err = sa._parse_acceptance_threshold()
        assert err is not None
        edu.acceptance_edit.setText(bad_txt)
        _val, err = edu._parse_acceptance_value()
        assert err is not None


def test_generator_block_validation_and_unsaved_lifecycle(app, isolated_window, tmp_path, monkeypatch):
    gen = isolated_window.generator_tab
    assert isolated_window._unsaved_or_active_work_reasons() == []

    # Adding a block marks Generator as having unsaved changes
    gen.add_block_btn.click()
    app.processEvents()
    assert gen._has_unsaved_changes is True
    assert any("Generator" in r for r in isolated_window._unsaved_or_active_work_reasons())

    # Invalid block dimension and weight values are rejected with a warning
    warns: list[str] = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: warns.append(str(a[2])))
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Ok)

    for bad_dim in ("1", "0", "-5", "abc"):
        warns.clear()
        gen.block_dim_input.lineEdit().setText(bad_dim)
        gen.block_dim_input.lineEdit().textEdited.emit(bad_dim)
        gen.apply_changes_btn.click()
        assert len(warns) == 1

    for bad_w in ("0", "-1.5"):
        warns.clear()
        gen.block_dim_input.setValue(2)
        gen.block_weight_input.lineEdit().setText(bad_w)
        gen.block_weight_input.lineEdit().textEdited.emit(bad_w)
        gen.apply_changes_btn.click()
        assert len(warns) == 1

    # Add component -> prepare -> save clears dirty state -> Apply Changes marks dirty again
    plus = [
        btn for btn in gen.findChildren(QtWidgets.QPushButton)
        if btn.objectName() == "nodeActionBtn" and btn.text().strip() == "+"
    ]
    plus[0].click()
    app.processEvents()
    gen.add_btn.click()
    app.processEvents()
    gen.build_btn.click()
    app.processEvents()

    out_json = tmp_path / "saved_inst.json"
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName",
        lambda *a, **k: (str(out_json), "JSON Files (*.json)"),
    )
    gen.save_btn.click()
    app.processEvents()
    assert out_json.exists()
    assert gen._has_unsaved_changes is False

    # Edit block weight and Apply Changes -> must become dirty again!
    gen.tree.setCurrentItem(gen.tree.topLevelItem(0))
    app.processEvents()
    gen.block_weight_input.setValue(3.25)
    gen.apply_changes_btn.click()
    app.processEvents()
    assert gen._has_unsaved_changes is True

    # Delete the only block -> clean again
    gen.delete_block(gen.inventory.blocks[0])
    app.processEvents()
    assert gen._has_unsaved_changes is False


def test_sa_disambiguates_duplicate_algorithm_labels(app, isolated_window, tmp_path, monkeypatch):
    exp = isolated_window.experimentation_tab
    sa = exp.sa_panel
    monkeypatch.setattr(
        "portal_studio.gui.analysis.statistical_analysis.sa_group_key",
        lambda task, metric: ("demo_02", 2, 100, 2),
    )

    t1 = Task(
        task_id="aaaa1111",
        label="DE_demo_02",
        algorithm="DE",
        composite_label="demo_02.json (d=2)",
        realization_type="none",
        fe_budget=100,
        runs=2,
        runs_done=2,
        status="completed",
        output_dir=str(tmp_path / "b1"),
        runset_uid="uid1",
        in_sa=True,
    )
    t2 = Task(
        task_id="bbbb2222",
        label="DE_demo_02_b",
        algorithm="DE",
        composite_label="demo_02.json (d=2)",
        realization_type="none",
        fe_budget=100,
        runs=2,
        runs_done=2,
        status="completed",
        output_dir=str(tmp_path / "b2"),
        runset_uid="uid2",
        in_sa=True,
    )
    exp.registry.add(t1)
    exp.registry.add(t2)
    app.processEvents()
    sa.select_all_cb.setChecked(True)
    app.processEvents()

    sel = sa._build_selection()
    labels = [item.label for item in sel]
    assert labels == ["DE (aaaa1111)", "DE (bbbb2222)"]


def test_pending_tasks_sweeps_orphaned_row_widgets_on_clear(app, isolated_window):
    registry = isolated_window.experimentation_tab.registry
    panel = isolated_window.experimentation_tab.pending_panel
    t = Task(
        task_id="run12345",
        label="DE_run",
        algorithm="DE",
        composite_label="demo_02.json (d=2)",
        realization_type="none",
        fe_budget=100,
        runs=2,
        status="running",
    )
    registry.add(t)
    app.processEvents()
    assert panel.model.rowCount() == 1

    # Moving the running task out of Pending Tasks sweeps its row widgets
    registry.set_status("run12345", "canceled")
    app.processEvents()
    assert panel.model.rowCount() == 0
    visible_orphans = [
        w for w in panel.table.viewport().findChildren(QtWidgets.QWidget)
        if w.property("_pending_row_widget") and w.isVisible()
    ]
    assert visible_orphans == []


def test_ela_level_set_warns_at_d10_factor10_and_recommends_13(app, isolated_window, monkeypatch):
    gen = isolated_window.generator_tab
    ela = gen.ela_panel
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Ok)

    gen.dim_input.setValue(10)
    gen.add_block_btn.click()
    app.processEvents()
    plus = [
        btn for btn in gen.findChildren(QtWidgets.QPushButton)
        if btn.objectName() == "nodeActionBtn" and btn.text().strip() == "+"
    ]
    plus[0].click()
    app.processEvents()
    gen.add_btn.click()
    app.processEvents()
    gen.build_btn.click()
    app.processEvents()

    ela.sample_spin.setValue(10)
    for key, cb in ela.group_checks.items():
        cb.setChecked(key == "ela_level")

    captured = {}

    def _fake_exec(self_box):
        captured["text"] = self_box.text()
        captured["info"] = self_box.informativeText()
        captured["buttons"] = [b.text() for b in self_box.buttons()]
        # Cancel so test doesn't launch worker
        for b in self_box.buttons():
            if "cancel" in b.text().lower():
                self_box.setClickedButton(b) if hasattr(self_box, "setClickedButton") else None
        return QtWidgets.QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", _fake_exec)
    ela.run_btn.click()
    assert "Use Factor 13" in captured.get("buttons", [])
    assert "d = 10" in captured.get("info", "")


def test_onboarding_finish_persists_to_isolated_settings(app, tmp_path, monkeypatch):
    settings_path = tmp_path / "onboard.ini"
    monkeypatch.setenv("PORTAL_STUDIO_SETTINGS_PATH", str(settings_path))

    win = PortalStudioMainWindow()
    win._skip_close_prompt = True
    assert win._is_guided_tour_seen() is False

    win.start_guided_tour()
    overlay = win._tour_overlay
    assert overlay is not None
    # Step through all 12 steps and click Finish
    for _ in range(len(win.guided_tour_steps())):
        overlay.next_btn.click()
        app.processEvents()
    assert win._is_guided_tour_seen() is True
    assert "guided_tour_seen=true" in settings_path.read_text(encoding="utf-8")
    win.close()

    # Second launch reads persisted flag
    win2 = PortalStudioMainWindow()
    win2._skip_close_prompt = True
    assert win2._is_guided_tour_seen() is True
    win2.close()


def test_optional_dependency_detection_and_banner(app, isolated_window, monkeypatch):
    ts = isolated_window.experimentation_tab.task_settings_panel
    side = isolated_window.education_tab.sides[0]

    # When pymoo is reported missing, selecting PYMOO surfaces the warning banner
    monkeypatch.setattr(
        "portal_studio.gui.experimental.task_settings.get_source_version",
        lambda src: None if src == "PYMOO" else "1.0.0",
    )
    monkeypatch.setattr(
        "portal_studio.gui.educational.solver_setup.get_source_version",
        lambda src: None if src == "PYMOO" else "1.0.0",
    )
    p_idx = ts.algorithm_source_combo.findText("PYMOO")
    assert p_idx >= 0
    ts.algorithm_source_combo.setCurrentIndex(p_idx)
    app.processEvents()
    assert ts._source_warning_label.isHidden() is False
    assert "pymoo" in ts._source_warning_label.text().lower()

    s_idx = side.algorithm_source_combo.findText("PYMOO")
    assert s_idx >= 0
    side.algorithm_source_combo.setCurrentIndex(s_idx)
    app.processEvents()
    assert side.missing_source_package() == "pymoo"
    assert side._source_warning_label.isHidden() is False

    # Switching back to PORTAL hides the banner
    ts.algorithm_source_combo.setCurrentIndex(ts.algorithm_source_combo.findText("PORTAL"))
    side.algorithm_source_combo.setCurrentIndex(side.algorithm_source_combo.findText("PORTAL"))
    app.processEvents()
    assert ts._source_warning_label.isHidden() is True
    assert side._source_warning_label.isHidden() is True


def test_education_comparison_convergence_chart_ticks_and_legend(app, isolated_window):
    from types import SimpleNamespace

    side = isolated_window.education_tab.sides[0]
    side.set_comparison_mode(True)
    side.global_optimum = 0.0
    side.tape = [
        SimpleNamespace(fe_count=1, best_f=10.0),
        SimpleNamespace(fe_count=50, best_f=1e-2),
        SimpleNamespace(fe_count=100, best_f=1e-5),
    ]
    side.budget_spin.setValue(100)
    side.render_error_chart()
    ax = side.error_fig.axes[0]
    assert ax.yaxis.get_major_locator().numticks == 5
    leg = ax.get_legend()
    assert leg is not None and leg.get_frame_on() is False


def test_plot_dialog_and_figure_io_export_and_cancel(app, tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(4, 3))
    ax = fig.add_subplot(111)
    ax.plot([0, 1, 2], [1.0, 0.1, 0.01], label="DE")
    ax.legend()

    dlg = PlotDialog(fig, "Test Plot")
    for ext, filt in (("png", "PNG (*.png)"), ("pdf", "PDF (*.pdf)"), ("svg", "SVG (*.svg)")):
        out = tmp_path / f"chart.{ext}"
        monkeypatch.setattr(
            QtWidgets.QFileDialog, "getSaveFileName",
            lambda *a, p=str(out), f=filt, **k: (p, f),
        )
        dlg.export_btn.click()
        assert out.exists() and out.stat().st_size > 500

    # Cancel creates no new files
    before = set(tmp_path.iterdir())
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    dlg.export_btn.click()
    assert set(tmp_path.iterdir()) == before
    dlg.close()

    # Education figure_io PDF export + Cancel
    pdf_path = tmp_path / "edu_fig.pdf"
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName",
        lambda *a, **k: (str(pdf_path), "PDF (*.pdf)"),
    )
    written = figure_io.save_figure_pdf(None, fig, "default.pdf")
    assert written == pdf_path and pdf_path.exists() and pdf_path.read_bytes().startswith(b"%PDF-")

    before = set(tmp_path.iterdir())
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    assert figure_io.save_figure_pdf(None, fig, "default.pdf") is None
    assert set(tmp_path.iterdir()) == before
