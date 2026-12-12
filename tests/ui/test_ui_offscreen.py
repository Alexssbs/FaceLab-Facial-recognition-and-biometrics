"""Pruebas de interfaz en modo offscreen con MOCKS (resultados de prueba, no académicos)."""
import json

import pytest

from tests.ui.conftest import build_services
from ui.main_window import NAV, MainWindow


@pytest.fixture
def win(qtbot, services):
    w = MainWindow(services)
    qtbot.addWidget(w)
    w.show()
    yield w
    w.close()


def run_and_wait(qtbot, panel, action, timeout=20000):
    with qtbot.waitSignal(panel.finished, timeout=timeout) as sig:
        action()
    return sig.args[0]


def test_startup_and_navigation_all_pages(win, qtbot):
    for i, name in enumerate(NAV):
        win.navigate(i)
        assert win.stack.currentIndex() == i and win.btns[i].isChecked()
    win.navigate(0)
    assert win.home.kpis["Datasets disponibles"].v.text() == "4 / 4"
    assert win.home.help.isHidden()


def test_app_starts_without_datasets(qtbot, tmp_path, lfw_root, wider_root, spoof_root, deepfake_root, no_modal_dialogs):
    s = build_services(tmp_path, lfw_root, wider_root, spoof_root, deepfake_root, with_data=False)
    w = MainWindow(s)
    qtbot.addWidget(w)
    for i in range(len(NAV)):
        w.navigate(i)                         # ninguna página falla sin datasets
    w.navigate(0)
    assert not w.home.help.isHidden() and "Faltan datasets" in w.home.help.text()
    assert no_modal_dialogs == []             # sin avisos de error inesperados
    w.navigate(6)
    w.pages[6].spoof.run_one()                # aviso comprensible, sin excepción
    assert "no disponible" in w.pages[6].spoof.msg.text()


def test_verification_demo_and_batch_results(win, qtbot):
    win.navigate(2)
    p = win.pages[2]
    p.ref.select("Persona_0", "Persona_0_0001")
    p.test.select("Persona_0", "Persona_0_0002")
    run_and_wait(qtbot, p.run_panel, p.run_demo)
    assert p.kpi["Resultado"].v.text() == "VERIFICADO" and p.kpi["¿Predicción correcta?"].v.text() == "Sí"
    assert p.kpi["Dimensión"].v.text() == "128"
    p.test.select("Persona_1", "Persona_1_0001")
    run_and_wait(qtbot, p.run_panel, p.run_demo)
    assert p.kpi["Resultado"].v.text() == "NO VERIFICADO" and p.kpi["¿Predicción correcta?"].v.text() == "Sí"
    p.test.select("Persona_0", "Persona_0_0001")                 # misma imagen: aviso, sin ejecutar
    p.run_demo()
    assert "misma imagen" in p.msg.text()
    form = p.batch_forms["Experimento por pares"]
    form.w["n_pos"].setValue(6), form.w["n_neg"].setValue(6)
    h = run_and_wait(qtbot, p.run_panel, p.batch_buttons["Experimento por pares"].click)
    assert p.tabs.currentIndex() == p.results_tab_index and p.result_view.badge.text() == "Completada"
    assert "DATOS DE PRUEBA" in p.result_view.mock.text()
    assert (h.path / "summary.json").is_file() and p.result_view.table.rowCount() == 12
    assert p.result_view.fig_combo.count() >= 2


def test_architectures_demo(win, qtbot):
    win.navigate(3)
    p = win.pages[3]
    p.pa.select("Persona_0", "Persona_0_0001"), p.pp.select("Persona_0", "Persona_0_0002"), p.pn.select("Persona_2", "Persona_2_0001")
    run_and_wait(qtbot, p.run_panel, p.run_demo)
    assert p.table.rowCount() == 2
    p.pp.select("Persona_1", "Persona_1_0001")                   # positive de otra identidad: tripleta inválida
    p.run_demo()
    assert "inválida" in p.msg.text()


def test_performance_demo(win, qtbot):
    win.navigate(4)
    p = win.pages[4]
    p.qp.select("Persona_0", "Persona_0_0001"), p.rp.select("Persona_0", "Persona_0_0002")
    p.form.w["size"].setValue(6)
    run_and_wait(qtbot, p.run_panel, p.run_demo)
    assert p.kpi["Identidad hallada (1:N)"].v.text() == "Persona_0"
    assert p.kpi["Verificación 1:1"].v.text() == "VERIFICADA"
    assert p.stages.rowCount() == 6 and p.topk.rowCount() >= 1


def test_detection_demo_toggles_and_unavailable(win, qtbot):
    win.navigate(5)
    p = win.pages[5]
    assert p.cat.count() >= 2
    run_and_wait(qtbot, p.run_panel, p.run_demo)
    assert "TP 1" in p.stats["mtcnn"].text() and "FP 1" in p.stats["mtcnn"].text()
    assert "no disponible" in p.stats["mediapipe"].text() and "Error de inferencia" in p.stats["retinaface"].text()
    for k in ("gt", "pred", "lm", "conf", "ids"):
        p.opt[k].toggle()                                         # redibuja sin reejecutar
    h = run_and_wait(qtbot, p.run_panel, p.batch_buttons["Experimento (50 imágenes)"].click)
    assert p.result_view.badge.text() == "Parcial"                # detector no disponible / errores => parcial


def test_security_tabs(win, qtbot):
    win.navigate(6)
    p = win.pages[6]
    p.access.ref.select("Persona_0", "Persona_0_0001"), p.access.test.select("Persona_0", "Persona_0_0002")
    run_and_wait(qtbot, p.access.run_panel, p.access.run_demo)
    assert "PERMITIDO" in p.access.decision.text()
    p.access.test.select("Persona_1", "Persona_1_0001")
    run_and_wait(qtbot, p.access.run_panel, p.access.run_demo)
    assert "DENEGADO" in p.access.decision.text() and "identidad" in p.access.reason.text()
    sp = p.spoof
    sp.cls.setCurrentText("spoof")
    run_and_wait(qtbot, sp.run_panel, sp.run_one)
    assert sp.kpi["Predicción"].v.text() == "spoof" and sp.kpi["Resultado"].v.text() == "Correcto"
    h = run_and_wait(qtbot, sp.run_panel, sp.batch_btn.click)
    assert sp.inner.currentWidget() is sp.result_view and sp.result_view.badge.text() == "Completada"
    df = p.deepfake
    h2 = run_and_wait(qtbot, df.run_panel, df.batch_btn.click)
    s = json.loads((h2.path / "summary.json").read_text())
    assert "pad" not in s and "antispoofing" not in str(h2.path) and "deepfake" in str(h2.path)


def test_cancel_keeps_partial_results(qtbot, tmp_path, lfw_root, wider_root, spoof_root, deepfake_root):
    s = build_services(tmp_path, lfw_root, wider_root, spoof_root, deepfake_root, slow=True)
    w = MainWindow(s)
    qtbot.addWidget(w)
    w.navigate(2)
    p = w.pages[2]
    form = p.batch_forms["Experimento por pares"]
    form.w["n_pos"].setValue(10), form.w["n_neg"].setValue(10), form.w["use_cache"].setChecked(False)
    with qtbot.waitSignal(p.run_panel.finished, timeout=20000) as sig:
        p.batch_buttons["Experimento por pares"].click()
        qtbot.wait(400)
        assert p.run_panel.cancel_btn.isEnabled() and not p.batch_buttons["Experimento por pares"].isEnabled()
        p.run_panel.cancel()
    st = json.loads((sig.args[0].path / "status.json").read_text())["status"]
    assert st == "cancelled" and p.result_view.badge.text() == "Cancelada"
    assert p.batch_buttons["Experimento por pares"].isEnabled()
    w.close()


def test_close_while_running_does_not_hang(qtbot, tmp_path, lfw_root, wider_root, spoof_root, deepfake_root):
    s = build_services(tmp_path, lfw_root, wider_root, spoof_root, deepfake_root, slow=True)
    w = MainWindow(s)
    qtbot.addWidget(w)
    w.navigate(2)
    p = w.pages[2]
    p.run_panel.launch(lambda ctx: p.batch_forms and __import__("experiments.exp01_verification", fromlist=["x"]).run(
        ctx, s.dataset_path("lfw"), {"n_pos": 10, "n_neg": 10, "use_cache": False}))
    qtbot.wait(300)
    w.close()                                                     # cancela y espera
    assert not p.run_panel.running


def test_task_error_is_reported_not_crash(win, qtbot, no_modal_dialogs):
    p = win.pages[2]

    def boom(ctx):
        raise RuntimeError("fallo simulado")
    with qtbot.waitSignal(p.run_panel.failed, timeout=10000) as sig:
        p.run_panel.launch(boom)
    assert "fallo simulado" in sig.args[0] and no_modal_dialogs and p.run_panel.label.text() == "Error"


def test_datasets_page_filters_pairs_validation(win, qtbot, tmp_path):
    win.navigate(1)
    d = win.pages[1]
    t = d.dtabs["lfw"]
    assert t.list.count() == 12
    t.filter.setCurrentText("Persona_1")
    assert t.list.count() == 3
    t.random_pick()
    assert "Persona_1" in t.info.text()
    t.npos.setValue(5), t.nneg.setValue(5)
    t.gen_pairs()
    assert t.gen.rowCount() == 10
    t.gen_triplets()
    assert t.gen.rowCount() == 5
    run_and_wait(qtbot, d.run_panel, d.validate)
    assert d.summary.rowCount() == 4 and (win.services.root / "outputs" / "dataset_validation.json").is_file()
    d.root.setText(str(tmp_path / "no_existe"))
    d.apply()                                                     # ruta inexistente: no se cae
    assert t.list.count() == 0


def test_results_center_lists_and_exports(win, qtbot, tmp_path, monkeypatch):
    win.navigate(2)
    p = win.pages[2]
    p.batch_forms["Experimento por pares"].w["n_pos"].setValue(4)
    run_and_wait(qtbot, p.run_panel, p.batch_buttons["Experimento por pares"].click)
    win.navigate(7)
    r = win.pages[7]
    assert r.table.rowCount() == 1
    r.table.selectRow(0)
    assert r.view.title.text().startswith("Ejecución ")
    dest = tmp_path / "x.zip"
    from PySide6.QtWidgets import QFileDialog
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(dest), ""))
    r.export_selected()
    assert dest.is_file()
    r.mod.setCurrentIndex(r.mod.findData("detection"))
    assert r.table.rowCount() == 0


def test_camera_unavailable_is_handled(qtbot, tmp_path):
    from ui.widgets.camera import CameraDialog
    d = CameraDialog(tmp_path, index=99)
    qtbot.addWidget(d)
    d.start()
    assert d.cap is None and "no disponible" in d.view.text() and d.start_btn.isEnabled()
    d.close()
