import os
import time

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from frameforge import cli, theme, ui


def test_cli_names_do_not_overwrite_and_errors(tmp_path, pan_video):
    args = [pan_video, "-o", str(tmp_path), "--fps", "60", "--seconds", "0.3", "--cpu-encoder"]
    assert cli.main(args) == 0 and cli.main(args) == 0
    names = sorted(os.listdir(tmp_path))
    assert [n for n in names if n.endswith(".mp4") and "_ff_try" in n].__len__() == 2
    assert cli.main(["/no/such.mp4"]) == 2
    assert cli.main([pan_video, "-o", str(tmp_path), "--height", "5000"]) == 2


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    theme.init(QSettings("FFTest", "FFTest"))
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "/tmp/ff_qt_test")
    return a


def spin(app, cond, t=180):
    end = time.time() + t
    while not cond() and time.time() < end:
        app.processEvents()
        time.sleep(0.02)
    assert cond(), "timed out"


def pick(combo, want):
    for i in range(combo.count()):
        if combo.itemData(i) == want:
            combo.setCurrentIndex(i)
            return
    raise AssertionError(f"{want} not offered: {[combo.itemData(i) for i in range(combo.count())]}")


def window(tag, startup_check=False):
    if not startup_check:
        ui.QTimer.singleShot = staticmethod(lambda *a, **k: None)           # no automatic graphics-card check at start (the tests do it themselves)
    w = ui.MainWindow()
    w.settings = QSettings(f"{os.environ['FRAMEFORGE_HOME']}/s{tag}.ini", QSettings.Format.IniFormat)
    w.size.setCurrentIndex(0)
    pick(w.fps, ("factor", 1.0))
    return w


def test_queue_shows_before_and_after_and_rejects_junk(app, pan_video, tmp_path, monkeypatch):
    monkeypatch.setattr(ui.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    junk = tmp_path / "x.mp4"
    junk.write_bytes(b"not a video")
    w = window("1")
    w.add([pan_video, str(junk), str(tmp_path / "notes.txt")])
    assert len(w.items) == 1
    pick(w.fps, ("fps", 60.0))
    w.size.setCurrentIndex(5)                                               # height 1080 from 120 is more than 4x
    assert "Can't do this one" in w.table.item(0, 2).text()
    w.size.setCurrentIndex(0)
    assert "160 x 120, 60 fps" in w.table.item(0, 2).text() and "160 x 120, 30 fps" in w.table.item(0, 1).text()
    w.close()


def test_queue_runs_two_videos(app, pan_video, tmp_path, monkeypatch):
    monkeypatch.setattr(ui.QMessageBox, "warning", staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("a warning pop-up appeared"))))
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(ui.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(out)))
    monkeypatch.setattr(ui.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(ui.QDesktopServices, "openUrl", staticmethod(lambda *a, **k: True))
    w = window("2")
    w.add([pan_video])
    import shutil
    second = str(tmp_path / "second.mp4")
    shutil.copy(pan_video, second)
    w.add([second])
    pick(w.fps, ("factor", 2.0))
    w.hw.setChecked(False)
    w.t_start.setValue(0.0)
    w.t_len.setValue(0.4)
    w.start()
    spin(app, lambda: w.worker is None)
    made = sorted(os.listdir(out))
    assert len(made) == 2 and all(n.endswith(".mp4") for n in made)
    assert all(it["status"].startswith("Done") for it in w.items)
    w.close()


def test_preview_and_stop(app, pan_video, monkeypatch):
    monkeypatch.setattr(ui.QMessageBox, "warning", staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("a warning pop-up appeared"))))
    w = window("3")
    w.add([pan_video])
    w.table.selectRow(0)
    w.preview()
    spin(app, lambda: w.cmp.after is not None)
    w.close()


def test_graphics_card_panel_and_estimates(app, pan_video, monkeypatch):
    from frameforge import device, models
    ui.QMessageBox.exec = lambda self: 0                                     # the report pop-up
    monkeypatch.setattr(models, "present_enlargers", lambda: [models.BY_KEY["anime-fast"]])
    monkeypatch.setattr(models, "rife_present", lambda: False)
    w = window("5")
    w.add([pan_video])
    w.model.setCurrentIndex(w.model.findData("anime-fast"))
    w.size.setCurrentIndex(1)                                                # 2 times bigger
    assert "to make" not in w.table.item(0, 2).text()                        # nothing measured yet, so no time is promised
    pick(w.dev, "nvidia")                                                    # this computer has no NVIDIA support installed
    spin(app, lambda: w.dev_worker is None)
    assert "install_gpu_nvidia.bat" in w.dev_info.text() and "the processor" in w.dev_info.text()
    pick(w.dev, "auto")
    spin(app, lambda: w.dev_worker is None)
    w.b_test.click()                                                         # the full test, with the report
    spin(app, lambda: w.dev_worker is None and w.b_test.isEnabled())
    assert "AI will run on: the processor" in w.dev_info.text()
    assert "to make" in w.table.item(0, 2).text()                            # estimate from the measured speed
    assert w.make_job(w.items[0], "x.mp4").device == "auto"
    w.close()
