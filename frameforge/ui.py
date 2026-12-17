"""The FrameForge window: a queue of videos, the settings, and a before/after preview."""
import os
import sys
import threading
import time
import traceback

import cv2
import numpy as np
from PySide6.QtCore import QSettings, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView)

from . import __version__, cli, device, enlarge, models, paths, render, theme

ORG = "FrameForge"
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg", ".ts", ".mts", ".m2ts")
FPS_LIST = [24, 25, 30, 48, 50, 60, 72, 90, 120, 144]
SIZES = [("Keep the size", ("scale", 1.0)), ("2 times bigger", ("scale", 2.0)), ("3 times bigger", ("scale", 3.0)), ("4 times bigger", ("scale", 4.0)),
         ("Height 720 (HD)", ("height", 720)), ("Height 1080 (Full HD)", ("height", 1080)), ("Height 1440 (2K)", ("height", 1440)), ("Height 2160 (4K)", ("height", 2160))]


def to_qimage(img):
    rgb = np.ascontiguousarray(img[:, :, ::-1])
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def fmt_time(sec):
    if sec is None:
        return "working it out…"
    sec = int(sec)
    if sec >= 3600:
        return f"{sec // 3600} h {(sec % 3600) // 60} min"
    if sec >= 60:
        return f"{sec // 60} min {sec % 60} s"
    return f"{sec} s"


class CompareView(QWidget):
    def __init__(self):
        super().__init__()
        self.before = self.after = None
        self.pos = 0.5
        self.setMinimumSize(300, 240)

    def set_images(self, before, after):
        self.before = QPixmap.fromImage(to_qimage(before)) if before is not None else None
        self.after = QPixmap.fromImage(to_qimage(after)) if after is not None else None
        self.update()

    def _rect(self):
        pm = self.after or self.before
        if not pm:
            return 0, 0, 1, 1
        s = min((self.width() - 12) / pm.width(), (self.height() - 12) / pm.height())
        w, h = pm.width() * s, pm.height() * s
        return (self.width() - w) / 2, (self.height() - h) / 2, w, h

    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), self.palette().alternateBase())
        if not (self.before or self.after):
            p.setPen(self.palette().text().color())
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Select a video and press\n“Show before / after” to compare")
            return
        x, y, w, h = self._rect()
        cut = x + w * self.pos
        p.setClipRect(int(x), int(y), int(cut - x), int(h) + 1)
        p.drawPixmap(int(x), int(y), int(w), int(h), self.before)
        p.setClipRect(int(cut), int(y), int(x + w - cut) + 1, int(h) + 1)
        p.drawPixmap(int(x), int(y), int(w), int(h), self.after)
        p.setClipping(False)
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.drawLine(int(cut), int(y), int(cut), int(y + h))
        p.fillRect(int(x) + 4, int(y) + 4, 60, 20, QColor(0, 0, 0, 150))
        p.fillRect(int(x + w) - 56, int(y) + 4, 52, 20, QColor(0, 0, 0, 150))
        p.setPen(QColor(255, 255, 255))
        p.drawText(int(x) + 10, int(y) + 19, "Before")
        p.drawText(int(x + w) - 50, int(y) + 19, "After")

    def _move(self, e):
        x, _y, w, _h = self._rect()
        self.pos = min(1.0, max(0.0, (e.position().x() - x) / w))
        self.update()

    mousePressEvent = _move
    mouseMoveEvent = _move


class PreviewWorker(QThread):
    ready = Signal(object, object, str)

    def __init__(self, before, scale, model):
        super().__init__()
        self.before, self.scale, self.model = before, scale, model

    def run(self):
        try:
            self.ready.emit(self.before, enlarge.enlarge(self.before, self.scale, self.model), "")
        except Exception as e:
            self.ready.emit(self.before, None, str(e))


class DeviceWorker(QThread):
    """Works out which graphics card to use and how fast it is (a few seconds to a minute), without freezing the window."""
    done = Signal(object, object)           # report lines (or None), error text

    def __init__(self, kind, full_test):
        super().__init__()
        self.kind, self.full_test = kind, full_test

    def run(self):
        try:
            device.use(self.kind)
            lines = None
            if self.full_test:
                b, lines = device.test_cards(self.kind)
                lines = device.diagnose() + [""] + lines
            else:
                device.current()
            models.calibrate()
            if lines is not None:
                lines.append("")
                lines.append("Speed of the AI on this setup: " + ", ".join(f"{k}: {v:.1f} s per megapixel" for k, v in (device.calibration() or {}).get("enl", {}).items()))
            self.done.emit(lines, "")
        except Exception as e:
            self.done.emit(None, str(e))


class QueueWorker(QThread):
    row_status = Signal(int, str)
    row_progress = Signal(int, int, int, object)
    finished_all = Signal(int, int)           # done, failed

    def __init__(self, jobs):
        super().__init__()
        self.jobs = jobs                     # [(row, Job)]
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        ok = bad = 0
        for row, job in self.jobs:
            if self._stop:
                self.row_status.emit(row, "Stopped")
                continue
            self.row_status.emit(row, "Working…")
            try:
                n, enc = render.render(job, lambda d, t, e, r=row: self.row_progress.emit(r, d, t, e), lambda: self._stop)
                notes = device.pop_notes()
                where = device.current().describe() if (job.height or job.scale > 1.0 or job.fps or job.fps_factor > 1.0) else ""
                self.row_status.emit(row, f"Done ({enc}" + (f"; AI on {where}" if where and where != "the processor" else "") + ")" + ("  " + " ".join(notes) if notes else ""))
                ok += 1
            except enlarge.Cancelled:
                self.row_status.emit(row, "Stopped")
            except Exception as e:
                self.row_status.emit(row, f"Failed: {e}")
                bad += 1
        self.finished_all.emit(ok, bad)


class MainWindow(QMainWindow):
    COLS = ["Video", "What it is now", "What it will become", "Progress"]

    def __init__(self):
        super().__init__()
        self.settings = QSettings(ORG, ORG)
        self.setWindowTitle(f"FrameForge {__version__}")
        self.resize(1250, 780)
        self.setAcceptDrops(True)
        self.items = []                      # [{path, info, status}]
        self.worker = None
        self.pw = None
        self.dev_worker = None
        self.dev_again = False
        self.dev_again_full = False
        device.use(self.settings.value("device", "auto"))
        self._build()
        self._menus()
        QTimer.singleShot(400, lambda: self.check_device(False))

    # ------------------------------------------------------------------ layout
    def _build(self):
        s = self.settings
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(QLabel("<b>Videos to make</b> (add them or drop them here)"))
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hh.setStretchLastSection(True)
        for c, wd in enumerate((150, 170, 230)):
            self.table.setColumnWidth(c, wd)
        self.table.setWordWrap(True)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self.update_buttons)
        lv.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.b_add = QPushButton("Add videos…")
        self.b_add.clicked.connect(self.add_dialog)
        self.b_rm = QPushButton("Remove")
        self.b_rm.clicked.connect(self.remove)
        self.b_clear = QPushButton("Clear list")
        self.b_clear.clicked.connect(self.clear)
        for b in (self.b_add, self.b_rm, self.b_clear):
            row.addWidget(b)
        lv.addLayout(row)
        self.cmp = CompareView()
        lv.addWidget(self.cmp, 2)
        self.b_prev = QPushButton("Show before / after for the selected video")
        self.b_prev.clicked.connect(self.preview)
        lv.addWidget(self.b_prev)

        right = QWidget()
        rv = QVBoxLayout(right)
        box = QGroupBox("Picture size and smoothness")
        f = QFormLayout(box)
        self.size = QComboBox()
        for t, v in SIZES:
            self.size.addItem(t, v)
        self.size.setCurrentIndex(min(len(SIZES) - 1, max(0, s.value("size", 0, int))))
        self.size.currentIndexChanged.connect(self.changed)
        f.addRow("Size:", self.size)
        self.model = QComboBox()
        for m in models.present_enlargers():
            self.model.addItem(m.label, m.key)
            self.model.setItemData(self.model.count() - 1, m.about, Qt.ItemDataRole.ToolTipRole)
        self.model.setCurrentIndex(max(0, self.model.findData(s.value("model", "general"))))
        self.model.currentIndexChanged.connect(self.changed)
        f.addRow("Kind of video:", self.model)
        self.fps = QComboBox()
        self.fps.addItem("Keep the frame rate", ("factor", 1.0))
        if models.rife_present():
            for k in (2, 3, 4):
                self.fps.addItem(f"{k} times the frame rate", ("factor", float(k)))
            for v in FPS_LIST:
                self.fps.addItem(f"Make it {v} frames per second", ("fps", float(v)))
        else:
            self.fps.setToolTip("The AI for adding frames is not installed (see the README: the extra smoother download).")
        self.fps.setCurrentIndex(min(self.fps.count() - 1, max(0, s.value("fps", 0, int))))
        self.fps.currentIndexChanged.connect(self.changed)
        f.addRow("Frame rate:", self.fps)
        rv.addWidget(box)
        box = QGroupBox("Speed: where the AI runs")
        dv = QVBoxLayout(box)
        self.dev = QComboBox()
        for k in device.KINDS:
            self.dev.addItem(device.KIND_LABELS[k], k)
        self.dev.setCurrentIndex(max(0, self.dev.findData(device.wanted())))
        self.dev.currentIndexChanged.connect(self.device_changed)
        dv.addWidget(self.dev)
        self.dev_info = QLabel("")
        self.dev_info.setWordWrap(True)
        dv.addWidget(self.dev_info)
        self.b_test = QPushButton("Test my graphics card…")
        self.b_test.setToolTip("Tries every graphics card, measures how fast it is and shows what is missing, if anything.")
        self.b_test.clicked.connect(lambda: self.check_device(True))
        dv.addWidget(self.b_test)
        rv.addWidget(box)
        box = QGroupBox("Final render")
        f = QFormLayout(box)
        self.codec = QComboBox()
        self.codec.addItem("H.264 (plays everywhere)", "h264")
        self.codec.addItem("H.265 / HEVC (smaller files)", "h265")
        self.codec.setCurrentIndex(max(0, self.codec.findData(s.value("codec", "h264"))))
        f.addRow("Video format:", self.codec)
        self.quality = QComboBox()
        self.quality.addItem("High (bigger file)", "high")
        self.quality.addItem("Good", "good")
        self.quality.addItem("Small file", "small")
        self.quality.setCurrentIndex(max(0, self.quality.findData(s.value("quality", "good"))))
        f.addRow("Quality:", self.quality)
        self.cont = QComboBox()
        self.cont.addItem("MP4", "mp4")
        self.cont.addItem("MKV (keeps any sound format)", "mkv")
        self.cont.setCurrentIndex(max(0, self.cont.findData(s.value("container", "mp4"))))
        f.addRow("File type:", self.cont)
        self.hw = QCheckBox("Use the graphics card's video encoder if it works")
        self.hw.setChecked(s.value("hw", True, bool))
        self.hw.setToolTip("NVIDIA, AMD or Intel encoders are tried and checked first. If they fail, the processor is used.")
        f.addRow(self.hw)
        rv.addWidget(box)
        box = QGroupBox("Test first")
        f = QFormLayout(box)
        self.trial = QCheckBox("Only make a short test piece")
        self.trial.setChecked(s.value("trial", True, bool))
        self.trial.toggled.connect(self.changed)
        f.addRow(self.trial)
        self.t_start = QDoubleSpinBox()
        self.t_start.setRange(0, 100000)
        self.t_start.setDecimals(1)
        self.t_start.setSuffix(" s")
        self.t_start.setValue(s.value("t_start", 10.0, float))
        self.t_len = QDoubleSpinBox()
        self.t_len.setRange(0.5, 600)
        self.t_len.setDecimals(1)
        self.t_len.setSuffix(" s")
        self.t_len.setValue(s.value("t_len", 4.0, float))
        f.addRow("Start at:", self.t_start)
        f.addRow("Length:", self.t_len)
        rv.addWidget(box)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        rv.addWidget(self.note)
        rv.addStretch(1)
        row = QHBoxLayout()
        self.b_go = QPushButton("Start making them…")
        self.b_go.clicked.connect(self.start)
        self.b_stop = QPushButton("Stop")
        self.b_stop.clicked.connect(lambda: self.worker and self.worker.stop())
        self.b_stop.setVisible(False)
        row.addWidget(self.b_go, 1)
        row.addWidget(self.b_stop)
        rv.addLayout(row)
        sp = QSplitter()
        sp.addWidget(left)
        sp.addWidget(right)
        sp.setSizes([760, 420])
        root = QWidget()
        v = QVBoxLayout(root)
        v.addWidget(sp, 1)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        self.status = QLabel("Add one or more videos to start.")
        v.addWidget(self.bar)
        v.addWidget(self.status)
        self.setCentralWidget(root)

    def _menus(self):
        m = self.menuBar().addMenu("&File")
        a = QAction("Add videos…", self)
        a.triggered.connect(self.add_dialog)
        m.addAction(a)
        m.addSeparator()
        q = QAction("Quit", self)
        q.triggered.connect(self.close)
        m.addAction(q)
        theme.add_menu(self, self.settings)
        h = self.menuBar().addMenu("&Help")
        a = QAction("About FrameForge", self)
        a.triggered.connect(self.about)
        h.addAction(a)
        a = QAction("Open the folder with the crash log", self)
        a.triggered.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.app_home()))))
        h.addAction(a)

    def about(self):
        QMessageBox.information(self, "About FrameForge", f"FrameForge {__version__}\n\nMakes videos bigger and sharper and raises their frame rate.\nEverything runs on your computer; nothing is uploaded.\n\n"
                                "Not DLSS: NVIDIA's DLSS needs a game to feed it data. FrameForge uses openly licensed AI instead:\n" + "\n".join(m.licence for m in models.ENLARGERS[:1]) + "\n" + models.RIFE_LICENCE)

    # ------------------------------------------------------------------ list
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add([u.toLocalFile() for u in e.mimeData().urls()])

    def add_dialog(self):
        exts = " ".join("*" + x for x in VIDEO_EXTS)
        files, _ = QFileDialog.getOpenFileNames(self, "Choose videos", self.settings.value("last_dir", ""), f"Videos ({exts});;All files (*)")
        if files:
            self.settings.setValue("last_dir", os.path.dirname(files[0]))
            self.add(files)

    def add(self, files):
        bad = []
        have = {it["path"] for it in self.items}
        for f in files:
            if os.path.isdir(f):
                self.add([os.path.join(f, n) for n in sorted(os.listdir(f))])
                continue
            if not f.lower().endswith(VIDEO_EXTS) or f in have:
                continue
            try:
                info = render.probe(f)
            except Exception as e:
                bad.append(f"{os.path.basename(f)}: {e}")
                continue
            self.items.append({"path": f, "info": info})
            have.add(f)
        if bad:
            QMessageBox.warning(self, "Some files cannot be used", "\n".join(bad))
        self.refresh()

    def selected_rows(self):
        return sorted({i.row() for i in self.table.selectedIndexes()})

    def remove(self):
        if self.worker:
            return
        for r in reversed(self.selected_rows()):
            del self.items[r]
        self.refresh()

    def clear(self):
        if not self.worker:
            self.items.clear()
            self.refresh()

    # ------------------------------------------------------------------ settings -> jobs
    def size_args(self):
        kind, val = self.size.currentData()
        return {"height": int(val)} if kind == "height" else {"scale": float(val)}

    def fps_args(self):
        kind, val = self.fps.currentData()
        return {"fps": val} if kind == "fps" else {"fps_factor": val}

    def make_job(self, it, dst=None):
        start = 0.0
        limit = None
        if self.trial.isChecked():
            dur = it["info"].duration
            start = min(self.t_start.value(), max(0.0, dur - self.t_len.value())) if dur else 0.0
            limit = self.t_len.value()
        return render.Job(it["path"], dst or "", model=self.model.currentData(), codec=self.codec.currentData(), hardware=self.hw.isChecked(),
                          quality=self.quality.currentData(), start=start, limit=limit, device=self.dev.currentData(), **self.size_args(), **self.fps_args())

    def changed(self, *_):
        s = self.settings
        s.setValue("size", self.size.currentIndex())
        s.setValue("model", self.model.currentData())
        s.setValue("fps", self.fps.currentIndex())
        s.setValue("trial", self.trial.isChecked())
        self.refresh()

    # ------------------------------------------------------------------ graphics card
    def device_changed(self, *_):
        kind = self.dev.currentData()
        self.settings.setValue("device", kind)
        device.use(kind)
        self.check_device(False)
        self.refresh()

    def check_device(self, full):
        if self.dev_worker is not None:
            self.dev_again = True                      # run again when the current check ends (the choice may have changed)
            self.dev_again_full = self.dev_again_full or full
            return
        self.dev_info.setText("Checking the graphics card…" if not full else "Testing… this can take up to a minute.")
        self.b_test.setEnabled(False)
        self.dev_worker = DeviceWorker(self.dev.currentData(), full)
        self.dev_worker.done.connect(lambda lines, err, full=full: self.device_checked(lines, err, full))
        self.dev_worker.start()

    def device_checked(self, lines, err, full):
        self.dev_worker = None
        self.b_test.setEnabled(True)
        if err:
            self.dev_info.setText("The graphics card check failed: " + err)
        else:
            b = device.current()
            txt = "AI will run on: " + b.describe() + "."
            if not models.available_gpu():
                txt += " (No graphics-card support is installed: run install_gpu_nvidia.bat for NVIDIA, or install_gpu_amd.bat for AMD / Intel, then start FrameForge again.)"
            for n in device.pop_notes():
                txt += "\n" + n
            self.dev_info.setText(txt)
            if full and lines:
                box = QMessageBox(self)
                box.setWindowTitle("Graphics card test")
                box.setIcon(QMessageBox.Icon.Information)
                box.setText("\n".join(lines))
                box.exec()
        self.refresh()
        if self.dev_again:
            again_full, self.dev_again, self.dev_again_full = self.dev_again_full, False, False
            self.check_device(again_full)

    def describe(self, it):
        i = it["info"]
        now = f"{i.width} x {i.height}, {i.fps:.3g} fps, {fmt_time(i.duration) if i.duration else '?'}"
        try:
            p = render.plan(i, self.make_job(it))
            res = f"{p.out_w} x {p.out_h}, {float(p.out_fps):.3g} fps"
            if self.trial.isChecked():
                res += f" (test piece, {self.t_len.value():g} s)"
            est = render.estimate_seconds(i, p, self.make_job(it))
            if est:
                res += f"\nabout {fmt_time(est)} to make"
        except Exception as e:
            res = f"Can't do this one: {e}"
        return now, res

    def refresh(self):
        sel = self.selected_rows()
        self.table.setRowCount(len(self.items))
        for r, it in enumerate(self.items):
            now, res = self.describe(it)
            vals = [os.path.basename(it["path"]), now, res, it.get("status", "Waiting")]
            for c, v in enumerate(vals):
                cell = self.table.item(r, c)
                new = cell is None
                if new:
                    cell = QTableWidgetItem()
                cell.setText(v)
                cell.setToolTip(it["path"] if c == 0 else v)
                if new:
                    self.table.setItem(r, c, cell)
        self.table.resizeRowsToContents()
        for r in sel:
            if r < len(self.items):
                self.table.selectRow(r)
        warn = []
        if any(it["info"].hdr for it in self.items):
            warn.append("Some videos are HDR / 10-bit: they will be converted to ordinary colour and can look washed out.")
        if any(it["info"].variable_rate for it in self.items):
            warn.append("Some videos have a changing frame rate; the new video gets a steady one.")
        self.note.setText("\n".join(warn))
        self.update_buttons()

    def update_buttons(self):
        busy = self.worker is not None
        self.b_go.setEnabled(bool(self.items) and not busy)
        self.b_rm.setEnabled(bool(self.selected_rows()) and not busy)
        self.b_clear.setEnabled(bool(self.items) and not busy)
        self.b_prev.setEnabled(bool(self.selected_rows()) and self.pw is None)

    # ------------------------------------------------------------------ preview
    def preview(self):
        rows = self.selected_rows()
        if not rows or self.pw is not None:
            return
        it = self.items[rows[0]]
        try:
            fr = render.sample_frame(it["path"], (self.t_start.value() if self.trial.isChecked() else min(1.0, it["info"].duration / 2)))
        except Exception as e:
            QMessageBox.warning(self, "Preview", str(e))
            return
        h, w = fr.shape[:2]
        c = min(240, h, w)
        crop = np.ascontiguousarray(fr[(h - c) // 2:(h - c) // 2 + c, (w - c) // 2:(w - c) // 2 + c])
        kind, val = self.size.currentData()
        sc = 2.0 if (kind == "scale" and val == 1.0) else (min(4.0, val) if kind == "scale" else min(4.0, max(1.5, val / it["info"].height)))
        self.pw = PreviewWorker(crop, sc, self.model.currentData())
        self.pw.ready.connect(self.preview_ready)
        self.pw.finished.connect(lambda: (setattr(self, "pw", None), self.update_buttons()))
        self.update_buttons()
        self.pw.start()

    def preview_ready(self, before, after, err):
        if after is None:
            QMessageBox.warning(self, "Preview", err)
            return
        self.cmp.set_images(cv2.resize(before, (after.shape[1], after.shape[0]), interpolation=cv2.INTER_CUBIC), after)

    # ------------------------------------------------------------------ go
    def start(self):
        if not self.items or self.worker:
            return
        outdir = QFileDialog.getExistingDirectory(self, "Where should the new videos go?", self.settings.value("last_out", os.path.dirname(self.items[0]["path"])))
        if not outdir:
            return
        self.settings.setValue("last_out", outdir)
        for k, w in (("codec", self.codec.currentData()), ("quality", self.quality.currentData()), ("container", self.cont.currentData()), ("hw", self.hw.isChecked()),
                     ("t_start", self.t_start.value()), ("t_len", self.t_len.value())):
            self.settings.setValue(k, w)
        jobs, taken = [], []
        tag = "ff" + ("_try" if self.trial.isChecked() else "")
        for r, it in enumerate(self.items):
            try:
                dst = cli.out_name(it["path"], outdir, tag, self.cont.currentData(), taken)
                taken.append(dst)
                job = self.make_job(it, dst)
                render.plan(it["info"], job)
            except Exception as e:
                it["status"] = f"Failed: {e}"
                continue
            it["status"] = "Waiting"
            jobs.append((r, job))
        self.refresh()
        if not jobs:
            QMessageBox.warning(self, "Nothing to do", "None of the videos can be made with these settings.")
            return
        self.total = len(jobs)
        self.worker = QueueWorker(jobs)
        self.worker.row_status.connect(self.on_status)
        self.worker.row_progress.connect(self.on_progress)
        self.worker.finished_all.connect(lambda ok, bad, d=outdir: self.on_done(ok, bad, d))
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.setVisible(True)
        self.b_stop.setVisible(True)
        self.update_buttons()
        self.worker.start()

    def on_status(self, row, text):
        if row < len(self.items):
            self.items[row]["status"] = text
            cell = self.table.item(row, 3)
            if cell:
                cell.setText(text)

    def on_progress(self, row, done, total, eta):
        frac = done / max(1, total)
        cell = self.table.item(row, 3)
        if cell:
            cell.setText(f"{int(frac * 100)} %")
        self.bar.setValue(int(frac * 1000))
        self.status.setText(f"{os.path.basename(self.items[row]['path'])}: {done} of {total} pictures. About {fmt_time(eta)} left for this video.")

    def on_done(self, ok, bad, outdir):
        w, self.worker = self.worker, None
        if w:
            w.wait()
        self.bar.setVisible(False)
        self.b_stop.setVisible(False)
        self.update_buttons()
        self.status.setText(f"Finished: {ok} made" + (f", {bad} failed" if bad else "") + ".")
        QMessageBox.information(self, "Finished", f"{ok} video(s) made in:\n{outdir}" + (f"\n{bad} failed: see the list." if bad else ""))
        QDesktopServices.openUrl(QUrl.fromLocalFile(outdir))

    def closeEvent(self, e):
        for w in (self.worker, self.pw, self.dev_worker):
            if w is not None:
                if hasattr(w, "stop"):
                    w.stop()
                w.wait(60000)
        super().closeEvent(e)


def install_crash_log():
    import faulthandler
    log = paths.app_home() / "crash.log"
    try:
        faulthandler.enable(open(log, "a", buffering=1))
    except Exception:
        pass

    def report(kind, value, tb):
        text = "".join(traceback.format_exception(kind, value, tb))
        try:
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n{text}")
        except Exception:
            pass
        sys.stderr.write(text)
        try:
            if QApplication.instance() and threading.current_thread() is threading.main_thread():
                QMessageBox.critical(None, "FrameForge hit a problem", f"Something went wrong, but FrameForge is still running.\n\n{kind.__name__}: {value}\n\nDetails were saved in:\n{log}")
        except Exception:
            pass
    sys.excepthook = report
    threading.excepthook = lambda a: report(a.exc_type, a.exc_value, a.exc_traceback)
    return log


def run():
    app = QApplication(sys.argv)
    install_crash_log()
    theme.init(QSettings(ORG, ORG))
    w = MainWindow()
    w.show()
    return app.exec()
