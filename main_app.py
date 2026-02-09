# ip_cam_gui_cuda_ai_rewrite.py
"""
Upgraded single-file Pro IP Camera app
- Combines original ip_cam_gui_cuda_ai.py logic with missing features and fixes
- Single-file runnable MVP with: camera source selector, threaded capture, AI worker,
  stable annotated-frame display, OpenCL/CUDA detection indicators, recording & snapshots.
Requirements:
    pip install pyqt5 opencv-python numpy mediapipe psutil
Optional:
    pip install pynvml pyopencl PyOpenGL
Run:
    python ip_cam_gui_cuda_ai_rewrite.py
"""

import sys
import os
import time
import queue
import traceback
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import psutil

from PyQt5 import QtCore, QtGui, QtWidgets

# ---------------------------
# Optional libraries detection
# ---------------------------
try:
    import mediapipe as mp
    MP_AVAILABLE = True
    mp_drawing = mp.solutions.drawing_utils
    mp_hands = mp.solutions.hands
    mp_face_mesh = mp.solutions.face_mesh
    mp_pose = mp.solutions.pose
except Exception:
    MP_AVAILABLE = False
    mp = None
    mp_drawing = mp_hands = mp_face_mesh = mp_pose = None

try:
    from pynvml import nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetUtilizationRates
    nvmlInit()
    NVML_AVAILABLE = True
except Exception:
    NVML_AVAILABLE = False

try:
    import pyopencl as cl
    OPENCL_AVAILABLE = True
except Exception:
    OPENCL_AVAILABLE = False

def cuda_available() -> bool:
    """Return True if OpenCV exposes cuda device(s). Safe (no crash)."""
    try:
        if not hasattr(cv2, "cuda"):
            return False
        if not hasattr(cv2.cuda, "getCudaEnabledDeviceCount"):
            return False
        n = int(cv2.cuda.getCudaEnabledDeviceCount())
        return n > 0
    except Exception:
        return False

CUDA_AVAILABLE = cuda_available()

# How long (seconds) to keep an annotated frame visible
DISPLAY_ANNOTATED_KEEP = 0.8  # seconds (0.5–1.0 is ideal)


# ---------------------------
# UI themes
# ---------------------------
THEMES = {
    "Light": """ QWidget { background: #f2f5f8; color: #222; font-family: 'Segoe UI', Arial; } """,
    "Dark":  """ QWidget { background: #0f1113; color: #e6eef8; font-family: 'Segoe UI', Arial; } """,
}

# ---------------------------
# Small dataclass for perf
# ---------------------------
@dataclass
class PerfStats:
    capture_fps: float = 0.0
    display_fps: float = 0.0
    ai_fps: float = 0.0
    cpu_percent: float = 0.0
    gpu_util: Optional[int] = None

# ---------------------------
# Capture thread (robust)
# ---------------------------
class VideoThread(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(np.ndarray, float)
    stats = QtCore.pyqtSignal(dict)
    error = QtCore.pyqtSignal(str)

    def __init__(self, source, want_w=640, want_h=480, want_fps=20, parent=None):
        super().__init__(parent)
        self.source = source
        self.want_w = want_w
        self.want_h = want_h
        self.want_fps = want_fps
        self._stop = False
        self.cap = None

    def set_source(self, source):
        self.source = source

    def stop(self):
        self._stop = True

    def open_capture(self) -> bool:
        src = self.source
        # normalize index
        src_idx = None
        try:
            if isinstance(src, str) and src.strip().isdigit():
                src_idx = int(src.strip())
            elif isinstance(src, (int, float)):
                src_idx = int(src)
        except Exception:
            src_idx = None

        backends = []
        if src_idx is not None:
            if hasattr(cv2, 'CAP_DSHOW'):
                backends.append(('dshow', cv2.CAP_DSHOW))
            if hasattr(cv2, 'CAP_MSMF'):
                backends.append(('msmf', cv2.CAP_MSMF))
            backends.append(('auto', None))
        else:
            if hasattr(cv2, 'CAP_FFMPEG'):
                backends.append(('ffmpeg', cv2.CAP_FFMPEG))
            backends.append(('auto', None))

        attempts = []
        for name, backend in backends:
            try:
                if backend is None:
                    cap = cv2.VideoCapture(src)
                else:
                    cap = cv2.VideoCapture(src, backend)
                if not cap or not cap.isOpened():
                    attempts.append(f"{name} open failed")
                    try:
                        if cap:
                            cap.release()
                    except Exception:
                        pass
                    continue
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.2)
                    ok2, _ = cap.read()
                    if not ok2:
                        attempts.append(f"{name} opened but read failed")
                        try: cap.release()
                        except Exception: pass
                        continue
                # set properties best-effort
                try:
                    if self.want_w: cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.want_w))
                    if self.want_h: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.want_h))
                    if self.want_fps: cap.set(cv2.CAP_PROP_FPS, float(self.want_fps))
                except Exception:
                    pass
                self.cap = cap
                return True
            except Exception as e:
                attempts.append(f"{name} exception: {e}")
                try:
                    if 'cap' in locals() and cap:
                        cap.release()
                except Exception:
                    pass
                continue

        if isinstance(src, str) and src.startswith("http"):
            hints = []
            if not src.endswith("/video"):
                hints.append(src.rstrip("/") + "/video")
            if '://' in src and '?' not in src:
                hints.append(src + "?dummy=1")
            attempts.extend(hints)

        self.error.emit("Unable to open capture: " + " | ".join(attempts[-6:]))
        return False

    def run(self):
        if not self.open_capture():
            return
        fps_counter = 0
        fps_time = time.time()
        while not self._stop:
            start = time.time()
            ok, frame = self.cap.read()
            ts = time.time()
            if not ok or frame is None:
                try:
                    if self.cap:
                        self.cap.release()
                except Exception:
                    pass
                time.sleep(0.5)
                if not self.open_capture():
                    time.sleep(1.0)
                continue
            # emit
            try:
                self.frame_ready.emit(frame, ts)
            except Exception:
                pass
            fps_counter += 1
            if time.time() - fps_time >= 1.0:
                self.stats.emit({'capture_fps': fps_counter})
                fps_counter = 0
                fps_time = time.time()
            elapsed = time.time() - start
            delay = max(0, (1.0 / max(1, self.want_fps)) - elapsed)
            if delay > 0:
                time.sleep(delay)
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass

# ---------------------------
# AIWorker (MediaPipe) thread
# ---------------------------
class AIWorker(QtCore.QThread):
    processed = QtCore.pyqtSignal(np.ndarray, dict)
    ready = QtCore.pyqtSignal()

    def __init__(self, quality='medium', use_cuda=False, ai_target=384, parent=None):
        super().__init__(parent)
        self.quality = quality
        self._quality_skip_map = {'low': 4, 'medium': 2, 'high': 1}
        self._skip = self._quality_skip_map.get(self.quality, 2)
        self.use_cuda = use_cuda and CUDA_AVAILABLE
        self.ai_target = ai_target
        self._q = queue.Queue(maxsize=2)
        self._stop = False

        # toggles
        self.enable_hands = False
        self.enable_face_mesh = False
        self.enable_pose = False
        self.enable_blink_snapshot = False
        self.enable_head_nod_zoom = False

        # mediapipe instances will be created in run()
        self.mp_hands = None
        self.mp_face = None
        self.mp_pose = None
        self._frame_count = 0

    def set_quality(self, q):
        self.quality = q
        self._skip = self._quality_skip_map.get(q, 2)

    def submit_frame(self, frame):
        try:
            if self._q.full():
                try:
                    self._q.get_nowait()
                except Exception:
                    pass
            self._q.put_nowait(frame.copy())
        except Exception:
            pass

    def stop(self):
        self._stop = True
        try:
            if not self._q.full():
                self._q.put_nowait(np.zeros((1,1,3), dtype=np.uint8))
        except Exception:
            pass
        time.sleep(0.1)

    def run(self):
        if not MP_AVAILABLE:
            self.ready.emit()
            return

        # instantiate MediaPipe objects in this thread context
        try:
            self.mp_hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1)
        except Exception:
            self.mp_hands = None
        try:
            self.mp_face = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
        except Exception:
            self.mp_face = None
        try:
            self.mp_pose = mp_pose.Pose(static_image_mode=False, model_complexity=1)
        except Exception:
            self.mp_pose = None

        self.ready.emit()
        last_blink_time = 0
        last_head_y = None

        while not self._stop:
            try:
                frame = self._q.get(timeout=0.25)
            except queue.Empty:
                continue
            self._frame_count += 1
            # frame skipping logic: don't emit processed=False frames; simply skip
            if (self._frame_count % self._skip) != 0:
                continue

            stats = {}
            annotated = frame.copy()
            h, w = frame.shape[:2]

            # determine AI resize target
            target = 512 if self.quality == 'high' else 384 if self.quality == 'medium' else 256
            scale = target / max(h, w)
            if scale < 1.0:
                ai_w = int(w * scale); ai_h = int(h * scale)
                try:
                    if self.use_cuda and CUDA_AVAILABLE and hasattr(cv2.cuda, 'GpuMat'):
                        g = cv2.cuda_GpuMat()
                        g.upload(frame)
                        g = cv2.cuda.resize(g, (ai_w, ai_h))
                        ai_frame = g.download()
                    else:
                        ai_frame = cv2.resize(frame, (ai_w, ai_h))
                except Exception:
                    ai_frame = cv2.resize(frame, (ai_w, ai_h))
            else:
                ai_frame = frame.copy()
                ai_h, ai_w = ai_frame.shape[:2]

            # convert to RGB for mediapipe
            frame_rgb = cv2.cvtColor(ai_frame, cv2.COLOR_BGR2RGB)

            processed_flag = False
            try:
                # Hands
                if self.enable_hands and self.mp_hands:
                    res = self.mp_hands.process(frame_rgb)
                    if res and res.multi_hand_landmarks:
                        processed_flag = True
                        stats['hands'] = len(res.multi_hand_landmarks or [])
                        # draw landmarks onto annotated (drawing_utils uses normalized coords, so drawing on original size is fine)
                        for hl in res.multi_hand_landmarks:
                            mp_drawing.draw_landmarks(annotated, hl, mp_hands.HAND_CONNECTIONS)
                # Face
                if self.enable_face_mesh and self.mp_face:
                    fres = self.mp_face.process(frame_rgb)
                    if fres and fres.multi_face_landmarks:
                        processed_flag = True
                        stats['face'] = True
                        for fl in fres.multi_face_landmarks:
                            mp_drawing.draw_landmarks(annotated, fl, mp_face_mesh.FACEMESH_TESSELATION)
                        # blink heuristic (approximate) - conservative trigger
                        if self.enable_blink_snapshot:
                            fl0 = fres.multi_face_landmarks[0]
                            # pick a couple of eye landmarks to approximate opening
                            idxs_left = [33, 160, 158, 133]  # sample indices
                            idxs_right = [362, 385, 387, 263]
                            left_y = [fl0.landmark[i].y for i in idxs_left if i < len(fl0.landmark)]
                            right_y = [fl0.landmark[i].y for i in idxs_right if i < len(fl0.landmark)]
                            if left_y and right_y:
                                l_open = max(left_y) - min(left_y)
                                r_open = max(right_y) - min(right_y)
                                if (l_open + r_open) / 2.0 < 0.003:
                                    now = time.time()
                                    if now - last_blink_time > 1.0:
                                        last_blink_time = now
                                        stats['blink_snapshot'] = True
                # Pose
                if self.enable_pose and self.mp_pose:
                    pres = self.mp_pose.process(frame_rgb)
                    if pres and pres.pose_landmarks:
                        processed_flag = True
                        stats['pose'] = True
                        mp_drawing.draw_landmarks(annotated, pres.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                        if self.enable_head_nod_zoom and pres.pose_landmarks and len(pres.pose_landmarks.landmark) > 0:
                            nose = pres.pose_landmarks.landmark[0]
                            ny = nose.y
                            if last_head_y is not None:
                                dy = ny - last_head_y
                                if abs(dy) > 0.02:
                                    stats['head_nod'] = dy
                            last_head_y = ny
            except Exception as e:
                stats['error'] = str(e)

            if processed_flag:
                stats['processed'] = True
                self.processed.emit(annotated, stats)
            # otherwise do nothing (do not emit processed=False frames)

        # cleanup
        try:
            if self.mp_hands: self.mp_hands.close()
            if self.mp_face: self.mp_face.close()
            if self.mp_pose: self.mp_pose.close()
        except Exception:
            pass

# ---------------------------
# Simple Frame Renderer (QLabel fallback)
# ---------------------------
class FrameRenderer(QtWidgets.QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background: #000; border-radius:8px;")
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setScaledContents(True)

    def show_frame(self, bgr_frame: np.ndarray):
        if bgr_frame is None:
            return
        try:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            bytes_per_line = ch * w
            qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
            pix = QtGui.QPixmap.fromImage(qimg)
            scaled = pix.scaled(self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
            self.setPixmap(scaled)
        except Exception:
            pass

# ---------------------------
# Main GUI Window
# ---------------------------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ProIPCam — Integrated")
        self.resize(1280, 820)

        # internal
        self.video_thread: Optional[VideoThread] = None
        self.ai_worker: Optional[AIWorker] = None
        self.current_frame = None
        self.last_raw_frame = None
        self.current_annotated = None
        self.last_annotated_ts = 0.0
        self.last_display_ts = 0.0
        self.display_fps_counter = 0
        self.display_fps_time = time.time()
        self.display_fps = 0
        self.capture_fps = 0
        self.recording = False
        self.writer_raw = None
        self.writer_annot = None
        self.perf = PerfStats()
        self.zoom = 1.0

        # central layout
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QVBoxLayout(central)

        # top controls: source selector
        top = QtWidgets.QHBoxLayout()
        main_layout.addLayout(top)
        top.addWidget(QtWidgets.QLabel("Source type:"))
        self.src_type = QtWidgets.QComboBox()
        self.src_type.addItems(["Local Camera", "Network Stream (URL)", "Video File"])
        top.addWidget(self.src_type)

        # source inputs
        self.src_index = QtWidgets.QSpinBox(); self.src_index.setMinimum(0); self.src_index.setValue(0)
        self.src_url = QtWidgets.QLineEdit("rtsp://")
        self.src_file_btn = QtWidgets.QPushButton("Select File...")
        self.src_file_label = QtWidgets.QLabel("<none>")
        top.addWidget(QtWidgets.QLabel("Index:")); top.addWidget(self.src_index)
        top.addWidget(QtWidgets.QLabel("URL:")); top.addWidget(self.src_url)
        top.addWidget(self.src_file_btn); top.addWidget(self.src_file_label)

        # connect/disconnect
        self.btn_connect = QtWidgets.QPushButton("Connect"); self.btn_connect.clicked.connect(self.on_connect)
        self.btn_disconnect = QtWidgets.QPushButton("Disconnect"); self.btn_disconnect.clicked.connect(self.on_disconnect); self.btn_disconnect.setEnabled(False)
        top.addWidget(self.btn_connect); top.addWidget(self.btn_disconnect)

        # theme
        top.addStretch()
        top.addWidget(QtWidgets.QLabel("Theme:"))
        self.theme = QtWidgets.QComboBox(); self.theme.addItems(list(THEMES.keys())); self.theme.currentTextChanged.connect(self.apply_theme)
        top.addWidget(self.theme)
        self.apply_theme(self.theme.currentText())

        # main content
        content = QtWidgets.QHBoxLayout()
        main_layout.addLayout(content, stretch=1)

        # video widget
        self.video_widget = FrameRenderer()
        content.addWidget(self.video_widget, stretch=3)

        # side controls
        side = QtWidgets.QVBoxLayout()
        content.addLayout(side, stretch=1)

        # capture group
        cap_group = QtWidgets.QGroupBox("Capture/AI")
        cg = QtWidgets.QFormLayout(cap_group)
        self.res_combo = QtWidgets.QComboBox(); self.res_combo.addItems(["320x240","640x360","640x480","1280x720","1920x1080"]); self.res_combo.setCurrentText("640x480")
        self.fps_spin = QtWidgets.QSpinBox(); self.fps_spin.setRange(5,60); self.fps_spin.setValue(20)
        self.ai_quality = QtWidgets.QComboBox(); self.ai_quality.addItems(["low","medium","high"]); self.ai_quality.setCurrentText("medium")
        cg.addRow("Resolution:", self.res_combo); cg.addRow("Target FPS:", self.fps_spin); cg.addRow("AI Quality:", self.ai_quality)
        side.addWidget(cap_group)

        # AI toggles
        ai_group = QtWidgets.QGroupBox("AI Models")
        al = QtWidgets.QVBoxLayout(ai_group)
        self.chk_ai = QtWidgets.QCheckBox("Enable AI pipeline"); self.chk_ai.setChecked(True)
        self.chk_hands = QtWidgets.QCheckBox("Hands"); self.chk_hands.setChecked(True)
        self.chk_face = QtWidgets.QCheckBox("Face Mesh")
        self.chk_pose = QtWidgets.QCheckBox("Pose")
        self.chk_blink = QtWidgets.QCheckBox("Blink -> Snapshot")
        self.chk_headnod = QtWidgets.QCheckBox("Head-nod -> Zoom")
        al.addWidget(self.chk_ai); al.addWidget(self.chk_hands); al.addWidget(self.chk_face); al.addWidget(self.chk_pose); al.addWidget(self.chk_blink); al.addWidget(self.chk_headnod)
        side.addWidget(ai_group)

        # overlay & hardware status
        hw_group = QtWidgets.QGroupBox("Overlay / HW")
        hl = QtWidgets.QFormLayout(hw_group)
        self.chk_overlay = QtWidgets.QCheckBox("Show overlay"); self.chk_overlay.setChecked(True)
        self.chk_auto_overlay = QtWidgets.QCheckBox("Auto-enable overlay when AI on"); self.chk_auto_overlay.setChecked(True)
        self.lbl_hw = QtWidgets.QLabel(f"CUDA: {'Yes' if CUDA_AVAILABLE else 'No'} | OpenCL: {'Yes' if OPENCL_AVAILABLE else 'No'}")
        hl.addRow(self.chk_overlay); hl.addRow(self.chk_auto_overlay); hl.addRow(self.lbl_hw)
        side.addWidget(hw_group)

        # actions
        act = QtWidgets.QHBoxLayout()
        self.btn_snap = QtWidgets.QPushButton("Snapshot"); self.btn_snap.clicked.connect(self.take_snapshot)
        self.btn_record = QtWidgets.QPushButton("Start Recording"); self.btn_record.clicked.connect(self.toggle_recording)
        act.addWidget(self.btn_snap); act.addWidget(self.btn_record)
        side.addLayout(act)

        # performance
        self.lbl_status = QtWidgets.QLabel("Status: Idle")
        self.lbl_perf = QtWidgets.QLabel("Perf: -")
        side.addWidget(self.lbl_status); side.addWidget(self.lbl_perf)
        side.addStretch()

        # connect signals
        self.src_type.currentIndexChanged.connect(self._on_source_type_changed)
        self.src_file_btn.clicked.connect(self._pick_file)
        self.ai_quality.currentTextChanged.connect(self._on_ai_quality_changed)
        self.chk_hands.stateChanged.connect(self._on_model_toggle)
        self.chk_face.stateChanged.connect(self._on_model_toggle)
        self.chk_pose.stateChanged.connect(self._on_model_toggle)
        self.chk_ai.stateChanged.connect(self._on_ai_toggle)
        self.chk_auto_overlay.stateChanged.connect(self._on_auto_overlay_changed)

        # UI timer
        self.ui_timer = QtCore.QTimer()
        self.ui_timer.timeout.connect(self._ui_update)
        self.ui_timer.start(500)

        # display FPS counters
        self.last_display_ts = 0.0
        self.last_annotated_display = 0.0

    # ---------- UI helpers ----------
    def apply_theme(self, name):
        self.setStyleSheet(THEMES.get(name, ""))

    def _pick_file(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select video file", os.getcwd(), "Videos (*.mp4 *.avi *.mkv *.mov)")
        if fn:
            self.src_file_label.setText(Path(fn).name); self.src_file_label.setToolTip(fn)

    def _on_source_type_changed(self, idx):
        t = self.src_type.currentText()
        self.src_index.setVisible(t == "Local Camera")
        self.src_url.setVisible(t == "Network Stream (URL)")
        self.src_file_btn.setVisible(t == "Video File")
        self.src_file_label.setVisible(t == "Video File")

    def _selected_source(self) -> str:
        t = self.src_type.currentText()
        if t == "Local Camera":
            return str(int(self.src_index.value()))
        if t == "Network Stream (URL)":
            return self.src_url.text().strip()
        if t == "Video File":
            tt = self.src_file_label.toolTip()
            return tt if tt else self.src_file_label.text()
        return "0"

    # ---------- connect/disconnect ----------
    def on_connect(self):
        src = self._selected_source()
        res = self.res_combo.currentText().split('x')
        want_w, want_h = int(res[0]), int(res[1])
        fps = int(self.fps_spin.value())
        self.lbl_status.setText(f"Connecting to {src} ...")

        # disconnect existing
        self.on_disconnect()

        # start capture
        self.video_thread = VideoThread(src, want_w=want_w, want_h=want_h, want_fps=fps)
        self.video_thread.frame_ready.connect(self._on_frame)
        self.video_thread.stats.connect(self._on_stats)
        self.video_thread.error.connect(self._on_error)
        self.video_thread.start()

        # start AI worker
        use_cuda = False  # keep CPU-first; user may expand later
        self.ai_worker = AIWorker(quality=self.ai_quality.currentText(), use_cuda=use_cuda, ai_target=384)
        self.ai_worker.enable_hands = self.chk_hands.isChecked()
        self.ai_worker.enable_face_mesh = self.chk_face.isChecked()
        self.ai_worker.enable_pose = self.chk_pose.isChecked()
        self.ai_worker.enable_blink_snapshot = self.chk_blink.isChecked()
        self.ai_worker.enable_head_nod_zoom = self.chk_headnod.isChecked()
        self.ai_worker.processed.connect(self._on_ai_processed)
        self.ai_worker.start()

        self.btn_connect.setEnabled(False); self.btn_disconnect.setEnabled(True)
        self.lbl_status.setText(f"Connected: {src}")

    def on_disconnect(self):
        if self.video_thread:
            try:
                self.video_thread.stop(); self.video_thread.wait(1000)
            except Exception:
                pass
            self.video_thread = None
        if self.ai_worker:
            try:
                self.ai_worker.stop(); self.ai_worker.wait(1000)
            except Exception:
                pass
            self.ai_worker = None
        self.btn_connect.setEnabled(True); self.btn_disconnect.setEnabled(False)
        self.lbl_status.setText("Disconnected")
        self.video_widget.clear()

    def _on_error(self, msg):
        QtWidgets.QMessageBox.critical(self, "Capture error", str(msg))
        self.on_disconnect()

    def _on_stats(self, s):
        self.capture_fps = s.get('capture_fps', getattr(self, 'capture_fps', 0))

    # ---------- capture -> display policy ----------
    def _on_frame(self, frame, ts):
        self.current_frame = frame
        self.last_raw_frame = frame.copy()
        # send to AI if enabled
        if self.ai_worker and self.chk_ai.isChecked():
            try:
                self.ai_worker.submit_frame(frame)
            except Exception:
                pass

        now = time.time()
        # prefer recent annotated frame (avoid overwrite)
        if self.current_annotated is not None and (now - self.last_annotated_ts) < DISPLAY_ANNOTATED_KEEP:
            # annotated handler already displayed it; skip raw update
            return

        # rate limit raw display by target FPS
        if now - self.last_display_ts >= (1.0 / max(1, int(self.fps_spin.value()))):
            self.video_widget.show_frame(frame)
            self.last_display_ts = now
            self.display_fps_counter += 1

    # ---------- AI results ----------
    def _on_ai_processed(self, annotated_frame, stats):
        # ensure AI pipeline still intended
        if not self.chk_ai.isChecked():
            return
        # auto-enable overlay if requested
        if self.chk_auto_overlay.isChecked():
            self.chk_overlay.setChecked(True)
        # store and display annotated immediately
        self.current_annotated = annotated_frame
        self.last_annotated_ts = time.time()
        if self.chk_overlay.isChecked():
            try:
                self.video_widget.show_frame(annotated_frame)
                self.last_display_ts = time.time()
            except Exception:
                pass
        # snapshot on blink
        if stats.get('blink_snapshot'):
            try:
                self._save_snapshot(annotated_frame)
            except Exception:
                pass
        # head-nod handling (example: adjust zoom)
        if stats.get('head_nod') is not None and self.chk_headnod.isChecked():
            dy = stats['head_nod']
            if abs(dy) > 0.02:
                self.zoom = max(1.0, min(1.6, getattr(self, 'zoom', 1.0) + (0.1 if dy < 0 else -0.1)))

    # ---------- snapshot / recording ----------
    def _save_snapshot(self, frame=None):
        if frame is None:
            frame = self.current_annotated or self.current_frame
        if frame is None:
            self.statusBar().showMessage("No frame to save", 2000)
            return
        folder = Path.cwd() / "snapshots"; folder.mkdir(exist_ok=True)
        fname = folder / f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(str(fname), frame)
        self.statusBar().showMessage(f"Snapshot saved: {fname}", 3000)

    def take_snapshot(self):
        self._save_snapshot(None)

    def toggle_recording(self):
        if not self.recording:
            folder = Path.cwd() / "records"; folder.mkdir(exist_ok=True)
            fname = folder / f"record_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
            w, h = [int(x) for x in self.res_combo.currentText().split('x')]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer_raw = cv2.VideoWriter(str(fname), fourcc, float(self.fps_spin.value()), (w, h))
            if not self.writer_raw.isOpened():
                QtWidgets.QMessageBox.critical(self, "Record", "Failed to open writer")
                self.writer_raw = None
                return
            # also open annotated writer if desired (same file suffix with _annot)
            fname_ann = folder / f"record_annot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
            self.writer_annot = cv2.VideoWriter(str(fname_ann), fourcc, float(self.fps_spin.value()), (w, h))
            self.recording = True
            self.btn_record.setText("Stop Recording")
            self.statusBar().showMessage(f"Recording: {fname}", 3000)
        else:
            try:
                if self.writer_raw:
                    self.writer_raw.release()
                if self.writer_annot:
                    self.writer_annot.release()
            except Exception:
                pass
            self.writer_raw = None; self.writer_annot = None
            self.recording = False; self.btn_record.setText("Start Recording")
            self.statusBar().showMessage("Recording stopped", 2000)

    # ---------- UI events ----------
    def _on_ai_quality_changed(self, q):
        if self.ai_worker:
            self.ai_worker.set_quality(q)

    def _on_model_toggle(self, state):
        if self.ai_worker:
            self.ai_worker.enable_hands = self.chk_hands.isChecked()
            self.ai_worker.enable_face_mesh = self.chk_face.isChecked()
            self.ai_worker.enable_pose = self.chk_pose.isChecked()
        if self.chk_auto_overlay.isChecked() and (self.chk_hands.isChecked() or self.chk_face.isChecked() or self.chk_pose.isChecked()):
            self.chk_overlay.setChecked(True)

    def _on_ai_toggle(self, state):
        if not self.chk_ai.isChecked():
            self.current_annotated = None

    def _on_auto_overlay_changed(self, state):
        if self.chk_auto_overlay.isChecked():
            if self.chk_hands.isChecked() or self.chk_face.isChecked() or self.chk_pose.isChecked():
                self.chk_overlay.setChecked(True)

    def _ui_update(self):
        # cpu
        self.perf.cpu_percent = psutil.cpu_percent()
        if NVML_AVAILABLE:
            try:
                h = nvmlDeviceGetHandleByIndex(0)
                util = nvmlDeviceGetUtilizationRates(h)
                self.perf.gpu_util = util.gpu
            except Exception:
                self.perf.gpu_util = None
        # update display FPS
        if time.time() - self.display_fps_time >= 1.0:
            self.display_fps = self.display_fps_counter
            self.display_fps_counter = 0
            self.display_fps_time = time.time()
        self.lbl_perf.setText(f"CapFPS: {getattr(self,'capture_fps',0):.0f} | DispFPS: {self.display_fps:.0f} | CPU: {self.perf.cpu_percent:.0f}% | GPU: {self.perf.gpu_util if self.perf.gpu_util is not None else 'N/A'}")
        # if recording, write last_raw_frame and last_annotated to files
        if self.recording:
            try:
                w, h = [int(x) for x in self.res_combo.currentText().split('x')]
                if self.writer_raw and self.last_raw_frame is not None:
                    out = cv2.resize(self.last_raw_frame, (w, h))
                    self.writer_raw.write(out)
                if self.writer_annot and self.current_annotated is not None:
                    out2 = cv2.resize(self.current_annotated, (w, h))
                    self.writer_annot.write(out2)
            except Exception:
                pass

# ---------------------------
# Entry point
# ---------------------------
def main():
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
