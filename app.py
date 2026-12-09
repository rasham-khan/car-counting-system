from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageTk
from ultralytics import YOLO


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR if (APP_DIR / "Yolo-Weights").is_dir() else APP_DIR.parent
DEFAULT_MODEL = PROJECT_DIR / "Yolo-Weights" / "yolo11m.pt"
COUNT_BY_LINE = "Line crossings"
COUNT_ALL_VEHICLES = "Whole video (all vehicles)"
VEHICLE_TRACKER = APP_DIR / "trackers" / "botsort_vehicles.yaml"
MODEL_PRESETS = {
    "YOLO26s — latest recommended": PROJECT_DIR / "Yolo-Weights" / "yolo26s.pt",
    "YOLO11n — fastest": PROJECT_DIR / "Yolo-Weights" / "yolo11n.pt",
    "YOLO11s — fast": PROJECT_DIR / "Yolo-Weights" / "yolo11s.pt",
    "YOLO11m — balanced": PROJECT_DIR / "Yolo-Weights" / "yolo11m.pt",
    "YOLO11l — high accuracy": PROJECT_DIR / "Yolo-Weights" / "yolo11l.pt",
    "YOLO12n — lightweight": PROJECT_DIR / "Yolo-Weights" / "yolo12n.pt",
    "YOLOv8x — maximum legacy accuracy": PROJECT_DIR / "Yolo-Weights" / "yolov8x.pt",
    "Custom model": None,
}
TRACKER_PROFILES = {
    "ByteTrack — fast": APP_DIR / "trackers" / "bytetrack_fast.yaml",
    "ByteTrack — balanced": APP_DIR / "trackers" / "bytetrack_balanced.yaml",
    "ByteTrack — crowded roads": APP_DIR / "trackers" / "bytetrack_crowded.yaml",
    "BoT-SORT — quality": APP_DIR / "trackers" / "botsort_quality.yaml",
    "BoT-SORT — moving camera": APP_DIR / "trackers" / "botsort_moving_camera.yaml",
}
# Saudi-road reporting categories mapped to the classes available in the
# pretrained COCO detector. A Saudi-specific custom model can replace this
# mapping later to separate sedan, SUV, pickup and van individually.
VEHICLE_CLASSES = {
    1: "Bicycle",
    2: "Light Vehicle",
    3: "Motorcycle",
    5: "Bus / Minibus",
    7: "Heavy Truck",
}
COLORS = {
    "Bicycle": (255, 220, 0),
    "Light Vehicle": (40, 180, 255),
    "Motorcycle": (255, 100, 30),
    "Bus / Minibus": (40, 60, 255),
    "Heavy Truck": (180, 60, 255),
}


def video_time(seconds):
    minutes, milliseconds = divmod(round(seconds * 1000), 60_000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{milliseconds // 1000:02}.{milliseconds % 1000:03}"


def sidebar_width(height):
    return max(240, round(height * 0.48)) // 2 * 2



@lru_cache(maxsize=48)
def sidebar_font(size, bold=False):
    for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold
                 else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow 10.0 does not accept a size.
        return ImageFont.load_default()


@lru_cache(maxsize=4)
def sidebar_background(width, height):
    top = np.array((23, 51, 75))
    bottom = np.array((10, 20, 35))
    blend = np.linspace(0, 1, height)[:, None]
    colors = (top + blend * (bottom - top)).astype(np.uint8)
    return Image.fromarray(np.repeat(colors[:, None, :], width, axis=1))

def side_of_line(point, a, b):
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def crosses_segment(previous, current, a, b):
    old_side = side_of_line(previous, a, b)
    new_side = side_of_line(current, a, b)
    if old_side == 0 or new_side == 0 or old_side * new_side >= 0:
        return None
    dx, dy = b[0] - a[0], b[1] - a[1]
    length_sq = dx * dx + dy * dy
    if not length_sq:
        return None
    t = ((current[0] - a[0]) * dx + (current[1] - a[1]) * dy) / length_sq
    if not -0.08 <= t <= 1.08:
        return None
    return "A→B" if old_side < 0 < new_side else "B→A"


class TrafficCounterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Multi-Road AI Traffic Counter")
        self.root.geometry("1450x900")
        self.root.minsize(1050, 680)

        self.cap = None
        self.model = None
        self.writer = None
        self.source_path = None
        self.source_frame = None
        self.display_frame = None
        self.running = False
        self.paused = False
        self.after_id = None
        self.frame_number = 0
        self.total_frames = 0
        self.fps = 30.0
        self.started_at = 0.0

        self.mask_polygons = []
        self.draft_points = []
        self.lines = []
        self.line_draft = []
        self.edit_mode = tk.StringVar(value="none")
        self.previous_centers = {}
        self.track_class_votes = defaultdict(lambda: defaultdict(float))
        self.counted = set()
        self.counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self.last_road_by_track = {}
        self.transitions = defaultdict(lambda: defaultdict(int))
        self.detections = {}
        self.crossings = []
        self.last_rows = []
        self.sidebar_key = None
        self.sidebar_panel = None

        self.count_mode_var = tk.StringVar(value=COUNT_BY_LINE)
        self.model_var = tk.StringVar(value=str(DEFAULT_MODEL))
        self.model_preset_var = tk.StringVar(value="YOLO11m — balanced")
        self.device_var = tk.StringVar(value="auto")
        self.tracker_var = tk.StringVar(value="ByteTrack — balanced")
        self.conf_var = tk.DoubleVar(value=0.35)
        self.iou_var = tk.DoubleVar(value=0.50)
        self.imgsz_var = tk.IntVar(value=640)
        self.export_var = tk.BooleanVar(value=False)
        self.minibus_correction_var = tk.BooleanVar(value=True)
        self.minibus_ratio_var = tk.DoubleVar(value=2.20)
        self.status_var = tk.StringVar(value="Open a video to begin")
        self.progress_var = tk.DoubleVar(value=0)

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_ui(self):
        toolbar = ttk.Frame(self.root, padding=7)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Open Video", command=self.open_video).pack(side="left", padx=2)
        ttk.Button(toolbar, text="Start", command=self.start).pack(side="left", padx=2)
        ttk.Button(toolbar, text="Pause/Resume", command=self.toggle_pause).pack(side="left", padx=2)
        ttk.Button(toolbar, text="Stop", command=self.stop).pack(side="left", padx=2)
        ttk.Separator(toolbar, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Button(toolbar, text="Save Project", command=self.save_project).pack(side="left", padx=2)
        ttk.Button(toolbar, text="Load Project", command=self.load_project).pack(side="left", padx=2)
        ttk.Button(toolbar, text="Export CSV", command=self.export_csv).pack(side="left", padx=2)
        self.export_events_button = ttk.Button(toolbar, command=self.export_crossings_csv)
        self.export_events_button.pack(side="left", padx=2)
        ttk.Label(toolbar, text="Counting mode").pack(side="left", padx=(10, 4))
        self.count_mode_selector = ttk.Combobox(
            toolbar, textvariable=self.count_mode_var,
            values=(COUNT_BY_LINE, COUNT_ALL_VEHICLES), state="readonly", width=25,
        )
        self.count_mode_selector.pack(side="left")
        self.count_mode_selector.bind("<<ComboboxSelected>>", self.change_count_mode)

        main = ttk.Panedwindow(self.root, orient="horizontal")
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main, padding=5)
        right = ttk.Frame(main, padding=8, width=340)
        main.add(left, weight=5)
        main.add(right, weight=1)

        self.canvas = tk.Canvas(left, bg="#111820", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.canvas_click)
        self.canvas.bind("<Button-3>", lambda _e: self.finish_polygon())
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.root.bind("<Return>", lambda _e: self.finish_polygon())
        self.root.bind("<Escape>", lambda _e: self.cancel_draft())

        source_box = ttk.LabelFrame(right, text="Model and inference", padding=8)
        source_box.pack(fill="x", pady=(0, 8))
        ttk.Label(source_box, text="Model preset").grid(row=0, column=0, sticky="w")
        model_combo = ttk.Combobox(source_box, textvariable=self.model_preset_var, values=tuple(MODEL_PRESETS), state="readonly", width=28)
        model_combo.grid(row=1, column=0, columnspan=2, sticky="ew", pady=3)
        model_combo.bind("<<ComboboxSelected>>", self.select_model_preset)
        ttk.Entry(source_box, textvariable=self.model_var).grid(row=2, column=0, sticky="ew", pady=3)
        ttk.Button(source_box, text="Browse", command=self.choose_model).grid(row=2, column=1, padx=(4, 0))
        ttk.Button(source_box, text="Apply / Reload Model", command=self.apply_model).grid(row=3, column=0, columnspan=2, sticky="ew", pady=(2, 6))
        ttk.Label(source_box, text="Device").grid(row=4, column=0, sticky="w")
        ttk.Combobox(source_box, textvariable=self.device_var, values=("auto", "cpu", "gpu"), state="readonly", width=12).grid(row=5, column=0, sticky="w")
        ttk.Label(source_box, text="Tracker quality profile").grid(row=4, column=1, sticky="w")
        self.tracker_selector = ttk.Combobox(
            source_box, textvariable=self.tracker_var, values=tuple(TRACKER_PROFILES),
            state="readonly", width=25,
        )
        self.tracker_selector.grid(row=5, column=1, sticky="w")
        self.vehicle_tracker_label = ttk.Label(source_box, text="BoT-SORT with re-identification")
        self.vehicle_tracker_label.grid(row=5, column=1, sticky="w")
        ttk.Label(source_box, text="Confidence").grid(row=6, column=0, sticky="w", pady=(7, 0))
        ttk.Spinbox(source_box, from_=0.05, to=0.95, increment=0.05, textvariable=self.conf_var, width=8).grid(row=7, column=0, sticky="w")
        ttk.Label(source_box, text="IoU").grid(row=6, column=1, sticky="w", pady=(7, 0))
        ttk.Spinbox(source_box, from_=0.1, to=0.95, increment=0.05, textvariable=self.iou_var, width=8).grid(row=7, column=1, sticky="w")
        ttk.Label(source_box, text="Image size").grid(row=8, column=0, sticky="w", pady=(7, 0))
        ttk.Combobox(source_box, textvariable=self.imgsz_var, values=(416, 512, 640, 768, 960), state="readonly", width=10).grid(row=9, column=0, sticky="w")
        ttk.Checkbutton(source_box, text="Save annotated MP4", variable=self.export_var).grid(row=9, column=1, sticky="w")
        ttk.Checkbutton(source_box, text="Correct compact trucks to minibus", variable=self.minibus_correction_var).grid(row=10, column=0, columnspan=2, sticky="w", pady=(7, 0))
        ttk.Label(source_box, text="Minibus max width/height ratio").grid(row=11, column=0, sticky="w", pady=(4, 0))
        ttk.Spinbox(source_box, from_=1.20, to=3.50, increment=0.05, textvariable=self.minibus_ratio_var, width=8).grid(row=11, column=1, sticky="w")
        source_box.columnconfigure(0, weight=1)

        draw_box = ttk.LabelFrame(right, text="Road setup", padding=8)
        draw_box.pack(fill="x", pady=(0, 8))
        ttk.Radiobutton(draw_box, text="Navigate", variable=self.edit_mode, value="none").grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(draw_box, text="Draw mask polygon", variable=self.edit_mode, value="mask").grid(row=1, column=0, sticky="w")
        ttk.Radiobutton(draw_box, text="Draw counting line", variable=self.edit_mode, value="line").grid(row=2, column=0, sticky="w")
        ttk.Button(draw_box, text="Finish polygon", command=self.finish_polygon).grid(row=3, column=0, sticky="ew", pady=(6, 2))
        ttk.Button(draw_box, text="Undo current point", command=self.undo_last).grid(row=4, column=0, sticky="ew", pady=2)
        ttk.Button(draw_box, text="Remove last mask", command=self.remove_last_mask).grid(row=5, column=0, sticky="ew", pady=2)
        ttk.Button(draw_box, text="Remove last line", command=self.remove_last_line).grid(row=6, column=0, sticky="ew", pady=2)
        ttk.Button(draw_box, text="Clear all masks", command=self.clear_masks).grid(row=7, column=0, sticky="ew", pady=2)
        ttk.Button(draw_box, text="Clear all lines", command=self.clear_lines).grid(row=8, column=0, sticky="ew", pady=2)
        ttk.Label(draw_box, text="Mask: click 3+ points, then Enter/right-click.\nLine: click its two endpoints.", foreground="#555").grid(row=9, column=0, sticky="w", pady=(7, 0))

        count_box = ttk.LabelFrame(right, text="Live counts", padding=5)
        count_box.pack(fill="both", expand=True)
        tabs = ttk.Notebook(count_box)
        tabs.pack(fill="both", expand=True)
        counts_tab, transitions_tab = ttk.Frame(tabs), ttk.Frame(tabs)
        tabs.add(counts_tab, text="Line crossings")
        tabs.add(transitions_tab, text="Road to road")
        self.tree = ttk.Treeview(counts_tab, columns=("road", "direction", "type", "count"), show="headings", height=14)
        for key, title, width in (("road", "Road", 90), ("direction", "Direction", 65), ("type", "Vehicle", 80), ("count", "Count", 55)):
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, anchor="center")
        self.tree.pack(fill="both", expand=True)
        self.transition_tree = ttk.Treeview(transitions_tab, columns=("from", "to", "type", "count"), show="headings", height=14)
        for key, title, width in (("from", "From road", 90), ("to", "To road", 90), ("type", "Vehicle", 90), ("count", "Count", 55)):
            self.transition_tree.heading(key, text=title)
            self.transition_tree.column(key, width=width, anchor="center")
        self.transition_tree.pack(fill="both", expand=True)
        self.update_count_mode_controls()
        self.update_count_table()

        bottom = ttk.Frame(self.root, padding=(8, 4))
        bottom.pack(fill="x")
        ttk.Progressbar(bottom, variable=self.progress_var, maximum=100).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ttk.Label(bottom, textvariable=self.status_var).pack(side="right")

    def counts_whole_video(self):
        return self.count_mode_var.get() == COUNT_ALL_VEHICLES

    def update_count_mode_controls(self):
        whole_video = self.counts_whole_video()
        if whole_video:
            self.tracker_selector.grid_remove()
            self.vehicle_tracker_label.grid()
        else:
            self.vehicle_tracker_label.grid_remove()
            self.tracker_selector.grid()
        self.tree.configure(displaycolumns=("type", "count") if whole_video else "#all")
        self.export_events_button.configure(
            text="Export Vehicle Tracks CSV" if whole_video else "Export Crossings CSV"
        )

    def change_count_mode(self, _event=None):
        self.update_count_mode_controls()
        self.clear_results()
        if self.source_frame is not None:
            self.display_frame = self.source_frame.copy()
        self.redraw()
        self.status_var.set(f"{self.count_mode_var.get()} selected. Start to count from the beginning.")

    def choose_model(self):
        path = filedialog.askopenfilename(title="Select YOLO weights", filetypes=[("PyTorch weights", "*.pt"), ("All files", "*.*")])
        if path:
            self.model_var.set(path)
            self.model_preset_var.set("Custom model")

    def select_model_preset(self, _event=None):
        model_path = MODEL_PRESETS.get(self.model_preset_var.get())
        if model_path is not None:
            self.model_var.set(str(model_path))

    def apply_model(self):
        """Validate and load a changed model without starting video processing."""
        try:
            model_path = Path(self.model_var.get()).expanduser().resolve()
            if not model_path.exists():
                raise FileNotFoundError(f"Model not found: {model_path}")
            if self.running:
                self.stop(reset_video=False)
            device = self.resolve_device()
            self.model = YOLO(str(model_path))
            self.model.to("cuda:0" if device == 0 else "cpu")
            device_name = torch.cuda.get_device_name(0) if device == 0 else "CPU"
            self.status_var.set(f"Loaded {model_path.name} on {device_name}; click Start to process")
        except Exception as exc:
            messagebox.showerror("Model error", str(exc))

    def open_video(self):
        path = filedialog.askopenfilename(title="Open traffic video", filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.m4v"), ("All files", "*.*")])
        if path:
            self.load_video(path)

    def load_video(self, path):
        self.stop(reset_video=False)
        cap = cv2.VideoCapture(str(path))
        ok, frame = cap.read()
        if not ok:
            cap.release()
            messagebox.showerror("Video error", f"Could not read:\n{path}")
            return False
        if self.cap:
            self.cap.release()
        self.cap = cap
        self.source_path = Path(path)
        self.source_frame = frame
        self.display_frame = frame.copy()
        self.frame_number = 0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.clear_results()
        self.status_var.set(f"Loaded {self.source_path.name} — draw masks and counting lines")
        self.redraw()
        return True

    def resolve_device(self):
        requested = self.device_var.get()
        if requested == "gpu" and not torch.cuda.is_available():
            raise RuntimeError(
                "GPU requested, but CUDA PyTorch is not installed. Close the app and run "
                "Install-GPU-Support.bat, or select CPU/Auto."
            )
        use_gpu = requested == "gpu" or (requested == "auto" and torch.cuda.is_available())
        return 0 if use_gpu else "cpu"

    def start(self):
        if not self.source_path:
            messagebox.showwarning("No video", "Open a video first.")
            return
        if not self.counts_whole_video() and not self.lines:
            messagebox.showwarning("No counting lines", "Draw at least one counting line first.")
            return
        self.stop(reset_video=False)
        try:
            device = self.resolve_device()
            model_path = Path(self.model_var.get()).expanduser()
            if not model_path.exists():
                raise FileNotFoundError(f"Model not found: {model_path}")
            self.model = YOLO(str(model_path))
            self.model.to("cuda:0" if device == 0 else "cpu")
            if self.cap:
                self.cap.release()
            self.cap = cv2.VideoCapture(str(self.source_path))
            self.clear_results()
            self.frame_number = 0
            self.started_at = time.perf_counter()
            self.running = True
            self.count_mode_selector.configure(state="disabled")
            self.paused = False
            self._open_writer()
            label = torch.cuda.get_device_name(0) if device == 0 else "CPU"
            self.status_var.set(f"Running on {label}")
            self.process_next_frame()
        except Exception as exc:
            self.stop(reset_video=False)
            messagebox.showerror("Cannot start", str(exc))

    def _open_writer(self):
        if not self.export_var.get():
            return
        suffix = "_vehicles_counted" if self.counts_whole_video() else "_counted"
        output = self.source_path.with_name(f"{self.source_path.stem}{suffix}.mp4")
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                      (width + sidebar_width(height), height))
        if not self.writer.isOpened():
            self.writer = None
            raise RuntimeError(f"Could not create output video: {output}")

    def create_masked_frame(self, frame):
        if not self.mask_polygons:
            return frame
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        for polygon in self.mask_polygons:
            cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 255)
        return cv2.bitwise_and(frame, frame, mask=mask)

    def process_next_frame(self):
        if not self.running:
            return
        if self.paused:
            self.after_id = self.root.after(40, self.process_next_frame)
            return
        ok, frame = self.cap.read()
        if not ok:
            self.stop(reset_video=False)
            self.status_var.set("Finished — counts are ready to export")
            return
        self.frame_number += 1
        position_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        seconds = (self.frame_number - 1) / self.fps
        if self.frame_number > 1 and math.isfinite(position_ms) and position_ms > 0:
            seconds = position_ms / 1000
        timestamp = {"frame": self.frame_number, "seconds": round(seconds, 3)}
        whole_video = self.counts_whole_video()
        inference_frame = frame if whole_video else self.create_masked_frame(frame)
        tracker = VEHICLE_TRACKER if whole_video else TRACKER_PROFILES.get(
            self.tracker_var.get(), self.tracker_var.get()
        )
        try:
            result = self.model.track(
                inference_frame,
                persist=True,
                tracker=str(tracker),
                classes=list(VEHICLE_CLASSES),
                conf=float(self.conf_var.get()),
                iou=float(self.iou_var.get()),
                imgsz=int(self.imgsz_var.get()),
                device=self.resolve_device(),
                verbose=False,
            )[0]
            annotated = frame.copy()
            active_ids = set()
            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.int().cpu().tolist()
                ids = result.boxes.id.int().cpu().tolist()
                classes = result.boxes.cls.int().cpu().tolist()
                confidences = result.boxes.conf.cpu().tolist()
                for box, track_id, class_id, confidence in zip(boxes, ids, classes, confidences):
                    if whole_video and class_id not in VEHICLE_CLASSES:
                        continue
                    active_ids.add(track_id)
                    x1, y1, x2, y2 = box
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    vehicle = VEHICLE_CLASSES[class_id] if whole_video else self.classify_vehicle(track_id, class_id, confidence, box)
                    if track_id not in self.detections:
                        self.detections[track_id] = {
                            "track_id": track_id,
                            "vehicle_type": vehicle,
                            **timestamp,
                        }
                    color = COLORS.get(vehicle, (255, 255, 255))
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    box_label = f"Vehicle #{track_id}" if whole_video else f"{vehicle} #{track_id} {confidence:.2f}"
                    cv2.putText(annotated, box_label, (x1, max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                    cv2.circle(annotated, center, 4, color, -1)
                    if whole_video:
                        continue
                    previous = self.previous_centers.get(track_id)
                    if previous:
                        for index, line in enumerate(self.lines):
                            direction = crosses_segment(previous, center, tuple(line["a"]), tuple(line["b"]))
                            event_key = (index, track_id)
                            if direction and event_key not in self.counted:
                                self.counted.add(event_key)
                                self.counts[line["name"]][direction][vehicle] += 1
                                self.crossings.append({
                                    "track_id": track_id,
                                    "vehicle_type": vehicle,
                                    "road": line["name"],
                                    "direction": direction,
                                    **timestamp,
                                })
                                previous_road = self.last_road_by_track.get(track_id)
                                if previous_road and previous_road != line["name"]:
                                    self.transitions[(previous_road, line["name"])][vehicle] += 1
                                self.last_road_by_track[track_id] = line["name"]
                    self.previous_centers[track_id] = center
            if self.frame_number % 90 == 0:
                self.previous_centers = {key: value for key, value in self.previous_centers.items() if key in active_ids}
                self.track_class_votes = defaultdict(
                    lambda: defaultdict(float),
                    {key: value for key, value in self.track_class_votes.items() if key in active_ids},
                )
            # Keep a clean cached frame. Masks and lines are composited only for
            # presentation, so deleting an overlay removes it immediately even
            # while processing is paused or already stopped.
            self.display_frame = annotated
            self.source_frame = frame
            if self.writer:
                export_frame = annotated.copy()
                self.draw_overlays(export_frame)
                self.writer.write(self.append_count_sidebar(export_frame))
            self.update_count_table()
            self.progress_var.set(100 * self.frame_number / max(1, self.total_frames))
            elapsed = max(0.001, time.perf_counter() - self.started_at)
            self.status_var.set(f"Frame {self.frame_number}/{self.total_frames} | {self.frame_number / elapsed:.1f} processing FPS")
            self.redraw()
        except Exception as exc:
            self.stop(reset_video=False)
            messagebox.showerror("Processing error", str(exc))
            return
        self.after_id = self.root.after(1, self.process_next_frame)

    def classify_vehicle(self, track_id, class_id, confidence, box):
        """Stabilize classes over time and correct common minibus/truck errors.

        COCO has no minibus class. Bus evidence from any frame is accumulated
        for the whole track. For truck-only tracks, a configurable compact-body
        rule separates likely minibuses from long heavy-truck profiles.
        """
        votes = self.track_class_votes[track_id]
        votes[class_id] += float(confidence)

        bus_score = votes.get(5, 0.0)
        truck_score = votes.get(7, 0.0)
        if class_id in (5, 7) or bus_score or truck_score:
            # A bus prediction is particularly useful evidence because YOLO
            # commonly alternates bus/truck labels for the same minibus.
            if bus_score >= max(0.35, truck_score * 0.35):
                return "Bus / Minibus"
            if self.minibus_correction_var.get() and truck_score > 0:
                x1, y1, x2, y2 = box
                aspect_ratio = max(1, x2 - x1) / max(1, y2 - y1)
                if aspect_ratio <= float(self.minibus_ratio_var.get()):
                    return "Bus / Minibus"
            return "Heavy Truck"

        # Confidence-weighted voting prevents car/motorcycle labels from
        # flickering on the same tracked object.
        stable_class = max(votes, key=votes.get)
        return VEHICLE_CLASSES.get(stable_class, str(stable_class))

    def draw_overlays(self, frame):
        if self.counts_whole_video():
            return
        overlay = frame.copy()
        for polygon in self.mask_polygons:
            points = np.asarray(polygon, dtype=np.int32)
            cv2.fillPoly(overlay, [points], (40, 180, 80))
            cv2.polylines(frame, [points], True, (40, 255, 120), 2)
        cv2.addWeighted(overlay, 0.13, frame, 0.87, 0, frame)
        for line in self.lines:
            a, b = tuple(line["a"]), tuple(line["b"])
            cv2.line(frame, a, b, (0, 255, 255), 3)
            cv2.putText(frame, line["name"], (a[0], max(20, a[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    def append_count_sidebar(self, frame):
        height = frame.shape[0]
        width = sidebar_width(height)
        whole_video = self.counts_whole_video()
        if whole_video:
            by_vehicle, by_road = {}, {}
            latest = next(reversed(self.detections.values()), None)
            vehicle_total = len(self.detections)
        else:
            by_vehicle = dict.fromkeys(VEHICLE_CLASSES.values(), 0)
            by_road = dict.fromkeys((line["name"] for line in self.lines), 0)
            for road, directions in self.counts.items():
                for vehicles in directions.values():
                    by_road[road] = by_road.get(road, 0) + sum(vehicles.values())
                    for vehicle, count in vehicles.items():
                        by_vehicle[vehicle] = by_vehicle.get(vehicle, 0) + count
            latest = self.crossings[-1] if self.crossings else None
            vehicle_total = None
        key = (height, tuple(by_vehicle.items()), tuple(by_road.items()), latest, vehicle_total)
        if key != self.sidebar_key:
            panel = self.draw_count_sidebar(width, height, by_vehicle, by_road, latest, vehicle_total)
            self.sidebar_panel = cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)
            self.sidebar_key = key
        return np.hstack((frame, self.sidebar_panel))

    @staticmethod
    def draw_count_sidebar(width, height, by_vehicle, by_road, latest, vehicle_total=None):
        panel = sidebar_background(width, height).copy()
        draw = ImageDraw.Draw(panel)
        if height < 32:
            return panel

        margin = max(2, round(min(width * 0.06, height * 0.022)))
        left, right = margin, width - margin - 1
        padding = margin
        text_left, text_right = left + padding, right - padding
        text_width = text_right - text_left
        columns = (("Vehicle type", list(by_vehicle.items())),
                   ("By road", list(by_road.items()) or [("No counting lines", None)]))
        extra_rows = 4 if latest else 0
        total_rows = sum(len(rows) + 1 for _, rows in columns) + extra_rows
        hero_height = max(4, min(round(height * 0.16), height - 5 * margin - 6))
        available = height - hero_height - margin * (4 + bool(latest))
        # Keep small or busy frames legible. The live table and CSV retain all road details.
        min_row_height = max(8, round(width * 0.043))
        row_limit = max(1, available // min_row_height - len(by_vehicle) - 2 - extra_rows)
        road_rows = columns[1][1]
        if len(road_rows) > row_limit:
            visible = row_limit - 1
            road_rows[visible:] = [(f"+ {len(road_rows) - visible} more roads", None)]
            total_rows = len(by_vehicle) + len(road_rows) + 2 + extra_rows

        row_height = max(1, min(round(width * 0.105), available // total_rows))
        body = sidebar_font(max(1, round(row_height * 0.64)))
        bold = sidebar_font(max(1, round(row_height * 0.64)), True)
        ink, muted, accent = "#F4F8FC", "#C0D0E1", "#7CE8DE"

        def label(value, x, y, font, color, limit, anchor="lm"):
            value = str(value)
            if font.getlength(value) > limit:
                suffix = "?"
                if font.getlength(suffix) > limit:
                    return
                low, high = 0, len(value)
                while low < high:
                    middle = (low + high + 1) // 2
                    if font.getlength(value[:middle] + suffix) <= limit:
                        low = middle
                    else:
                        high = middle - 1
                value = value[:low] + suffix
            draw.text((x, y), value, font=font, fill=color, anchor=anchor)

        def card(y, size, fill):
            draw.rounded_rectangle(
                (left, y, right, y + size - 1),
                radius=min(margin, size // 2), fill=fill, outline="#36516A",
            )

        y = margin
        card(y, hero_height, "#183C53")
        title = sidebar_font(max(1, min(round(hero_height * 0.23), round(width * 0.055))), True)
        total = f"{sum(by_road.values()) if vehicle_total is None else vehicle_total:,}"
        total_size = max(1, round(hero_height * 0.48))
        figure = sidebar_font(total_size, True)
        if figure.getlength(total) > text_width:
            figure = sidebar_font(max(1, int(total_size * text_width / figure.getlength(total))), True)
        heading = "TOTAL CROSSINGS" if vehicle_total is None else "TOTAL VEHICLES"
        label(heading, text_left, y + round(hero_height * 0.25), title, accent, text_width)
        label(total, text_left, y + round(hero_height * 0.66), figure, ink, text_width)
        y += hero_height + margin
        if vehicle_total is not None:
            card(y, row_height * 2, "#12263B")
            label("Last count", text_left, y + row_height // 2, bold, accent, text_width)
            last_time = video_time(latest["seconds"]) if latest else "Awaiting first vehicle"
            label(last_time, text_left, y + row_height * 3 // 2, body, ink, text_width)
            return panel

        counts = [f"{count:,}" for _, rows in columns for _, count in rows if count is not None]
        count_width = min(round(text_width * 0.48), max((bold.getlength(count) for count in counts), default=0))
        for heading, rows in columns:
            card(y, row_height * (len(rows) + 1), "#12263B")
            label(heading, text_left, y + row_height // 2, bold, accent, text_width)
            y += row_height
            for name, count in rows:
                draw.line((text_left, y, text_right, y), fill="#2A4158")
                center = y + row_height // 2
                label(name, text_left, center, body, ink, text_width - count_width - padding)
                if count is not None:
                    value = f"{count:,}"
                    size = max(1, round(row_height * 0.64))
                    if bold.getlength(value) > count_width:
                        size = max(1, int(size * count_width / bold.getlength(value)))
                    label(value, text_right, center, sidebar_font(size, True), ink, count_width, "rm")
                y += row_height
            y += margin

        if latest:
            card(y, row_height * extra_rows, "#12263B")
            label("Latest crossing", text_left, y + row_height // 2, bold, accent, text_width)
            label(video_time(latest["seconds"]), text_left, y + row_height * 3 // 2, body, muted, text_width)
            label(latest["vehicle_type"], text_left, y + row_height * 5 // 2, body, ink, text_width)
            label(latest["road"], text_left, y + row_height * 7 // 2, body, ink, text_width)
        return panel

    def toggle_pause(self):
        if self.running:
            self.paused = not self.paused
            self.status_var.set("Paused" if self.paused else "Resuming")

    def stop(self, reset_video=True):
        self.running = False
        self.count_mode_selector.configure(state="readonly")
        self.paused = False
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.writer:
            self.writer.release()
            self.writer = None
        if reset_video and self.cap:
            self.cap.release()

    def canvas_click(self, event):
        point = self.canvas_to_source(event.x, event.y)
        if point is None:
            return
        if self.counts_whole_video():
            return
        mode = self.edit_mode.get()
        if mode == "mask":
            self.draft_points.append(point)
        elif mode == "line":
            self.line_draft.append(point)
            if len(self.line_draft) == 2:
                default = f"Road {len(self.lines) + 1}"
                name = simpledialog.askstring("Counting line", "Road/lane name:", initialvalue=default, parent=self.root) or default
                self.lines.append({"name": name, "a": self.line_draft[0], "b": self.line_draft[1]})
                self.line_draft = []
        self.redraw()

    def finish_polygon(self):
        if len(self.draft_points) >= 3:
            self.mask_polygons.append(self.draft_points[:])
        self.draft_points = []
        self.redraw()

    def cancel_draft(self):
        self.draft_points = []
        self.line_draft = []
        self.redraw()

    def undo_last(self):
        if self.edit_mode.get() == "mask":
            if self.draft_points:
                self.draft_points.pop()
        elif self.edit_mode.get() == "line":
            if self.line_draft:
                self.line_draft.pop()
        self.redraw()

    def remove_last_mask(self):
        self.draft_points.clear()
        if self.mask_polygons:
            self.mask_polygons.pop()
            self.status_var.set("Removed the last mask polygon")
        self.redraw()

    def remove_last_line(self):
        self.line_draft.clear()
        if self.lines:
            removed_index = len(self.lines) - 1
            removed = self.lines.pop()
            self.counts.pop(removed["name"], None)
            self.crossings = [event for event in self.crossings if event["road"] != removed["name"]]
            self.counted = {event for event in self.counted if event[0] != removed_index}
            self.update_count_table()
            self.status_var.set(f"Removed counting line: {removed['name']}")
        self.redraw()

    def clear_masks(self):
        self.mask_polygons.clear()
        self.draft_points.clear()
        self.redraw()

    def clear_lines(self):
        self.lines.clear()
        self.line_draft.clear()
        self.counted.clear()
        self.counts.clear()
        self.transitions.clear()
        self.last_road_by_track.clear()
        self.crossings.clear()
        self.update_count_table()
        self.redraw()

    def display_geometry(self):
        if self.display_frame is None and self.source_frame is None:
            return None
        frame = self.display_frame if self.display_frame is not None else self.source_frame
        height, width = frame.shape[:2]
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        composite_width = width + sidebar_width(height)
        scale = min(canvas_width / composite_width, canvas_height / height)
        shown_width, shown_height = max(1, int(width * scale)), max(1, int(height * scale))
        return frame, scale, (canvas_width - int(composite_width * scale)) // 2, (canvas_height - shown_height) // 2, shown_width, shown_height

    def canvas_to_source(self, x, y):
        geometry = self.display_geometry()
        if not geometry:
            return None
        frame, scale, offset_x, offset_y, shown_width, shown_height = geometry
        if not (offset_x <= x < offset_x + shown_width and offset_y <= y < offset_y + shown_height):
            return None
        source_x = int((x - offset_x) / scale)
        source_y = int((y - offset_y) / scale)
        height, width = frame.shape[:2]
        return [min(width - 1, source_x), min(height - 1, source_y)]

    def redraw(self):
        geometry = self.display_geometry()
        if not geometry:
            return
        frame, scale, offset_x, offset_y, shown_width, shown_height = geometry
        preview = frame.copy()
        self.draw_overlays(preview)
        preview = self.append_count_sidebar(preview)
        rgb = cv2.cvtColor(cv2.resize(preview, (max(shown_width, int(preview.shape[1] * scale)), shown_height)), cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(offset_x, offset_y, anchor="nw", image=self.photo)
        if self.counts_whole_video():
            return

        def canvas_point(point):
            return offset_x + point[0] * scale, offset_y + point[1] * scale

        if self.draft_points:
            coords = [coordinate for point in self.draft_points for coordinate in canvas_point(point)]
            if len(coords) >= 4:
                self.canvas.create_line(*coords, fill="#54ff87", width=2)
            for point in self.draft_points:
                x, y = canvas_point(point)
                self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="#54ff87", outline="")
        if self.line_draft:
            x, y = canvas_point(self.line_draft[0])
            self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5, fill="#00ffff", outline="")

    def clear_results(self):
        self.previous_centers.clear()
        self.track_class_votes.clear()
        self.counted.clear()
        self.counts.clear()
        self.transitions.clear()
        self.last_road_by_track.clear()
        self.detections.clear()
        self.crossings.clear()
        self.update_count_table()

    def update_count_table(self):
        self.transition_tree.delete(*self.transition_tree.get_children())
        for (from_road, to_road), vehicles in sorted(self.transitions.items()):
            for vehicle, count in sorted(vehicles.items()):
                self.transition_tree.insert("", "end", values=(from_road, to_road, vehicle, count))
        if self.counts_whole_video():
            rows = [("", "", "All vehicles", len(self.detections))]
        else:
            rows = []
            for road in sorted(self.counts):
                for direction in sorted(self.counts[road]):
                    for vehicle in sorted(self.counts[road][direction]):
                        rows.append((road, direction, vehicle, self.counts[road][direction][vehicle]))
        if rows == self.last_rows:
            return
        self.last_rows = rows
        self.tree.delete(*self.tree.get_children())
        for row in rows:
            self.tree.insert("", "end", values=row)

    def project_data(self):
        return {
            "version": 1,
            "count_mode": self.count_mode_var.get(),
            "video": str(self.source_path) if self.source_path else "",
            "model": self.model_var.get(),
            "device": self.device_var.get(),
            "tracker": self.tracker_var.get(),
            "confidence": self.conf_var.get(),
            "iou": self.iou_var.get(),
            "image_size": self.imgsz_var.get(),
            "minibus_correction": self.minibus_correction_var.get(),
            "minibus_max_aspect_ratio": self.minibus_ratio_var.get(),
            "mask_polygons": self.mask_polygons,
            "counting_lines": self.lines,
            "detections": list(self.detections.values()),
            "crossings": self.crossings,
        }

    def save_project(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Traffic project", "*.json")])
        if path:
            Path(path).write_text(json.dumps(self.project_data(), indent=2), encoding="utf-8")
            self.status_var.set(f"Saved project: {Path(path).name}")

    def load_project(self):
        path = filedialog.askopenfilename(filetypes=[("Traffic project", "*.json")])
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            mode = data.get("count_mode", COUNT_BY_LINE)
            whole_video = mode in (COUNT_ALL_VEHICLES, "Whole video (cars only)")
            self.count_mode_var.set(COUNT_ALL_VEHICLES if whole_video else COUNT_BY_LINE)
            self.update_count_mode_controls()
            self.model_var.set(data.get("model", str(DEFAULT_MODEL)))
            self.device_var.set(data.get("device", "auto"))
            self.tracker_var.set(data.get("tracker", "bytetrack.yaml"))
            self.conf_var.set(data.get("confidence", 0.35))
            self.iou_var.set(data.get("iou", 0.5))
            self.imgsz_var.set(data.get("image_size", 640))
            self.minibus_correction_var.set(data.get("minibus_correction", True))
            self.minibus_ratio_var.set(data.get("minibus_max_aspect_ratio", 2.20))
            self.mask_polygons = data.get("mask_polygons", [])
            self.lines = data.get("counting_lines", [])
            video = data.get("video")
            if video and Path(video).exists():
                if not self.load_video(video):
                    return
            else:
                self.stop()
                self.cap = None
                self.source_path = Path(video) if video else None
                self.source_frame = self.display_frame = None
                self.clear_results()
                self.redraw()
            self.detections = {entry["track_id"]: entry for entry in data.get("detections", [])}
            self.crossings = data.get("crossings", [])
            self.last_road_by_track.clear()
            for entry in self.crossings:
                self.counts[entry["road"]][entry["direction"]][entry["vehicle_type"]] += 1
                track_id = entry["track_id"]
                previous_road = self.last_road_by_track.get(track_id)
                if previous_road and previous_road != entry["road"]:
                    self.transitions[(previous_road, entry["road"])][entry["vehicle_type"]] += 1
                self.last_road_by_track[track_id] = entry["road"]
            self.update_count_table()
            self.redraw()
            self.status_var.set(f"Loaded project: {Path(path).name}")
        except Exception as exc:
            messagebox.showerror("Project error", str(exc))

    def export_csv(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV report", "*.csv")])
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            if self.counts_whole_video():
                latest = next(reversed(self.detections.values()), None)
                writer.writerow(["video", "count", "last_count_time"])
                writer.writerow([
                    self.source_path.name if self.source_path else "",
                    len(self.detections),
                    video_time(latest["seconds"]) if latest else "",
                ])
                self.status_var.set(f"Exported vehicle count: {Path(path).name}")
                return
            writer.writerow(["video", "record_type", "from_road", "to_road", "direction", "vehicle_type", "count"])
            for road in sorted(self.counts):
                for direction in sorted(self.counts[road]):
                    for vehicle, count in sorted(self.counts[road][direction].items()):
                        writer.writerow([self.source_path.name if self.source_path else "", "line crossing", road, "", direction, vehicle, count])
            for (from_road, to_road), vehicles in sorted(self.transitions.items()):
                for vehicle, count in sorted(vehicles.items()):
                    writer.writerow([self.source_path.name if self.source_path else "", "road transition", from_road, to_road, "", vehicle, count])
        self.status_var.set(f"Exported report: {Path(path).name}")

    def export_crossings_csv(self):
        path = filedialog.asksaveasfilename(
            title="Export vehicle tracks" if self.counts_whole_video() else "Export crossing records", defaultextension=".csv",
            filetypes=[("CSV report", "*.csv")],
        )
        if not path:
            return
        video = self.source_path.name if self.source_path else ""
        with open(path, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            if self.counts_whole_video():
                writer.writerow(["video", "first_detected_time", "seconds", "frame", "track_id"])
                for vehicle in self.detections.values():
                    writer.writerow([video, video_time(vehicle["seconds"]), vehicle["seconds"], vehicle["frame"], vehicle["track_id"]])
                self.status_var.set(f"Exported {len(self.detections)} vehicle tracks: {Path(path).name}")
                return
            writer.writerow(["video", "time", "seconds", "frame", "road", "direction",
                             "vehicle_type", "track_id", "first_detected_seconds"])
            for event in self.crossings:
                first_detection = self.detections.get(event["track_id"], {})
                writer.writerow([
                    video, video_time(event["seconds"]), event["seconds"], event["frame"],
                    event["road"], event["direction"], event["vehicle_type"], event["track_id"],
                    first_detection.get("seconds", ""),
                ])
        self.status_var.set(f"Exported {len(self.crossings)} crossing records: {Path(path).name}")

    def close(self):
        self.stop()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Multi-road vehicle counting desktop application")
    parser.add_argument("video", nargs="?", help="Optional video to open on startup")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto", help="Initial inference device")
    parser.add_argument("--model", help="Initial YOLO .pt model path")
    args = parser.parse_args()
    root = tk.Tk()
    app = TrafficCounterApp(root)
    app.device_var.set(args.device)
    if args.model:
        app.model_var.set(str(Path(args.model).resolve()))
    if args.video:
        root.after(100, lambda: app.load_video(args.video))
    root.mainloop()


if __name__ == "__main__":
    main()
