import json
import requests
from pathlib import Path

from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QPixmap, QAction
from PyQt6.QtWidgets import (
    QWidget,
    QMainWindow,
    QMessageBox,
    QLabel,
    QPushButton,
    QLineEdit,
    QFileDialog,
    QComboBox,
    QCheckBox,
    QScrollArea,
    QPlainTextEdit,
    QSplitter,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QGroupBox,
    QSpinBox,
    QDoubleSpinBox,
)

from frontend_app.api import ApiClient
from frontend_app.widgets import ItemCard, PreviewCard
from frontend_app.utils import (
    safe_open_file,
    safe_open_url,
    get_original_path,
    get_thumbnail_path,
    get_control_path,
)
from frontend_app.workers import Worker


class MainWindow(QMainWindow):


    def _set_brique2_output(self, payload):
        if hasattr(self, "brique2_output") and self.brique2_output is not None:
            try:
                self.brique2_output.setPlainText(json.dumps(payload, indent=2, ensure_ascii=False))
            except Exception:
                self.brique2_output.setPlainText(str(payload))

    def _build_brique2_group(self):
        self.brique2_group = QGroupBox("Brique 2 - Génération / RAG / ControlNet")
        lay = QVBoxLayout(self.brique2_group)

        row1 = QHBoxLayout()
        self.gen_prompt = QLineEdit()
        self.gen_prompt.setPlaceholderText("Prompt")
        self.gen_negative = QLineEdit()
        self.gen_negative.setPlaceholderText("Negative prompt")
        row1.addWidget(self.gen_prompt)
        row1.addWidget(self.gen_negative)
        lay.addLayout(row1)

        row2 = QHBoxLayout()
        self.gen_item_id = QLineEdit()
        self.gen_item_id.setPlaceholderText("Item ID")
        self.gen_control_path = QLineEdit()
        self.gen_control_path.setPlaceholderText("Control image path (unused in current API)")
        self.gen_control_path.setEnabled(False)
        self.gen_control_type = QComboBox()
        self.gen_control_type.addItems(["pose", "canny", "depth"])
        row2.addWidget(self.gen_item_id)
        row2.addWidget(self.gen_control_path)
        row2.addWidget(self.gen_control_type)
        lay.addLayout(row2)

        row3 = QHBoxLayout()
        self.gen_width = QSpinBox()
        self.gen_width.setRange(256, 2048)
        self.gen_width.setValue(1024)
        self.gen_width.setPrefix("W: ")
        self.gen_height = QSpinBox()
        self.gen_height.setRange(256, 2048)
        self.gen_height.setValue(1024)
        self.gen_height.setPrefix("H: ")
        self.gen_steps = QSpinBox()
        self.gen_steps.setRange(1, 150)
        self.gen_steps.setValue(30)
        self.gen_steps.setPrefix("Steps: ")
        self.gen_guidance = QDoubleSpinBox()
        self.gen_guidance.setRange(1.0, 30.0)
        self.gen_guidance.setSingleStep(0.5)
        self.gen_guidance.setValue(7.5)
        self.gen_guidance.setPrefix("CFG: ")
        self.gen_strength = QDoubleSpinBox()
        self.gen_strength.setRange(0.0, 1.0)
        self.gen_strength.setSingleStep(0.05)
        self.gen_strength.setValue(0.8)
        self.gen_strength.setPrefix("Strength: ")
        self.gen_control_scale = QDoubleSpinBox()
        self.gen_control_scale.setRange(0.0, 2.0)
        self.gen_control_scale.setSingleStep(0.1)
        self.gen_control_scale.setValue(1.0)
        self.gen_control_scale.setPrefix("Control: ")
        row3.addWidget(self.gen_width)
        row3.addWidget(self.gen_height)
        row3.addWidget(self.gen_steps)
        row3.addWidget(self.gen_guidance)
        row3.addWidget(self.gen_strength)
        row3.addWidget(self.gen_control_scale)
        lay.addLayout(row3)

        row_assist = QHBoxLayout()
        self.btn_gen_assist = QPushButton("Assist")
        self.gen_reason = QLineEdit()
        self.gen_reason.setPlaceholderText("Recommendation reason")
        self.gen_reason.setReadOnly(True)
        row_assist.addWidget(self.btn_gen_assist)
        row_assist.addWidget(self.gen_reason)
        lay.addLayout(row_assist)

        row4 = QHBoxLayout()
        self.gen_seed = QLineEdit()
        self.gen_seed.setPlaceholderText("Seed (optionnel)")
        self.btn_generate = QPushButton("Generate")
        self.btn_prepare_animation = QPushButton("Prepare For Animation")
        self.btn_generate_from_item = QPushButton("Generate From Item")
        self.btn_generate_from_control = QPushButton("Generate From Control")
        row4.addWidget(self.gen_seed)
        row4.addWidget(self.btn_generate)
        row4.addWidget(self.btn_prepare_animation)
        row4.addWidget(self.btn_generate_from_item)
        row4.addWidget(self.btn_generate_from_control)
        lay.addLayout(row4)

        row5 = QHBoxLayout()
        self.btn_generated_list = QPushButton("Generated List")
        self.btn_cn_status2 = QPushButton("ControlNet Status")
        self.btn_cn_unload_all2 = QPushButton("Unload All ControlNets")
        row5.addWidget(self.btn_generated_list)
        row5.addWidget(self.btn_cn_status2)
        row5.addWidget(self.btn_cn_unload_all2)
        lay.addLayout(row5)

        self.brique2_output = QPlainTextEdit()
        self.brique2_output.setReadOnly(True)
        self.brique2_output.setPlainText("Brique 2 ready")
        lay.addWidget(self.brique2_output)

        # small usage hint for control generation
        hint = QLabel("Example control path: data/processed/<kind>/<item_id>.png — find IDs in data/metadata/*.json or use Refresh")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#9aa0a6; font-size:11px;")
        lay.addWidget(hint)

        self.btn_generate.clicked.connect(self.on_generate_image)
        self.btn_prepare_animation.clicked.connect(self.on_prepare_for_animation)
        self.btn_generate_from_item.clicked.connect(self.on_generate_from_item)
        self.btn_generate_from_control.clicked.connect(self.on_generate_from_control)
        self.btn_generated_list.clicked.connect(self.on_generated_list)
        self.btn_cn_status2.clicked.connect(self.on_controlnet_status)
        self.btn_cn_unload_all2.clicked.connect(self.on_unload_all_controlnets)
        self.btn_gen_assist.clicked.connect(self.on_generation_assist)

    def on_generate_image(self):
        try:
            prompt = self.gen_prompt.text().strip()
            if not prompt:
                raise ValueError("Prompt is required.")

            negative_prompt = self.gen_negative.text().strip() if hasattr(self, "gen_negative") else ""
            width = self.gen_width.value() if hasattr(self, "gen_width") else 512
            height = self.gen_height.value() if hasattr(self, "gen_height") else 768
            steps = self.gen_steps.value()
            guidance_scale = self.gen_guidance.value()

            seed_raw = self.gen_seed.text().strip() if hasattr(self, "gen_seed") else ""
            seed = int(seed_raw) if seed_raw else 1234

            data, _ = self.api.generate_and_prepare(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                steps=steps,
                guidance_scale=guidance_scale,
                seed=seed,
                title=prompt[:80],
                tags="generated,animation",
                auto_generate_controls=True,
            )

            self._set_brique2_output(data)

            item = data.get("item") or {}
            item_id = data.get("item_id") or item.get("id")
            if not item_id:
                raise ValueError(f"No item_id returned by generate-and-prepare: {data}")

            self.gen_item_id.setText(str(item_id))

            self.last_generated_filename = None
            self.last_generated_payload = None
            self.selected_generated_filename = None
            self.selected_generated_local_path = None

            try:
                self.refresh_items()
            except Exception:
                pass

            try:
                item_data, _ = self.api.item(item_id)
                self.current_item = item_data
                self.select_item(item_data)
            except Exception:
                try:
                    self.current_item = item
                    self.select_item(item)
                except Exception:
                    pass

            QMessageBox.information(
                self,
                "Generate",
                f"Image generated, saved to RAG, and controls created.\nItem ID: {item_id}"
            )

        except Exception as e:
            self._set_brique2_output({"error": str(e)})
            QMessageBox.warning(self, "Generate", str(e))

    def _resolve_generated_file_path(self, filename):
        candidates = []

        if not filename:
            return None

        candidates.append(filename)

        project_root = Path("/home/belikan/visual_rag")
        candidates.append(str(project_root / filename))
        candidates.append(str(project_root / "generated" / filename))
        candidates.append(str(project_root / "outputs" / filename))
        candidates.append(str(project_root / "data" / "generated" / filename))
        candidates.append(str(project_root / "backend" / "generated" / filename))
        candidates.append(str(project_root / "backend_app" / "generated" / filename))
        candidates.append(str(project_root / "storage" / "generated" / filename))

        for c in candidates:
            try:
                if c and Path(c).exists():
                    return str(Path(c).resolve())
            except Exception:
                pass
        return None

    def on_prepare_for_animation(self):
        try:
            filename = (
                getattr(self, "selected_generated_filename", None)
                or getattr(self, "last_generated_filename", None)
            )
            if not filename:
                raise ValueError("No generated image available. Please generate an image first.")

            file_path = (
                getattr(self, "selected_generated_local_path", None)
                or self._resolve_generated_file_path(filename)
                or self._download_generated_image(filename)
            )
            if not file_path:
                raise ValueError(f"Generated file not found on disk: {filename}")

            title = self.gen_prompt.text().strip() or Path(filename).stem
            upload_data, _ = self.api.upload_file(file_path, title=title, tags="generated,animation")

            item_id = (
                upload_data.get("id")
                or upload_data.get("item_id")
                or (upload_data.get("item") or {}).get("id")
            )
            if not item_id:
                raise ValueError(f"Upload succeeded but no item_id was returned: {upload_data}")

            self.gen_item_id.setText(str(item_id))

            controls_data, _ = self.api.generate_controls(item_id)

            result = {
                "status": "prepared_for_animation",
                "filename": filename,
                "file_path": file_path,
                "upload": upload_data,
                "controls": controls_data,
                "item_id": item_id,
            }
            self._set_brique2_output(result)

            QMessageBox.information(
                self,
                "Prepare For Animation",
                f"Image prepared successfully.\nItem ID: {item_id}"
            )

        except Exception as e:
            self._set_brique2_output({"error": str(e)})
            QMessageBox.warning(self, "Prepare For Animation", str(e))

    def on_generate_from_item(self):
        try:
            data, _ = self.api.generate_from_item(
                item_id=self.gen_item_id.text().strip(),
                prompt=self.gen_prompt.text().strip(),
                negative_prompt=self.gen_negative.text().strip(),
                width=self.gen_width.value(),
                height=self.gen_height.value(),
                num_inference_steps=self.gen_steps.value(),
                guidance_scale=self.gen_guidance.value(),
                seed=self.gen_seed.text().strip() or None,
                strength=self.gen_strength.value(),
            )
            self._set_brique2_output(data)
            try:
                filename = data.get("filename")
                if filename:
                    self._add_generated_to_gallery(filename, data)
            except Exception:
                pass
        except Exception as e:
            self._set_brique2_output({"error": str(e)})
            QMessageBox.warning(self, "Generate From Item", str(e))

    def on_generate_from_control(self):
        try:
            item_id = self.gen_item_id.text().strip()
            prompt = self.gen_prompt.text().strip()
            control_type = self.gen_control_type.currentText().strip()
            if not item_id:
                raise ValueError("Item ID is required for generate-from-control")
            if not prompt:
                raise ValueError("Prompt is required")
            if not control_type:
                raise ValueError("Control type is required")

            data, _ = self.api.generate_from_control(
                item_id=item_id,
                prompt=prompt,
                control_type=control_type,
                negative_prompt=self.gen_negative.text().strip(),
                width=self.gen_width.value(),
                height=self.gen_height.value(),
                steps=self.gen_steps.value(),
                guidance_scale=self.gen_guidance.value(),
            )
            self._set_brique2_output(data)
            try:
                filename = data.get("filename")
                if filename:
                    self._add_generated_to_gallery(filename, data)
            except Exception:
                pass
        except Exception as e:
            self._set_brique2_output({"error": str(e)})
            QMessageBox.warning(self, "Generate From Control", str(e))

    def on_generation_assist(self):
        try:
            item_id = self.gen_item_id.text().strip()
            prompt = self.gen_prompt.text().strip()

            if not item_id:
                raise ValueError("Item ID is required")
            data, _ = self.api.generation_assist(item_id=item_id, user_prompt=prompt)

            self._set_brique2_output(data)

            available = data.get("available_controls") or []
            recommended = data.get("recommended_control") or ""
            negative = data.get("negative_prompt") or ""
            reason = data.get("reason") or ""

            self.gen_control_type.clear()
            for name in available:
                self.gen_control_type.addItem(name)

            if not available:
                self.gen_control_type.addItems(["pose", "canny", "depth"])

            if recommended:
                idx = self.gen_control_type.findText(recommended)
                if idx >= 0:
                    self.gen_control_type.setCurrentIndex(idx)

            if negative:
                self.gen_negative.setText(negative)

            if hasattr(self, "gen_reason"):
                self.gen_reason.setText(reason)

        except Exception as e:
            self._set_brique2_output({"error": str(e)})
            QMessageBox.warning(self, "Generation Assist", str(e))

    def on_generated_list(self):
        try:
            data, _ = self.api.generated_list()
            self._set_brique2_output(data)
        except Exception as e:
            self._set_brique2_output({"error": str(e)})
            QMessageBox.warning(self, "Generated List", str(e))



    def _build_controlnet_group(self):
        self.controlnet_group = QGroupBox("ControlNet / GPU")
        self.controlnet_layout = QVBoxLayout(self.controlnet_group)

        self.controlnet_buttons_layout = QHBoxLayout()
        self.btn_cn_status = QPushButton("Status")
        self.btn_cn_unload_all = QPushButton("Unload All")
        self.btn_cn_unload_pose = QPushButton("Unload Pose")
        self.btn_cn_unload_canny = QPushButton("Unload Canny")
        self.btn_cn_unload_depth = QPushButton("Unload Depth")

        self.controlnet_buttons_layout.addWidget(self.btn_cn_status)
        self.controlnet_buttons_layout.addWidget(self.btn_cn_unload_all)
        self.controlnet_buttons_layout.addWidget(self.btn_cn_unload_pose)
        self.controlnet_buttons_layout.addWidget(self.btn_cn_unload_canny)
        self.controlnet_buttons_layout.addWidget(self.btn_cn_unload_depth)

        self.controlnet_output = QPlainTextEdit()
        self.controlnet_output.setReadOnly(True)
        self.controlnet_output.setPlainText("No ControlNet status yet")

        self.controlnet_layout.addLayout(self.controlnet_buttons_layout)
        self.controlnet_layout.addWidget(self.controlnet_output)

        self.btn_cn_status.clicked.connect(self.on_controlnet_status)
        self.btn_cn_unload_all.clicked.connect(self.on_unload_all_controlnets)
        self.btn_cn_unload_pose.clicked.connect(lambda: self.on_unload_controlnet("pose"))
        self.btn_cn_unload_canny.clicked.connect(lambda: self.on_unload_controlnet("canny"))
        self.btn_cn_unload_depth.clicked.connect(lambda: self.on_unload_controlnet("depth"))

    def _set_controlnet_output(self, payload):
        if hasattr(self, "controlnet_output") and self.controlnet_output is not None:
            try:
                self.controlnet_output.setPlainText(json.dumps(payload, indent=2, ensure_ascii=False))
            except Exception:
                self.controlnet_output.setPlainText(str(payload))

    def on_controlnet_status(self):
        try:
            data, _ = self.api.controlnet_status()
            self._set_controlnet_output(data)
        except Exception as e:
            self._set_controlnet_output({"error": str(e)})
            QMessageBox.warning(self, "ControlNet Status", str(e))

    def on_unload_controlnet(self, control_type):
        try:
            data, _ = self.api.unload_controlnet(control_type)
            self._set_controlnet_output(data)
            try:
                status, _ = self.api.controlnet_status()
                self._set_controlnet_output(status)
            except Exception:
                pass
        except Exception as e:
            self._set_controlnet_output({"error": str(e)})
            QMessageBox.warning(self, f"Unload {control_type}", str(e))

    def on_unload_all_controlnets(self):
        try:
            data, _ = self.api.unload_all_controlnets()
            self._set_controlnet_output(data)
            try:
                status, _ = self.api.controlnet_status()
                self._set_controlnet_output(status)
            except Exception:
                pass
        except Exception as e:
            self._set_controlnet_output({"error": str(e)})
            QMessageBox.warning(self, "Unload All ControlNets", str(e))

    def __init__(self):
        super().__init__()
        self.api = ApiClient()

        self._build_controlnet_group()
        self.current_item = None
        self.workers = []
        self.setWindowTitle("Visual RAG Frontend")
        self.resize(1720, 1000)
        self.apply_theme()
        self.build_ui()
        self.build_menu()
        self.bind_actions()
        self.load_initial_data()




        try:
            main_layout.addWidget(self.controlnet_group)
        except Exception:
            pass

        try:
            right_layout.addWidget(self.controlnet_group)
        except Exception:
            pass

        try:
            left_layout.addWidget(self.controlnet_group)
        except Exception:
            pass

        try:
            central_layout.addWidget(self.controlnet_group)
        except Exception:
            pass

        try:
            layout.addWidget(self.controlnet_group)
        except Exception:
            pass

        try:
            main_layout.addWidget(self.brique2_group)
        except Exception:
            pass
        try:
            right_layout.addWidget(self.brique2_group)
        except Exception:
            pass
        try:
            left_layout.addWidget(self.brique2_group)
        except Exception:
            pass
        try:
            central_layout.addWidget(self.brique2_group)
        except Exception:
            pass
        try:
            layout.addWidget(self.brique2_group)
        except Exception:
            pass

    def apply_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background: #16181c;
                color: #e8eaed;
            }
            QLineEdit, QComboBox, QPlainTextEdit {
                background: #202124;
                border: 1px solid #3c4043;
                border-radius: 8px;
                padding: 6px;
                color: #e8eaed;
            }
            QPushButton {
                background: #2b67d1;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 8px 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background: #3b78e7;
            }
            QGroupBox {
                border: 1px solid #3c4043;
                border-radius: 10px;
                margin-top: 10px;
                font-weight: bold;
                padding-top: 6px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
            }
            QFrame#ItemCard, QFrame#PreviewCard {
                border: 1px solid #34373c;
                border-radius: 10px;
                background: #1f2329;
            }
            QFrame#ItemCard:hover {
                border: 1px solid #6aa9ff;
                background: #252a31;
            }
        """)

    def build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        splitter.addWidget(self.build_left_panel())
        splitter.addWidget(self.build_center_panel())
        splitter.addWidget(self.build_right_panel())
        splitter.setSizes([320, 900, 540])

        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.logs.setMaximumHeight(180)
        root.addWidget(self.logs)

    def build_menu(self):
        bar = self.menuBar()
        file_menu = bar.addMenu("Actions")

        act_refresh = QAction("Refresh", self)
        act_refresh.triggered.connect(self.refresh_items)
        file_menu.addAction(act_refresh)

        act_random = QAction("Random Item", self)
        act_random.triggered.connect(self.load_random_item)
        file_menu.addAction(act_random)

        act_rebuild = QAction("Rebuild Index", self)
        act_rebuild.triggered.connect(self.rebuild_index)
        file_menu.addAction(act_rebuild)


    def build_left_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)

        filters_box = QGroupBox("Search & Filters")
        f = QVBoxLayout(filters_box)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search q...")
        f.addWidget(QLabel("Search"))
        f.addWidget(self.search_edit)

        self.top_k_combo = QComboBox()
        self.top_k_combo.addItems(["10", "20", "30", "50"])
        self.top_k_combo.setCurrentText("20")
        f.addWidget(QLabel("Search top_k"))
        f.addWidget(self.top_k_combo)

        self.tag_combo = QComboBox()
        self.tag_combo.addItem("")
        f.addWidget(QLabel("Tag"))
        f.addWidget(self.tag_combo)

        self.has_canny = QCheckBox("has_canny")
        self.has_pose = QCheckBox("has_pose")
        self.has_depth = QCheckBox("has_depth")
        self.has_lineart = QCheckBox("has_lineart")
        self.has_any_control = QCheckBox("has_any_control")
        self.has_all_controls = QCheckBox("has_all_controls")

        for cb in [
            self.has_canny,
            self.has_pose,
            self.has_depth,
            self.has_lineart,
            self.has_any_control,
            self.has_all_controls,
        ]:
            f.addWidget(cb)

        self.sort_by = QComboBox()
        self.sort_by.addItems(["title", "filename", "id"])
        f.addWidget(QLabel("Sort by"))
        f.addWidget(self.sort_by)

        self.order = QComboBox()
        self.order.addItems(["desc", "asc"])
        f.addWidget(QLabel("Order"))
        f.addWidget(self.order)

        row1 = QHBoxLayout()
        self.search_btn = QPushButton("Search")
        self.refresh_btn = QPushButton("Refresh")
        row1.addWidget(self.search_btn)
        row1.addWidget(self.refresh_btn)
        f.addLayout(row1)

        row2 = QHBoxLayout()
        self.random_btn = QPushButton("Random")
        self.clear_btn = QPushButton("Clear")
        row2.addWidget(self.random_btn)
        row2.addWidget(self.clear_btn)
        f.addLayout(row2)

        layout.addWidget(filters_box)

        ingest_box = QGroupBox("Ingest & Index")
        ig = QVBoxLayout(ingest_box)

        self.upload_btn = QPushButton("Upload Image")
        self.generate_controls_btn = QPushButton("Generate Controls")
        self.rebuild_btn = QPushButton("Rebuild Index")
        self.delete_btn = QPushButton("Delete Item")
        self.export_json_btn = QPushButton("Export JSON")
        self.export_txt_btn = QPushButton("Export TXT")
        self.export_full_btn = QPushButton("Export Full")
        self.export_zip_btn = QPushButton("Export ZIP")

        ig.addWidget(self.upload_btn)
        ig.addWidget(self.generate_controls_btn)
        ig.addWidget(self.rebuild_btn)
        ig.addWidget(self.delete_btn)
        ig.addWidget(self.export_json_btn)
        ig.addWidget(self.export_txt_btn)
        ig.addWidget(self.export_full_btn)
        ig.addWidget(self.export_zip_btn)

        layout.addWidget(ingest_box)

        stats_box = QGroupBox("Stats / Health")
        s = QVBoxLayout(stats_box)
        self.health_label = QLabel("Health: loading...")
        self.health_label.setWordWrap(True)
        self.stats_label = QLabel("Stats: loading...")
        self.stats_label.setWordWrap(True)
        s.addWidget(self.health_label)
        s.addWidget(self.stats_label)
        layout.addWidget(stats_box)

        layout.addStretch(1)
        return panel

    def build_center_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)

        top = QHBoxLayout()
        self.results_label = QLabel("Results: 0")
        top.addWidget(self.results_label)
        top.addStretch(1)
        layout.addLayout(top)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.gallery_container = QWidget()
        self.gallery_layout = QGridLayout(self.gallery_container)
        self.gallery_layout.setContentsMargins(4, 4, 4, 4)
        self.gallery_layout.setSpacing(10)

        self.scroll.setWidget(self.gallery_container)
        layout.addWidget(self.scroll)
        return panel

    def build_right_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)

        box = QGroupBox("Item Detail")
        b = QVBoxLayout(box)

        self.detail_title = QLabel("No item selected")
        self.detail_title.setWordWrap(True)
        self.detail_title.setStyleSheet("font-size:16px; font-weight:700; color:#8ab4f8;")
        b.addWidget(self.detail_title)

        self.detail_image = QLabel("No image")
        self.detail_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail_image.setMinimumHeight(260)
        self.detail_image.setStyleSheet("background:#101010; border-radius:10px;")
        b.addWidget(self.detail_image)

        controls_box = QGroupBox("Rendered Controls")
        cg = QGridLayout(controls_box)

        self.preview_original = PreviewCard("Original")
        self.preview_canny = PreviewCard("Canny")
        self.preview_pose = PreviewCard("Pose")
        self.preview_depth = PreviewCard("Depth")
        self.preview_lineart = PreviewCard("Lineart")

        cg.addWidget(self.preview_original, 0, 0)
        cg.addWidget(self.preview_canny, 0, 1)
        cg.addWidget(self.preview_pose, 1, 0)
        cg.addWidget(self.preview_depth, 1, 1)
        cg.addWidget(self.preview_lineart, 2, 0, 1, 2)

        b.addWidget(controls_box)

        row = QHBoxLayout()
        self.open_original_btn = QPushButton("Open Original")
        self.open_thumb_btn = QPushButton("Open Thumb")
        row.addWidget(self.open_original_btn)
        row.addWidget(self.open_thumb_btn)
        b.addLayout(row)

        self.detail_text = QPlainTextEdit()
        self.detail_text.setReadOnly(True)
        b.addWidget(self.detail_text, 1)

        layout.addWidget(box)

        self._build_brique2_group()
        layout.addWidget(self.brique2_group)

        return panel


    def bind_actions(self):
        self.search_btn.clicked.connect(self.run_search)
        self.refresh_btn.clicked.connect(self.refresh_items)
        self.random_btn.clicked.connect(self.load_random_item)
        self.clear_btn.clicked.connect(self.clear_filters)

        self.upload_btn.clicked.connect(self.upload_image)
        self.generate_controls_btn.clicked.connect(self.generate_controls_current)
        self.rebuild_btn.clicked.connect(self.rebuild_index)
        self.delete_btn.clicked.connect(self.delete_current_item)
        self.export_json_btn.clicked.connect(lambda: self.export_current_item("json"))
        self.export_txt_btn.clicked.connect(lambda: self.export_current_item("txt"))
        self.export_full_btn.clicked.connect(lambda: self.export_current_item("full"))
        self.export_zip_btn.clicked.connect(self.export_current_zip)

        self.open_original_btn.clicked.connect(self.show_original_in_main)
        self.open_thumb_btn.clicked.connect(self.show_thumb_in_main)

        self.preview_original.open_btn.clicked.connect(self.show_original_in_main)
        self.preview_canny.open_btn.clicked.connect(lambda: self.show_control_in_main("canny"))
        self.preview_pose.open_btn.clicked.connect(lambda: self.show_control_in_main("pose"))
        self.preview_depth.open_btn.clicked.connect(lambda: self.show_control_in_main("depth"))
        self.preview_lineart.open_btn.clicked.connect(lambda: self.show_control_in_main("lineart"))



    def build_backend_url(self, endpoint: str):
        base = self.api.base_url.rstrip("/")
        if not endpoint.startswith("/"):
            endpoint = "/" + endpoint
        return base + endpoint


    def set_main_pixmap(self, pixmap):
        if pixmap is None or pixmap.isNull():
            self.detail_image.setText("Image unavailable")
            self.detail_image.setPixmap(QPixmap())
            return

        scaled = pixmap.scaled(
            self.detail_image.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.detail_image.setText("")
        self.detail_image.setPixmap(scaled)

    def load_pixmap_from_file_or_url(self, path="", url=""):
        if path:
            pix = QPixmap(path)
            if not pix.isNull():
                return pix

        if url:
            try:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                img = QImage()
                img.loadFromData(r.content)
                if not img.isNull():
                    return QPixmap.fromImage(img)
            except Exception as e:
                self.log(f"[WARN] image load failed from {url}: {e}")

        return QPixmap()

    def show_original_in_main(self):
        if not self.current_item:
            return
        item_id = self.current_item.get("id", "")
        path = get_original_path(self.current_item)
        url = self.build_backend_url(f"/image/{item_id}") if item_id else ""
        pix = self.load_pixmap_from_file_or_url(path, url)
        self.set_main_pixmap(pix)

    def show_thumb_in_main(self):
        if not self.current_item:
            return
        item_id = self.current_item.get("id", "")
        path = get_thumbnail_path(self.current_item)
        url = self.build_backend_url(f"/thumb/{item_id}") if item_id else ""
        pix = self.load_pixmap_from_file_or_url(path, url)
        self.set_main_pixmap(pix)

    def show_control_in_main(self, kind):
        if not self.current_item:
            return
        item_id = self.current_item.get("id", "")
        path = get_control_path(self.current_item, kind)
        url = self.build_backend_url(f"/control/{item_id}/{kind}") if item_id else ""
        pix = self.load_pixmap_from_file_or_url(path, url)
        self.set_main_pixmap(pix)

    def log(self, msg):
        self.logs.appendPlainText(msg)

    def start_worker(self, fn, on_result, *args, **kwargs):
        worker = Worker(fn, *args, **kwargs)
        worker.result.connect(on_result)
        worker.error.connect(self.on_worker_error)
        worker.finished.connect(lambda: self.cleanup_worker(worker))
        self.workers.append(worker)
        worker.start()

    def cleanup_worker(self, worker):
        if worker in self.workers:
            self.workers.remove(worker)

    def on_worker_error(self, tb):
        self.log("[ERROR]\n" + tb)
        QMessageBox.critical(self, "Error", tb)

    def load_initial_data(self):
        self.start_worker(self.api.tags, self.on_tags_loaded)
        self.start_worker(self.api.stats, self.on_stats_loaded)
        self.start_worker(self.api.health, self.on_health_loaded)
        self.refresh_items()


    def _download_generated_image(self, filename: str):
        try:
            tmpdir = Path.home() / ".visual_rag_tmp"
            tmpdir.mkdir(parents=True, exist_ok=True)
            url = self.api.generated_image_url(filename)
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            out_path = tmpdir / filename
            out_path.write_bytes(r.content)
            return str(out_path)
        except Exception:
            return None

    def _add_generated_to_gallery(self, filename: str, meta: dict):
        # download generated image to a local temp file and add a card to the gallery
        try:
            local_path = self._download_generated_image(filename)
            item = {
                "id": filename,
                "filename": filename,
                "title": meta.get("prompt", filename),
                "thumbnail_path": local_path or "",
                "_generated": True,
                "_meta": meta,
            }

            # IMPORTANT:
            # generated images are NOT dataset items and must not call self.select_item
            card = ItemCard(item, self.select_generated_image)

            cols = 3
            count = 0
            for i in range(self.gallery_layout.count()):
                if self.gallery_layout.itemAt(i).widget():
                    count += 1
            row = count // cols
            col = count % cols
            self.gallery_layout.addWidget(card, row, col)

            if local_path:
                pix = QPixmap(local_path)
                if not pix.isNull():
                    self.set_main_pixmap(pix)

            self.selected_generated_filename = filename
            self.selected_generated_payload = meta
            self.selected_generated_local_path = local_path

        except Exception as e:
            self.log(f"[WARN] add generated to gallery failed: {e}")

    def select_generated_image(self, item):
        try:
            filename = item.get("filename") or item.get("id")
            if not filename:
                return

            self.selected_generated_filename = filename
            self.selected_generated_payload = item.get("_meta", {}) or {}
            local_path = item.get("thumbnail_path") or self._download_generated_image(filename)
            self.selected_generated_local_path = local_path

            if local_path and Path(local_path).exists():
                pix = QPixmap(local_path)
                if not pix.isNull():
                    self.set_main_pixmap(pix)

            title = item.get("title") or filename
            self._set_brique2_output({
                "status": "generated_image_selected",
                "filename": filename,
                "title": title,
                "local_path": local_path,
            })
        except Exception as e:
            self.log(f"[WARN] select_generated_image failed: {e}")

    def on_tags_loaded(self, payload):
        data, url = payload
        self.log(f"GET {url}")
        tags = [x["tag"] for x in data.get("tags", [])]
        self.tag_combo.clear()
        self.tag_combo.addItem("")
        self.tag_combo.addItems(tags)

    def on_stats_loaded(self, payload):
        data, url = payload
        self.log(f"GET {url}")
        self.stats_label.setText(json.dumps(data, indent=2, ensure_ascii=False)[:1500])

    def on_health_loaded(self, payload):
        data, url = payload
        self.log(f"GET {url}")
        self.health_label.setText("Health: " + json.dumps(data, ensure_ascii=False))


    def current_params(self):
        params = {"limit": 60, "offset": 0}
        q = self.search_edit.text().strip()
        if q:
            params["q"] = q

        tag = self.tag_combo.currentText().strip()
        if tag:
            params["tag"] = tag

        for key, checkbox in [
            ("has_canny", self.has_canny),
            ("has_pose", self.has_pose),
            ("has_depth", self.has_depth),
            ("has_lineart", self.has_lineart),
            ("has_any_control", self.has_any_control),
            ("has_all_controls", self.has_all_controls),
        ]:
            if checkbox.isChecked():
                params[key] = "true"

        params["sort_by"] = self.sort_by.currentText()
        params["order"] = self.order.currentText()
        return params

    def clear_gallery(self):
        while self.gallery_layout.count():
            item = self.gallery_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

    def populate_gallery(self, items):
        self.clear_gallery()
        cols = 3
        for i, item in enumerate(items):
            card = ItemCard(item, self.select_item)
            self.gallery_layout.addWidget(card, i // cols, i % cols)
        self.gallery_layout.setRowStretch((len(items) // cols) + 1, 1)

    def refresh_items(self):
        self.start_worker(self.api.items, self.on_items_loaded, self.current_params())

    def on_items_loaded(self, payload):
        data, url = payload
        self.log(f"GET {url}")
        items = data.get("items", [])
        total = data.get("count", len(items))
        self.results_label.setText(f"Results: {len(items)} / {total}")
        self.populate_gallery(items)

    def run_search(self):
        q = self.search_edit.text().strip()
        if not q:
            self.refresh_items()
            return
        top_k = int(self.top_k_combo.currentText())
        self.start_worker(self.api.search, self.on_search_loaded, q, top_k)

    def on_search_loaded(self, payload):
        data, url = payload
        self.log(f"GET {url}")

        if isinstance(data, dict) and "results" in data:
            items = []
            for entry in data["results"]:
                item = entry.get("item", {})
                if "score" in entry:
                    item["_score"] = entry["score"]
                items.append(item)
        else:
            items = data if isinstance(data, list) else []

        self.results_label.setText(f"Search results: {len(items)}")
        self.populate_gallery(items)

    def select_item(self, item):
        item_id = item.get("id")
        if not item_id:
            return

        try:
            if hasattr(self, "gen_item_id") and self.gen_item_id is not None:
                self.gen_item_id.setText(str(item_id))
        except Exception:
            pass

        try:
            if hasattr(self, "gen_prompt") and self.gen_prompt is not None:
                current_prompt = self.gen_prompt.text().strip()
                if not current_prompt:
                    title = item.get("title") or ""
                    if title:
                        self.gen_prompt.setText(str(title))
        except Exception:
            pass

        self.start_worker(self.api.item, self.on_item_loaded, item_id)

    def on_item_loaded(self, payload):
        if payload is None:
            self.current_item = None
            self.detail_title.setText("No item selected")
            self.detail_image.setPixmap(QPixmap())
            self.detail_image.setText("No image")
            self.detail_text.clear()
            self.preview_original.set_path("")
            self.preview_canny.set_path("")
            self.preview_pose.set_path("")
            self.preview_depth.set_path("")
            self.preview_lineart.set_path("")
            return

        data, url = payload
        self.log(f"GET {url}")
        self.current_item = data

        try:
            item_id = data.get("id")
            if item_id and hasattr(self, "gen_item_id") and self.gen_item_id is not None:
                self.gen_item_id.setText(str(item_id))
        except Exception:
            pass

        self.render_detail(data)

    def load_random_item(self):
        self.start_worker(self.api.random_item, self.on_random_loaded)

    def on_random_loaded(self, payload):
        data, url = payload
        self.log(f"GET {url}")
        self.current_item = data
        self.render_detail(data)


    def render_main_image(self, path):
        if path and Path(path).exists():
            pix = QPixmap(path)
            if not pix.isNull():
                self.detail_image.setText("")
                self.detail_image.setPixmap(
                    pix.scaled(
                        QSize(430, 320),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                return
        self.detail_image.setPixmap(QPixmap())
        self.detail_image.setText("Image not found")

    def render_detail(self, item):
        title = item.get("title") or item.get("filename") or item.get("id", "Untitled")
        self.detail_title.setText(title)

        original_path = get_original_path(item)
        thumb_path = get_thumbnail_path(item)
        canny_path = get_control_path(item, "canny")
        pose_path = get_control_path(item, "pose")
        depth_path = get_control_path(item, "depth")
        lineart_path = get_control_path(item, "lineart")

        self.render_main_image(original_path or thumb_path)

        item_id = item.get("id", "")

        original_url = self.build_backend_url(f"/image/{item_id}") if item_id else ""
        thumb_url = self.build_backend_url(f"/thumb/{item_id}") if item_id else ""
        canny_url = self.build_backend_url(f"/control/{item_id}/canny") if item_id else ""
        pose_url = self.build_backend_url(f"/control/{item_id}/pose") if item_id else ""
        depth_url = self.build_backend_url(f"/control/{item_id}/depth") if item_id else ""
        lineart_url = self.build_backend_url(f"/control/{item_id}/lineart") if item_id else ""

        self.preview_original.set_path(original_path or thumb_path, original_url or thumb_url)
        self.preview_canny.set_path(canny_path, canny_url)
        self.preview_pose.set_path(pose_path, pose_url)
        self.preview_depth.set_path(depth_path, depth_url)
        self.preview_lineart.set_path(lineart_path, lineart_url)

        self.detail_text.setPlainText(json.dumps(item, indent=2, ensure_ascii=False))

    def open_preview(self, preview):
        if preview.current_path and safe_open_file(preview.current_path):
            return
        if getattr(preview, "remote_url", "") and safe_open_url(preview.remote_url):
            self.log(f"[OPEN URL] {preview.remote_url}")
            return
        self.log(f"[WARN] No accessible preview for {preview.title}")

    def open_original(self):
        if not self.current_item:
            return
        path = get_original_path(self.current_item)
        if path and safe_open_file(path):
            return
        item_id = self.current_item.get("id", "")
        url = self.build_backend_url(f"/image/{item_id}") if item_id else ""
        if safe_open_url(url):
            self.log(f"[OPEN URL] {url}")
            return
        self.log("[WARN] Unable to open original file or URL")

    def open_thumbnail(self):
        if not self.current_item:
            return
        path = get_thumbnail_path(self.current_item)
        if path and safe_open_file(path):
            return
        item_id = self.current_item.get("id", "")
        url = self.build_backend_url(f"/thumb/{item_id}") if item_id else ""
        if safe_open_url(url):
            self.log(f"[OPEN URL] {url}")
            return
        self.log("[WARN] Unable to open thumbnail file or URL")

    def clear_filters(self):
        self.search_edit.clear()
        self.tag_combo.setCurrentIndex(0)
        for cb in [
            self.has_canny,
            self.has_pose,
            self.has_depth,
            self.has_lineart,
            self.has_any_control,
            self.has_all_controls,
        ]:
            cb.setChecked(False)
        self.sort_by.setCurrentText("title")
        self.order.setCurrentText("desc")
        self.refresh_items()

    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if not file_path:
            return
        self.start_worker(self.api.upload_file, self.on_upload_done, file_path, "", "")

    def on_upload_done(self, payload):
        data, url = payload
        self.log(f"POST {url}")
        self.log(json.dumps(data, indent=2, ensure_ascii=False))
        QMessageBox.information(self, "Upload", "Upload finished")
        self.refresh_items()

    def generate_controls_current(self):
        if not self.current_item or not self.current_item.get("id"):
            QMessageBox.warning(self, "Generate Controls", "No selected item")
            return
        self.start_worker(
            self.api.generate_controls,
            self.on_generate_controls_done,
            self.current_item["id"]
        )

    def on_generate_controls_done(self, payload):
        data, url = payload
        self.log(f"POST {url}")
        self.log(json.dumps(data, indent=2, ensure_ascii=False))
        QMessageBox.information(self, "Generate Controls", "Generation finished")
        if self.current_item and self.current_item.get("id"):
            self.select_item(self.current_item)

    def rebuild_index(self):
        self.start_worker(self.api.rebuild_index, self.on_rebuild_done)

    def on_rebuild_done(self, payload):
        data, url = payload
        self.log(f"POST {url}")
        self.log(json.dumps(data, indent=2, ensure_ascii=False))
        QMessageBox.information(self, "Rebuild Index", "Rebuild finished")
        self.refresh_items()


    def delete_current_item(self):
        if not self.current_item or not self.current_item.get("id"):
            QMessageBox.warning(self, "Delete Item", "No selected item")
            return

        item_id = self.current_item["id"]
        reply = QMessageBox.question(
            self,
            "Delete Item",
            f"Delete item {item_id} ?",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self.start_worker(self.api.delete_item, self.on_delete_done, item_id)

    def on_delete_done(self, payload):
        data, url = payload
        self.log(f"DELETE {url}")
        self.log(json.dumps(data, indent=2, ensure_ascii=False))

        msg = "Deletion finished"
        if isinstance(data, dict) and data.get("already_deleted"):
            msg = "Item already deleted"
        QMessageBox.information(self, "Delete Item", msg)

        self.current_item = None
        self.detail_title.setText("No item selected")
        self.detail_image.setPixmap(QPixmap())
        self.detail_image.setText("No image")
        self.detail_text.clear()
        self.preview_original.set_path("")
        self.preview_canny.set_path("")
        self.preview_pose.set_path("")
        self.preview_depth.set_path("")
        self.preview_lineart.set_path("")
        self.refresh_items()


    def export_current_item(self, fmt):
        if not self.current_item or not self.current_item.get("id"):
            QMessageBox.warning(self, "Export Item", "No selected item")
            return
        self.start_worker(self.api.export_item, self.on_export_done, self.current_item["id"], fmt)



    def export_current_zip(self):
        if not self.current_item or not self.current_item.get("id"):
            QMessageBox.warning(self, "Export ZIP", "No selected item")
            return
        self.start_worker(self.api.export_item_zip, self.on_export_zip_done, self.current_item["id"])



    def on_export_zip_done(self, payload):
        content, url, content_type = payload
        self.log(f"GET {url}")
        self.log(f"[ZIP] content-type={content_type} bytes={len(content)}")

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save ZIP Export",
            "export.zip",
            "ZIP (*.zip);;All Files (*)"
        )
        if not save_path:
            return

        if not save_path.lower().endswith(".zip"):
            save_path += ".zip"

        with open(save_path, "wb") as f:
            f.write(content)

        QMessageBox.information(self, "Export ZIP", f"Saved to:\n{save_path}")

    def on_export_done(self, payload):
        data, url = payload
        self.log(f"GET {url}")

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Export",
            "",
            "JSON (*.json);;Text (*.txt);;All Files (*)"
        )
        if not save_path:
            return

        if isinstance(data, (dict, list)):
            content = json.dumps(data, indent=2, ensure_ascii=False)
        else:
            content = str(data)

        with open(save_path, "w", encoding="utf-8") as f:
            f.write(content)

        QMessageBox.information(self, "Export", f"Saved to:\n{save_path}")
