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
    def __init__(self):
        super().__init__()
        self.api = ApiClient()
        self.current_item = None
        self.workers = []
        self.setWindowTitle("Visual RAG Frontend")
        self.resize(1720, 1000)
        self.apply_theme()
        self.build_ui()
        self.build_menu()
        self.bind_actions()
        self.load_initial_data()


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
        self.start_worker(self.api.item, self.on_item_loaded, item_id)

    def on_item_loaded(self, payload):
        data, url = payload
        self.log(f"GET {url}")
        self.current_item = data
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
        QMessageBox.information(self, "Delete Item", "Deletion finished")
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
