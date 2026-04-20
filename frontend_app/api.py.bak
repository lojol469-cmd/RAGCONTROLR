import os
from pathlib import Path
from io import BytesIO

import requests
from PIL import Image

API_BASE = os.environ.get("VISUAL_RAG_API", "http://127.0.0.1:8000")


class ApiClient:
    def __init__(self, base_url=None):
        self.base_url = (base_url or API_BASE).rstrip("/")

    def _get(self, path, params=None, timeout=120):
        url = f"{self.base_url}{path}"
        r = requests.get(url, params=params, timeout=timeout)
        r.raise_for_status()
        return r.json(), r.url

    def _post(self, path, data=None, files=None, timeout=300):
        url = f"{self.base_url}{path}"
        r = requests.post(url, data=data, files=files, timeout=timeout)
        r.raise_for_status()
        return r.json(), r.url

    def health(self):
        return self._get("/health", timeout=30)

    def items(self, params=None):
        return self._get("/items", params=params, timeout=120)

    def item(self, item_id):
        return self._get(f"/items/{item_id}", timeout=120)

    def random_item(self):
        return self._get("/items/random", timeout=120)

    def tags(self):
        return self._get("/tags", timeout=60)

    def stats(self):
        return self._get("/stats", timeout=60)

    def search(self, q, top_k=20):
        return self._get("/search", params={"q": q, "top_k": top_k}, timeout=120)

    def upload_file(self, file_path, title="", tags=""):
        with open(file_path, "rb") as f:
            files = {
                "file": (Path(file_path).name, f, "application/octet-stream")
            }
            data = {"title": title, "tags": tags}
            return self._post("/upload", data=data, files=files, timeout=600)

    def generate_controls(self, item_id):
        return self._post(f"/generate-controls/{item_id}", timeout=1800)

    def rebuild_index(self):
        return self._post("/rebuild-index", timeout=1800)



    def delete_item(self, item_id):
        url = f"{self.base_url}/items/{item_id}"
        r = requests.delete(url, timeout=120)
        r.raise_for_status()
        try:
            return r.json(), url
        except Exception:
            return {"status": "deleted", "id": item_id}, url

    def item_assets(self, item_id):
        return self._get(f"/items/{item_id}/assets", timeout=120)

    def item_metadata(self, item_id):
        return self._get(f"/items/{item_id}/metadata", timeout=120)

    def item_controls(self, item_id):
        return self._get(f"/items/{item_id}/controls", timeout=120)

    def item_raw(self, item_id):
        return self._get(f"/items/{item_id}/raw", timeout=120)

    def export_item(self, item_id, format="json"):
        return self._get(f"/export/{item_id}", params={"format": format}, timeout=300)

    def export_dataset(self, format="json"):
        return self._get("/export", params={"format": format}, timeout=600)



    def export_item_zip(self, item_id):
        url = f"{self.base_url}/export-zip/{item_id}"
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        return r.content, r.url, r.headers.get("content-type", "")

    def fetch_image_from_url(self, url):
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        return Image.open(BytesIO(r.content)).convert("RGB")
