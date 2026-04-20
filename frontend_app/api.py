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

    def _post_json(self, path, payload=None, timeout=300):
        url = f"{self.base_url}{path}"
        r = requests.post(url, json=payload or {}, timeout=timeout)
        r.raise_for_status()
        return r.json(), r.url

    def health(self):
        return self._get("/health", timeout=30)

    def items(self, params=None):
        return self._get("/items", params=params, timeout=120)

    def item(self, item_id):
        try:
            return self._get(f"/items/{item_id}", timeout=120)
        except requests.HTTPError as e:
            resp = getattr(e, "response", None)
            if resp is not None and resp.status_code == 404:
                return None
            raise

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

    def generation_assist(self, item_id, user_prompt=""):
        return self._post_json(
            "/generation-assist",
            payload={
                "item_id": item_id,
                "user_prompt": user_prompt or "",
            },
            timeout=120,
        )

    def generate_from_control(
        self,
        item_id,
        prompt,
        control_type,
        negative_prompt="",
        width=768,
        height=1024,
        steps=30,
        guidance_scale=7.5,
    ):
        return self._post_json(
            "/generate-from-control",
            payload={
                "item_id": item_id,
                "prompt": prompt,
                "negative_prompt": negative_prompt or "",
                "control_type": control_type,
                "width": width,
                "height": height,
                "steps": steps,
                "guidance_scale": guidance_scale,
            },
            timeout=1800,
        )


    def controlnet_status(self):
        return self._get("/controlnet/status", timeout=30)

    def unload_controlnet(self, control_type):
        url = f"{self.base_url}/controlnet/unload"
        r = requests.post(
            url,
            json={"control_type": control_type},
            timeout=120,
        )
        r.raise_for_status()
        return r.json(), url

    def unload_all_controlnets(self):
        url = f"{self.base_url}/controlnet/unload-all"
        r = requests.post(url, timeout=120)
        r.raise_for_status()
        return r.json(), url



    def delete_item(self, item_id):
        url = f"{self.base_url}/item/{item_id}"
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



    def generate_image(self, prompt, negative_prompt="", width=1024, height=1024,
                       num_inference_steps=30, guidance_scale=7.5, seed=None):
        url = f"{self.base_url}/generate"
        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": num_inference_steps,
            "guidance_scale": guidance_scale,
        }
        if seed not in (None, ""):
            payload["seed"] = int(seed)


    def generate_and_prepare(self, prompt, negative_prompt="", width=1024, height=1024,
                             steps=30, guidance_scale=7.5, seed=None,
                             title="", tags="generated,animation", auto_generate_controls=True):
        url = f"{self.base_url}/generate-and-prepare"
        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "title": title,
            "tags": tags,
            "auto_generate_controls": auto_generate_controls,
        }
        if seed not in (None, ""):
            payload["seed"] = int(seed)
        r = requests.post(url, json=payload, timeout=600)
        r.raise_for_status()
        return r.json(), r.status_code

        r = requests.post(url, json=payload, timeout=1800)
        r.raise_for_status()
        return r.json(), url

    def generate_from_item(self, item_id, prompt="", negative_prompt="", width=1024, height=1024,
                           num_inference_steps=30, guidance_scale=7.5, seed=None, strength=0.8):
        url = f"{self.base_url}/generate-from-item"
        payload = {
            "item_id": item_id,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "strength": strength,
        }
        if seed not in (None, ""):
            payload["seed"] = int(seed)
        r = requests.post(url, json=payload, timeout=1800)
        r.raise_for_status()
        return r.json(), url

    def generate_from_control(self, control_type, control_image_path=None, item_id=None, prompt="",
                              negative_prompt="", width=1024, height=1024, num_inference_steps=30,
                              guidance_scale=7.5, seed=None, control_scale=1.0):
        url = f"{self.base_url}/generate-from-control"
        if item_id in (None, ""):
            raise ValueError("item_id is required for generate_from_control")

        payload = {
            "item_id": item_id,
            "control_type": control_type,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "control_strength": control_scale,
            "use_rag_context": True,
        }
        if seed not in (None, ""):
            payload["seed"] = int(seed)
        r = requests.post(url, json=payload, timeout=1800)
        r.raise_for_status()
        return r.json(), url

    def generated_list(self):
        return self._get("/generated-list", timeout=120)

    def generated_meta(self, filename):
        return self._get(f"/generated-meta/{filename}", timeout=120)

    def generated_image_url(self, filename):
        return f"{self.base_url}/generated/{filename}"

    def fetch_image_from_url(self, url):
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        return Image.open(BytesIO(r.content)).convert("RGB")
