import threading
from typing import Optional, List
from datetime import datetime
import io
import gc
import json
import tempfile
import zipfile
import os
import uuid
from pathlib import Path
from threading import Lock

import cv2
import faiss
import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusionPipeline
from transformers import AutoProcessor, BitsAndBytesConfig
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import uvicorn
from collections import Counter
import random

BASE = Path(os.environ.get("VISUAL_RAG_BASE", "/home/belikan/visual_rag"))
DATA = Path(os.environ.get("DATA_DIR", str(BASE / "data")))
ORIGINALS = DATA / "originals"
THUMBS = DATA / "thumbnails"
CANNY_DIR = DATA / "processed" / "canny"
POSE_DIR = DATA / "processed" / "pose"
DEPTH_DIR = DATA / "processed" / "depth"
LINEART_DIR = DATA / "processed" / "lineart"
META_DIR = DATA / "metadata"
INDEX_DIR = DATA / "index"

MODELS_BASE = Path(os.environ.get("MODEL_DIR", "/home/belikan/models"))
CONTROLNET_REPO = MODELS_BASE / "models--lllyasviel--ControlNet" / "snapshots"
ANNOTATORS_REPO = MODELS_BASE / "models--lllyasviel--Annotators" / "snapshots"

for d in [ORIGINALS, THUMBS, CANNY_DIR, POSE_DIR, DEPTH_DIR, LINEART_DIR, META_DIR, INDEX_DIR]:
    d.mkdir(parents=True, exist_ok=True)

INDEX_PATH = INDEX_DIR / "faiss.index"
IDS_PATH = INDEX_DIR / "ids.json"


app = FastAPI(title="Visual RAG API", version="0.5")

GENERATED_DIR = Path("/home/belikan/visual_rag/outputs/generated")
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

SD_MODEL_PATH = "/home/belikan/models/models--SG161222--Realistic_Vision_V5.1_noVAE"
_SD_PIPE = None
_SD_PIPE_LOCK = Lock()


QWEN_VL_MODEL_PATH = "/home/belikan/models/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203"
_QWEN_VL_MODEL = None
_QWEN_VL_PROCESSOR = None
_QWEN_VL_MODEL_CLASS = None
_QWEN_VL_LOCK = Lock()



class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = ""
    width: int = 512
    height: int = 768
    steps: int = 28
    guidance_scale: float = 7.5
    seed: int = 1234


class GenerateResponse(BaseModel):
    ok: bool
    filename: str
    path: str
    url: str
    seed: int
    width: int
    height: int
    steps: int
    guidance_scale: float
    prompt: str
    negative_prompt: str

class GenerateAndPrepareRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = ""
    width: int = 512
    height: int = 768
    steps: int = 28
    guidance_scale: float = 7.5
    seed: int = 1234
    title: str = ""
    tags: str = "generated,animation"
    auto_generate_controls: bool = True




class GenerateFromItemRequest(BaseModel):
    item_id: str
    prompt: str = ""
    negative_prompt: str = ""
    width: int = 512
    height: int = 768
    steps: int = 28
    guidance_scale: float = 7.5
    seed: int = 1234
    use_rag_context: bool = True



class GenerationAssistRequest(BaseModel):
    item_id: str
    user_prompt: str = ""


class GenerationAssistResponse(BaseModel):
    ok: bool
    item_id: str
    available_controls: List[str]
    recommended_control: Optional[str] = None
    negative_prompt: str = ""
    reason: str = ""
    source: str = "rules"


class GeneratedListItem(BaseModel):
    filename: str
    image_url: str
    meta_url: str
    created_at: Optional[str] = None
    seed: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    item_id: Optional[str] = None
    prompt: Optional[str] = None


def _clean_prompt_part(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = []
        for x in value:
            sx = str(x).strip()
            if sx:
                parts.append(sx)
        return ", ".join(parts)
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            sv = str(v).strip()
            if sv:
                parts.append(f"{k}: {sv}")
        return ", ".join(parts)
    return str(value).strip()


def build_prompt_from_meta(meta: dict, user_prompt: str = "", use_rag_context: bool = True) -> str:
    parts = []

    if user_prompt and user_prompt.strip():
        parts.append(user_prompt.strip())

    if use_rag_context:
        candidate_fields = [
            "title",
            "name",
            "description",
            "caption",
            "prompt",
            "category",
            "categories",
            "tags",
            "keywords",
            "style",
            "styles",
            "subject",
            "subjects",
        ]
        for key in candidate_fields:
            if key in meta:
                val = _clean_prompt_part(meta.get(key))
                if val:
                    parts.append(val)

    # dédoublonnage simple en conservant l'ordre
    seen = set()
    final_parts = []
    for part in parts:
        norm = part.lower().strip()
        if norm and norm not in seen:
            seen.add(norm)
            final_parts.append(part)

    return ", ".join(final_parts).strip(", ")


def save_generated_meta(filename: str, payload: dict):
    meta_path = GENERATED_DIR / f"{Path(filename).stem}.json"
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def load_generated_meta(filename: str):
    meta_path = GENERATED_DIR / f"{Path(filename).stem}.json"
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text())


def run_generation_from_item(
    item_id: str,
    prompt: str = "",
    negative_prompt: str = "",
    width: int = 512,
    height: int = 768,
    steps: int = 28,
    guidance_scale: float = 7.5,
    seed: int = 1234,
    use_rag_context: bool = True,
):
    meta = load_meta(item_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"item not found: {item_id}")

    final_prompt = build_prompt_from_meta(meta, user_prompt=prompt, use_rag_context=use_rag_context)
    result = run_generation(
        prompt=final_prompt or prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
    )

    gen_meta = {
        "type": "generated_image",
        "source": "generate-from-item",
        "item_id": item_id,
        "created_at": datetime.now().isoformat(),
        "filename": result["filename"],
        "path": result["path"],
        "url": result["url"],
        "seed": seed,
        "width": width,
        "height": height,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "prompt_user": prompt,
        "prompt_final": result["prompt"],
        "negative_prompt": negative_prompt,
        "use_rag_context": use_rag_context,
        "item_meta_excerpt": {
            "id": meta.get("id"),
            "tags": meta.get("tags"),
            "category": meta.get("category"),
            "categories": meta.get("categories"),
            "title": meta.get("title"),
            "name": meta.get("name"),
            "description": meta.get("description"),
            "has_canny": meta.get("has_canny"),
            "has_pose": meta.get("has_pose"),
            "has_depth": meta.get("has_depth"),
            "has_lineart": meta.get("has_lineart"),
        }
    }
    save_generated_meta(result["filename"], gen_meta)
    result["item_id"] = item_id
    result["prompt_user"] = prompt
    result["prompt_final"] = result["prompt"]
    result["use_rag_context"] = use_rag_context
    return result


def get_sd_pipe():
    global _SD_PIPE
    if _SD_PIPE is None:
        with _SD_PIPE_LOCK:
            if _SD_PIPE is None:
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA GPU is required for generation")

                pipe = StableDiffusionPipeline.from_pretrained(
                    SD_MODEL_PATH,
                    torch_dtype=torch.float16,
                    safety_checker=None,
                    local_files_only=True,
                )
                pipe = pipe.to("cuda")

                try:
                    pipe.enable_attention_slicing()
                except Exception:
                    pass

                try:
                    pipe.vae.enable_slicing()
                except Exception:
                    pass

                _SD_PIPE = pipe
    return _SD_PIPE


def run_generation(
    prompt: str,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 768,
    steps: int = 28,
    guidance_scale: float = 7.5,
    seed: int = 1234,
):
    pipe = get_sd_pipe()

    generator = torch.Generator(device="cuda").manual_seed(seed)

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )

    image = result.images[0]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"gen_{ts}_seed{seed}.png"
    out_path = GENERATED_DIR / filename
    image.save(out_path)

    return {
        "ok": True,
        "filename": filename,
        "path": str(out_path),
        "url": f"/generated/{filename}",
        "seed": seed,
        "width": width,
        "height": height,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
    }


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"
EMBED_DIM = 512

_clip_model = None
_clip_preprocess = None
_clip_tokenizer = None

_openpose_detector = None
_midas_detector = None

def find_openpose_ckpts():
    body = None
    hand = None
    for snapdir in CONTROLNET_REPO.glob("*"):
        body_cand = snapdir / "annotator" / "ckpts" / "body_pose_model.pth"
        hand_cand = snapdir / "annotator" / "ckpts" / "hand_pose_model.pth"
        if body_cand.exists():
            body = body_cand
        if hand_cand.exists():
            hand = hand_cand
    return body, hand

def find_midas_ckpt():
    for snapdir in ANNOTATORS_REPO.glob("*"):
        cand = snapdir / "dpt_hybrid-midas-501f0c75.pt"
        if cand.exists():
            return cand
    return None

BODY_POSE_CKPT, HAND_POSE_CKPT = find_openpose_ckpts()
MIDAS_CKPT = find_midas_ckpt()

def get_clip():
    global _clip_model, _clip_preprocess, _clip_tokenizer
    if _clip_model is None:
        import open_clip
        _clip_model, _, _clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="laion2b_s34b_b79k",
        )
        _clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
        _clip_model = _clip_model.to(device).eval()
    return _clip_model, _clip_preprocess, _clip_tokenizer

def load_index():
    if INDEX_PATH.exists():
        index = faiss.read_index(str(INDEX_PATH))
    else:
        index = faiss.IndexFlatIP(EMBED_DIM)

    if IDS_PATH.exists():
        ids = json.loads(IDS_PATH.read_text())
    else:
        ids = []

    return index, ids

def save_index(index, ids):
    faiss.write_index(index, str(INDEX_PATH))
    IDS_PATH.write_text(json.dumps(ids, indent=2))

index, ids = load_index()

def embed_image(pil_img: Image.Image):
    model, preprocess, tokenizer = get_clip()
    img = preprocess(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model.encode_image(img)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.detach().cpu().numpy().astype("float32")

def embed_text(text: str):
    model, preprocess, tokenizer = get_clip()
    tok = tokenizer([text]).to(device)
    with torch.no_grad():
        feat = model.encode_text(tok)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.detach().cpu().numpy().astype("float32")

def save_thumbnail(img: Image.Image, out_path: Path, size=(384, 384)):
    im = img.copy()
    im.thumbnail(size)
    im.save(out_path, format="JPEG", quality=90)

def make_canny(src_path: Path, out_path: Path):
    img = cv2.imread(str(src_path))
    if img is None:
        raise ValueError(f"Cannot read image: {src_path}")
    edges = cv2.Canny(img, 100, 200)
    edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(out_path), edges_rgb)

def make_lineart(src_path: Path, out_path: Path):
    img = cv2.imread(str(src_path))
    if img is None:
        raise ValueError(f"Cannot read image: {src_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 5, 50, 50)
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.bitwise_not(edges)
    edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(out_path), edges_rgb)

def get_openpose_detector():
    global _openpose_detector
    if _openpose_detector is not None:
        return _openpose_detector

    try:
        from controlnet_aux import OpenposeDetector

        # essaie local first via from_pretrained
        try:
            _openpose_detector = OpenposeDetector.from_pretrained("lllyasviel/ControlNet")
            return _openpose_detector
        except Exception:
            _openpose_detector = OpenposeDetector.from_pretrained(str(CONTROLNET_REPO))
            return _openpose_detector
    except Exception:
        return None

def get_midas_detector():
    global _midas_detector
    if _midas_detector is not None:
        return _midas_detector

    try:
        from controlnet_aux import MidasDetector

        # essaie d'abord repo local annotators
        try:
            _midas_detector = MidasDetector.from_pretrained("lllyasviel/Annotators")
            return _midas_detector
        except Exception:
            try:
                _midas_detector = MidasDetector.from_pretrained(str(ANNOTATORS_REPO))
                return _midas_detector
            except Exception:
                return None
    except Exception:
        return None

def make_pose_fallback(src_path: Path, out_path: Path):
    img = cv2.imread(str(src_path))
    if img is None:
        raise ValueError(f"Cannot read image: {src_path}")

    h, w = img.shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    cx = w // 2
    head_y = int(h * 0.18)
    neck_y = int(h * 0.30)
    shoulder_y = int(h * 0.36)
    elbow_y = int(h * 0.50)
    hand_y = int(h * 0.66)
    hip_y = int(h * 0.58)
    knee_y = int(h * 0.78)
    foot_y = int(h * 0.94)

    shoulder_dx = int(w * 0.14)
    elbow_dx = int(w * 0.22)
    hand_dx = int(w * 0.28)
    hip_dx = int(w * 0.10)
    knee_dx = int(w * 0.08)
    foot_dx = int(w * 0.06)

    pts = {
        "head": (cx, head_y),
        "neck": (cx, neck_y),
        "l_shoulder": (cx - shoulder_dx, shoulder_y),
        "r_shoulder": (cx + shoulder_dx, shoulder_y),
        "l_elbow": (cx - elbow_dx, elbow_y),
        "r_elbow": (cx + elbow_dx, elbow_y),
        "l_hand": (cx - hand_dx, hand_y),
        "r_hand": (cx + hand_dx, hand_y),
        "hip": (cx, hip_y),
        "l_hip": (cx - hip_dx, hip_y),
        "r_hip": (cx + hip_dx, hip_y),
        "l_knee": (cx - knee_dx, knee_y),
        "r_knee": (cx + knee_dx, knee_y),
        "l_foot": (cx - foot_dx, foot_y),
        "r_foot": (cx + foot_dx, foot_y),
    }

    bones = [
        ("head", "neck"),
        ("neck", "l_shoulder"),
        ("neck", "r_shoulder"),
        ("l_shoulder", "l_elbow"),
        ("r_shoulder", "r_elbow"),
        ("l_elbow", "l_hand"),
        ("r_elbow", "r_hand"),
        ("neck", "hip"),
        ("hip", "l_hip"),
        ("hip", "r_hip"),
        ("l_hip", "l_knee"),
        ("r_hip", "r_knee"),
        ("l_knee", "l_foot"),
        ("r_knee", "r_foot"),
    ]

    for a, b in bones:
        cv2.line(canvas, pts[a], pts[b], (0, 255, 0), 3)

    for p in pts.values():
        cv2.circle(canvas, p, 5, (0, 140, 255), -1)

    cv2.imwrite(str(out_path), canvas)

def make_depth_fallback(src_path: Path, out_path: Path):
    img = cv2.imread(str(src_path))
    if img is None:
        raise ValueError(f"Cannot read image: {src_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    depth = cv2.normalize(blur, None, 0, 255, cv2.NORM_MINMAX)
    depth = cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(out_path), depth)

def make_pose(src_path: Path, out_path: Path):
    detector = get_openpose_detector()
    if detector is None:
        make_pose_fallback(src_path, out_path)
        return "fallback"

    try:
        img = Image.open(src_path).convert("RGB")
        pose_img = detector(img, hand_and_face=True)
        pose_img.save(out_path)
        return "controlnet_aux_openpose"
    except Exception:
        make_pose_fallback(src_path, out_path)
        return "fallback"

def make_depth(src_path: Path, out_path: Path):
    detector = get_midas_detector()
    if detector is None:
        make_depth_fallback(src_path, out_path)
        return "fallback"

    try:
        img = Image.open(src_path).convert("RGB")
        depth_img = detector(img)
        if isinstance(depth_img, Image.Image):
            depth_img.save(out_path)
        else:
            arr = np.array(depth_img)
            if arr.ndim == 2:
                arr = cv2.applyColorMap(arr.astype(np.uint8), cv2.COLORMAP_INFERNO)
                Image.fromarray(arr).save(out_path)
            else:
                Image.fromarray(arr).save(out_path)
        return "controlnet_aux_midas"
    except Exception:
        make_depth_fallback(src_path, out_path)
        return "fallback"

def meta_path(item_id: str) -> Path:
    return META_DIR / f"{item_id}.json"


def _available_controls_from_meta(meta: dict) -> List[str]:
    available = []

    def _valid_path(key: str) -> bool:
        v = meta.get(key)
        return bool(v) and Path(v).exists()

    if (meta.get("has_canny") or _valid_path("canny_path")) and "canny" not in available:
        available.append("canny")
    if (meta.get("has_pose") or _valid_path("pose_path")) and "pose" not in available:
        available.append("pose")
    if (meta.get("has_depth") or _valid_path("depth_path")) and "depth" not in available:
        available.append("depth")
    if (meta.get("has_lineart") or _valid_path("lineart_path")) and "lineart" not in available:
        available.append("lineart")

    controls = meta.get("controls")
    if isinstance(controls, dict):
        for name in ("canny", "pose", "depth", "lineart"):
            if controls.get(name) and name not in available:
                available.append(name)

    return available


def _rules_based_negative_prompt(meta: dict) -> str:
    text_parts = []
    for key in ["title", "name", "description", "category"]:
        v = meta.get(key)
        if v:
            text_parts.append(str(v).lower())
    for key in ["tags", "categories", "keywords", "styles", "subjects"]:
        v = meta.get(key)
        if isinstance(v, list):
            text_parts.extend([str(x).lower() for x in v if x])
        elif v:
            text_parts.append(str(v).lower())

    blob = " | ".join(text_parts)
    base = ["blurry", "low quality", "low resolution", "watermark", "text", "cropped", "jpeg artifacts"]

    if any(x in blob for x in ["portrait", "person", "woman", "man", "face", "human", "model"]):
        base += ["bad anatomy", "deformed hands", "extra fingers", "malformed limbs", "asymmetrical eyes", "distorted face"]

    if any(x in blob for x in ["fashion", "clothing", "dress", "garment", "outfit"]):
        base += ["bad fabric texture", "deformed garment", "unrealistic folds", "duplicate clothing elements"]

    if any(x in blob for x in ["product", "object", "furniture", "car", "device"]):
        base += ["distorted geometry", "warped edges", "duplicated parts", "unrealistic reflections"]

    if any(x in blob for x in ["illustration", "drawing", "sketch", "anime", "lineart"]):
        base += ["messy lines", "broken outlines", "noisy sketch", "uneven stroke"]

    seen = set()
    out = []
    for x in base:
        k = x.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(x)
    return ", ".join(out)


def _rules_based_recommended_control(meta: dict, available_controls: List[str]) -> Optional[str]:
    if not available_controls:
        return None

    text_parts = []
    for key in ["title", "name", "description", "category"]:
        v = meta.get(key)
        if v:
            text_parts.append(str(v).lower())
    for key in ["tags", "categories", "keywords", "styles", "subjects"]:
        v = meta.get(key)
        if isinstance(v, list):
            text_parts.extend([str(x).lower() for x in v if x])
        elif v:
            text_parts.append(str(v).lower())

    blob = " | ".join(text_parts)

    if any(x in blob for x in ["portrait", "person", "woman", "man", "human", "body", "pose"]) and "pose" in available_controls:
        return "pose"
    if any(x in blob for x in ["room", "interior", "landscape", "scene", "architecture", "depth"]) and "depth" in available_controls:
        return "depth"
    if any(x in blob for x in ["illustration", "drawing", "sketch", "anime", "lineart"]) and "lineart" in available_controls:
        return "lineart"
    if "canny" in available_controls:
        return "canny"
    return available_controls[0]


def _rules_based_reason(meta: dict, recommended_control: Optional[str]) -> str:
    if not recommended_control:
        return "No control available for this item."
    reasons = {
        "pose": "Pose is recommended for human subjects to preserve body structure.",
        "depth": "Depth is recommended for scenes and spatial composition.",
        "lineart": "Lineart is recommended for drawings, sketches, and strong outlines.",
        "canny": "Canny is recommended for edges and general structural guidance.",
    }
    return reasons.get(recommended_control, "Control chosen from available item controls.")


def load_meta(item_id: str):
    p = meta_path(item_id)
    if not p.exists():
        return None
    return json.loads(p.read_text())

def save_meta(item_id: str, meta: dict):
    meta_path(item_id).write_text(json.dumps(meta, indent=2))


def register_pil_image_in_rag(
    pil_img: Image.Image,
    original_filename: str,
    title: str = "",
    tags: str = "",
    extra_meta: Optional[dict] = None,
):
    global index, ids

    item_id = str(uuid.uuid4())
    ext = Path(original_filename).suffix.lower() or ".png"

    orig_path = ORIGINALS / f"{item_id}{ext}"
    thumb_path = THUMBS / f"{item_id}.jpg"
    canny_path = CANNY_DIR / f"{item_id}.png"

    pil_img = pil_img.convert("RGB")
    pil_img.save(orig_path)

    save_thumbnail(pil_img, thumb_path)
    make_canny(orig_path, canny_path)

    emb = embed_image(pil_img)
    index.add(emb)
    ids.append(item_id)
    save_index(index, ids)

    meta = {
        "id": item_id,
        "title": title,
        "tags": [t.strip() for t in (tags or "").split(",") if t.strip()],
        "filename": original_filename,
        "original_path": str(orig_path),
        "thumbnail_path": str(thumb_path),
        "canny_path": str(canny_path),
        "pose_path": None,
        "depth_path": None,
        "lineart_path": None,
        "pose_method": None,
        "depth_method": None,
        "lineart_method": None,
    }

    if extra_meta and isinstance(extra_meta, dict):
        meta.update(extra_meta)

    save_meta(item_id, meta)
    return meta


@app.get("/")
def root():
    return {
        "ok": True,
        "service": "visual-rag-api",
        "device": device,
    }

@app.get("/health")
def health():
    return {
        "ok": True,
        "device": device,
        "clip_loaded": _clip_model is not None,
        "items": len(ids),
        "body_pose_ckpt": str(BODY_POSE_CKPT) if BODY_POSE_CKPT else None,
        "hand_pose_ckpt": str(HAND_POSE_CKPT) if HAND_POSE_CKPT else None,
        "midas_ckpt": str(MIDAS_CKPT) if MIDAS_CKPT else None,
    }

@app.post("/upload")
async def upload_image(
    file: UploadFile = File(...),
    title: str = Form(""),
    tags: str = Form("")
):
    global index, ids

    item_id = str(uuid.uuid4())
    ext = Path(file.filename).suffix.lower() or ".jpg"

    orig_path = ORIGINALS / f"{item_id}{ext}"
    thumb_path = THUMBS / f"{item_id}.jpg"
    canny_path = CANNY_DIR / f"{item_id}.png"

    content = await file.read()
    pil_img = Image.open(io.BytesIO(content)).convert("RGB")
    pil_img.save(orig_path)

    save_thumbnail(pil_img, thumb_path)
    make_canny(orig_path, canny_path)

    emb = embed_image(pil_img)
    index.add(emb)
    ids.append(item_id)
    save_index(index, ids)

    meta = {
        "id": item_id,
        "title": title,
        "tags": [t.strip() for t in tags.split(",") if t.strip()],
        "filename": file.filename,
        "original_path": str(orig_path),
        "thumbnail_path": str(thumb_path),
        "canny_path": str(canny_path),
        "pose_path": None,
        "depth_path": None,
        "lineart_path": None,
        "pose_method": None,
        "depth_method": None,
        "lineart_method": None,
    }
    save_meta(item_id, meta)

    return {"ok": True, "item": meta}

@app.post("/generate-controls/{item_id}")
def generate_controls(item_id: str):
    meta = load_meta(item_id)
    if not meta:
        try:
            build_index()
        except Exception:
            pass
        return {
            "ok": True,
            "item_id": item_id,
            "removed_count": 0,
            "removed": [],
            "index_count": len(ids),
            "already_deleted": True,
        }

    orig_path = Path(meta["original_path"])
    canny_path = CANNY_DIR / f"{item_id}.png"
    pose_path = POSE_DIR / f"{item_id}.png"
    depth_path = DEPTH_DIR / f"{item_id}.png"
    lineart_path = LINEART_DIR / f"{item_id}.png"

    if not canny_path.exists():
        make_canny(orig_path, canny_path)

    if not lineart_path.exists():
        make_lineart(orig_path, lineart_path)

    pose_method = make_pose(orig_path, pose_path)
    depth_method = make_depth(orig_path, depth_path)

    meta["canny_path"] = str(canny_path)
    meta["pose_path"] = str(pose_path)
    meta["depth_path"] = str(depth_path)
    meta["lineart_path"] = str(lineart_path)
    meta["pose_method"] = pose_method
    meta["depth_method"] = depth_method
    meta["lineart_method"] = "opencv_lineart"
    save_meta(item_id, meta)

    return {
        "ok": True,
        "item_id": item_id,
        "canny_path": str(canny_path),
        "pose_path": str(pose_path),
        "depth_path": str(depth_path),
        "lineart_path": str(lineart_path),
        "pose_method": pose_method,
        "depth_method": depth_method,
        "lineart_method": "opencv_lineart",
    }


@app.get("/stats")
def stats():
    total = 0
    with_canny = 0
    with_pose = 0
    with_depth = 0
    with_lineart = 0
    with_all_controls = 0
    with_no_controls = 0

    broken_metadata = 0
    missing_original = 0
    missing_thumbnail = 0
    missing_canny_file = 0
    missing_pose_file = 0
    missing_depth_file = 0
    missing_lineart_file = 0
    items_with_any_missing_file = 0

    for p in sorted(META_DIR.glob("*.json")):
        try:
            meta = json.loads(p.read_text())
        except Exception:
            broken_metadata += 1
            continue

        total += 1
        item_missing = False

        original_path = meta.get("original_path")
        thumbnail_path = meta.get("thumbnail_path")
        canny_path = meta.get("canny_path")
        pose_path = meta.get("pose_path")
        depth_path = meta.get("depth_path")
        lineart_path = meta.get("lineart_path")

        if not original_path or not Path(original_path).exists():
            missing_original += 1
            item_missing = True

        if not thumbnail_path or not Path(thumbnail_path).exists():
            missing_thumbnail += 1
            item_missing = True

        has_canny = bool(canny_path and Path(canny_path).exists())
        has_pose = bool(pose_path and Path(pose_path).exists())
        has_depth = bool(depth_path and Path(depth_path).exists())
        has_lineart = bool(lineart_path and Path(lineart_path).exists())

        if canny_path and not has_canny:
            missing_canny_file += 1
            item_missing = True

        if pose_path and not has_pose:
            missing_pose_file += 1
            item_missing = True

        if depth_path and not has_depth:
            missing_depth_file += 1
            item_missing = True

        if lineart_path and not has_lineart:
            missing_lineart_file += 1
            item_missing = True

        if has_canny:
            with_canny += 1
        if has_pose:
            with_pose += 1
        if has_depth:
            with_depth += 1
        if has_lineart:
            with_lineart += 1

        controls_count = sum([has_canny, has_pose, has_depth, has_lineart])

        if controls_count == 4:
            with_all_controls += 1
        if controls_count == 0:
            with_no_controls += 1

        if item_missing:
            items_with_any_missing_file += 1

    return {
        "total_items": total,
        "with_canny": with_canny,
        "with_pose": with_pose,
        "with_depth": with_depth,
        "with_lineart": with_lineart,
        "with_all_controls": with_all_controls,
        "with_no_controls": with_no_controls,
        "broken_metadata": broken_metadata,
        "missing_original": missing_original,
        "missing_thumbnail": missing_thumbnail,
        "missing_canny_file": missing_canny_file,
        "missing_pose_file": missing_pose_file,
        "missing_depth_file": missing_depth_file,
        "missing_lineart_file": missing_lineart_file,
        "items_with_any_missing_file": items_with_any_missing_file,
    }

@app.get("/items")
def list_items(
    has_canny: bool | None = None,
    has_pose: bool | None = None,
    has_depth: bool | None = None,
    has_lineart: bool | None = None,
    has_any_control: bool | None = None,
    has_all_controls: bool | None = None,
    offset: int = 0,
    limit: int | None = None,
    sort_by: str = "id",
    order: str = "asc",
    q: str | None = None,
    tag: str | None = None,
):
    allowed_sort_by = {"id", "title", "filename"}
    if sort_by not in allowed_sort_by:
        return JSONResponse(
            {"ok": False, "error": "invalid sort_by", "allowed": sorted(allowed_sort_by)},
            status_code=400,
        )

    allowed_order = {"asc", "desc"}
    if order not in allowed_order:
        return JSONResponse(
            {"ok": False, "error": "invalid order", "allowed": sorted(allowed_order)},
            status_code=400,
        )

    matched = []
    for p in sorted(META_DIR.glob("*.json")):
        meta = json.loads(p.read_text())
        meta["has_canny"] = bool(meta.get("canny_path") and Path(meta["canny_path"]).exists())
        meta["has_pose"] = bool(meta.get("pose_path") and Path(meta["pose_path"]).exists())
        meta["has_depth"] = bool(meta.get("depth_path") and Path(meta["depth_path"]).exists())
        meta["has_lineart"] = bool(meta.get("lineart_path") and Path(meta["lineart_path"]).exists())

        if has_canny is not None and meta["has_canny"] != has_canny:
            continue
        if has_pose is not None and meta["has_pose"] != has_pose:
            continue
        if has_depth is not None and meta["has_depth"] != has_depth:
            continue
        if has_lineart is not None and meta["has_lineart"] != has_lineart:
            continue

        controls_count = sum([
            meta["has_canny"],
            meta["has_pose"],
            meta["has_depth"],
            meta["has_lineart"],
        ])
        item_has_any_control = controls_count > 0
        item_has_all_controls = controls_count == 4

        if has_any_control is not None and item_has_any_control != has_any_control:
            continue
        if has_all_controls is not None and item_has_all_controls != has_all_controls:
            continue

        if tag:
            tag_norm = tag.strip().lower()
            item_tags = [str(t).strip().lower() for t in (meta.get("tags", []) or [])]
            if tag_norm not in item_tags:
                continue

        if q:
            q_norm = q.strip().lower()
            haystacks = [
                str(meta.get("id", "")),
                str(meta.get("title", "")),
                str(meta.get("filename", "")),
                " ".join(meta.get("tags", []) or []),
            ]
            blob = " ".join(haystacks).lower()
            if q_norm not in blob:
                continue

        matched.append(meta)

    matched.sort(key=lambda m: (m.get(sort_by) or "").lower())
    if order == "desc":
        matched.reverse()

    if offset < 0:
        offset = 0

    if limit is not None and limit > 0:
        items = matched[offset:offset + limit]
    else:
        items = matched[offset:]

    return {
        "count": len(items),
        "total_matched": len(matched),
        "offset": offset,
        "limit": limit,
        "sort_by": sort_by,
        "order": order,
        "q": q,
        "tag": tag,
        "has_any_control": has_any_control,
        "has_all_controls": has_all_controls,
        "items": items,
    }


@app.get("/tags")
def list_tags():
    counter = Counter()

    for p in sorted(META_DIR.glob("*.json")):
        meta = json.loads(p.read_text())
        for tag in (meta.get("tags", []) or []):
            tag_norm = str(tag).strip().lower()
            if tag_norm:
                counter[tag_norm] += 1

    tags = [
        {"tag": tag, "count": count}
        for tag, count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    return {
        "count": len(tags),
        "tags": tags,
    }



@app.get("/items/random")
def get_random_item():
    meta_paths = sorted(META_DIR.glob("*.json"))
    if not meta_paths:
        return JSONResponse(
            {"ok": False, "error": "no items available"},
            status_code=404,
        )

    meta_path = random.choice(meta_paths)
    meta = json.loads(meta_path.read_text())
    meta["has_canny"] = bool(meta.get("canny_path") and Path(meta["canny_path"]).exists())
    meta["has_pose"] = bool(meta.get("pose_path") and Path(meta["pose_path"]).exists())
    meta["has_depth"] = bool(meta.get("depth_path") and Path(meta["depth_path"]).exists())
    meta["has_lineart"] = bool(meta.get("lineart_path") and Path(meta["lineart_path"]).exists())

    return meta


@app.get("/items/ids")
def list_item_ids():
    ids = sorted(p.stem for p in META_DIR.glob("*.json"))
    return {
        "count": len(ids),
        "ids": ids,
    }


@app.get("/items/count")
def get_items_count():
    count = sum(1 for _ in META_DIR.glob("*.json"))
    return {
        "count": count,
    }

@app.get("/items/{item_id}")
def get_item(item_id: str):
    meta_path = META_DIR / f"{item_id}.json"
    if not meta_path.exists():
        return JSONResponse(
            {"ok": False, "error": "item not found", "item_id": item_id},
            status_code=404,
        )

    meta = json.loads(meta_path.read_text())
    meta["has_canny"] = bool(meta.get("canny_path") and Path(meta["canny_path"]).exists())
    meta["has_pose"] = bool(meta.get("pose_path") and Path(meta["pose_path"]).exists())
    meta["has_depth"] = bool(meta.get("depth_path") and Path(meta["depth_path"]).exists())
    meta["has_lineart"] = bool(meta.get("lineart_path") and Path(meta["lineart_path"]).exists())

    return meta

@app.get("/search")
def search(q: str, top_k: int = 5):
    global index, ids

    if len(ids) == 0:
        return {"count": 0, "results": []}

    qv = embed_text(q)
    scores, idxs = index.search(qv, min(top_k, len(ids)))

    results = []
    for score, i in zip(scores[0], idxs[0]):
        if i < 0 or i >= len(ids):
            continue
        item_id = ids[i]
        meta = load_meta(item_id)
        if meta:
            meta["score"] = float(score)
            meta["has_canny"] = bool(meta.get("canny_path") and Path(meta["canny_path"]).exists())
            meta["has_pose"] = bool(meta.get("pose_path") and Path(meta["pose_path"]).exists())
            meta["has_depth"] = bool(meta.get("depth_path") and Path(meta["depth_path"]).exists())
            meta["has_lineart"] = bool(meta.get("lineart_path") and Path(meta["lineart_path"]).exists())
            results.append(meta)

    return {"count": len(results), "results": results}

@app.get("/image/{item_id}")
def get_image(item_id: str):
    meta = load_meta(item_id)
    if not meta:
        try:
            build_index()
        except Exception:
            pass
        return {
            "ok": True,
            "item_id": item_id,
            "removed_count": 0,
            "removed": [],
            "index_count": len(ids),
            "already_deleted": True,
        }
    return FileResponse(meta["original_path"])

@app.get("/thumb/{item_id}")
def get_thumb(item_id: str):
    meta = load_meta(item_id)
    if not meta:
        try:
            build_index()
        except Exception:
            pass
        return {
            "ok": True,
            "item_id": item_id,
            "removed_count": 0,
            "removed": [],
            "index_count": len(ids),
            "already_deleted": True,
        }
    return FileResponse(meta["thumbnail_path"])

@app.get("/control/{item_id}/{kind}")
def get_control(item_id: str, kind: str):
    meta = load_meta(item_id)
    if not meta:
        try:
            build_index()
        except Exception:
            pass
        return {
            "ok": True,
            "item_id": item_id,
            "removed_count": 0,
            "removed": [],
            "index_count": len(ids),
            "already_deleted": True,
        }

    key = f"{kind}_path"
    if key not in meta or not meta[key]:
        return JSONResponse({"ok": False, "error": f"{kind} not available"}, status_code=404)

    return FileResponse(meta[key])


@app.get("/export/{item_id}")
def export_item(item_id: str):
    meta = load_meta(item_id)
    if not meta:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)

    files = {
        "original_exists": bool(meta.get("original_path") and Path(meta["original_path"]).exists()),
        "thumbnail_exists": bool(meta.get("thumbnail_path") and Path(meta["thumbnail_path"]).exists()),
        "canny_exists": bool(meta.get("canny_path") and Path(meta["canny_path"]).exists()),
        "pose_exists": bool(meta.get("pose_path") and Path(meta["pose_path"]).exists()),
        "depth_exists": bool(meta.get("depth_path") and Path(meta["depth_path"]).exists()),
        "lineart_exists": bool(meta.get("lineart_path") and Path(meta["lineart_path"]).exists()),
    }

    urls = {
        "image": f"/image/{item_id}",
        "thumb": f"/thumb/{item_id}",
        "canny": f"/control/{item_id}/canny",
        "pose": f"/control/{item_id}/pose",
        "depth": f"/control/{item_id}/depth",
        "lineart": f"/control/{item_id}/lineart",
    }

    return {
        "ok": True,
        "item_id": item_id,
        "meta": meta,
        "files": files,
        "urls": urls,
    }



@app.get("/export-zip/{item_id}")
def export_zip(item_id: str, background_tasks: BackgroundTasks):
    meta = load_meta(item_id)
    if not meta:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")
    tmp.close()
    zip_path = Path(tmp.name)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        file_map = {
            "original": meta.get("original_path"),
            "thumbnail": meta.get("thumbnail_path"),
            "canny": meta.get("canny_path"),
            "pose": meta.get("pose_path"),
            "depth": meta.get("depth_path"),
            "lineart": meta.get("lineart_path"),
        }

        for key, path_str in file_map.items():
            if path_str and Path(path_str).exists():
                src = Path(path_str)
                zf.write(src, arcname=f"{key}{src.suffix}")

        meta_json = json.dumps(meta, ensure_ascii=False, indent=2)
        zf.writestr("metadata.json", meta_json)

    background_tasks.add_task(os.unlink, str(zip_path))

    return FileResponse(
        str(zip_path),
        media_type="application/zip",
        filename=f"{item_id}.zip"
    )



@app.delete("/control/{item_id}")
def delete_control(item_id: str, kind: str):
    meta = load_meta(item_id)
    if not meta:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)

    kind = kind.strip().lower()

    config = {
        "canny": ("canny_path", None),
        "pose": ("pose_path", "pose_method"),
        "depth": ("depth_path", "depth_method"),
        "lineart": ("lineart_path", "lineart_method"),
    }

    if kind not in config:
        return JSONResponse(
            {"ok": False, "error": "invalid kind", "allowed": ["canny", "pose", "depth", "lineart"]},
            status_code=400
        )

    path_key, method_key = config[kind]
    removed = False
    removed_path = meta.get(path_key)

    if removed_path and Path(removed_path).exists():
        Path(removed_path).unlink()
        removed = True

    meta[path_key] = None
    if method_key:
        meta[method_key] = None

    save_meta(item_id, meta)

    return {
        "ok": True,
        "item_id": item_id,
        "kind": kind,
        "removed": removed,
        "removed_path": removed_path,
        "meta": meta,
    }

@app.post("/generate-control/{item_id}")
def generate_control(item_id: str, kind: str):
    meta = load_meta(item_id)
    if not meta:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)

    src_path = Path(meta.get("original_path", ""))
    if not src_path.exists():
        return JSONResponse({"ok": False, "error": "original not found"}, status_code=404)

    kind = kind.strip().lower()

    if kind == "canny":
        out_path = CANNY_DIR / f"{item_id}.png"
        make_canny(src_path, out_path)
        meta["canny_path"] = str(out_path)

    elif kind == "pose":
        out_path = POSE_DIR / f"{item_id}.png"
        pose_method = make_pose(src_path, out_path)
        meta["pose_path"] = str(out_path)
        meta["pose_method"] = pose_method

    elif kind == "depth":
        out_path = DEPTH_DIR / f"{item_id}.png"
        depth_method = make_depth(src_path, out_path)
        meta["depth_path"] = str(out_path)
        meta["depth_method"] = depth_method

    elif kind == "lineart":
        out_path = LINEART_DIR / f"{item_id}.png"
        make_lineart(src_path, out_path)
        meta["lineart_path"] = str(out_path)
        meta["lineart_method"] = "opencv_lineart"

    else:
        return JSONResponse(
            {"ok": False, "error": "invalid kind", "allowed": ["canny", "pose", "depth", "lineart"]},
            status_code=400
        )

    save_meta(item_id, meta)

    return {
        "ok": True,
        "item_id": item_id,
        "kind": kind,
        "path": str(out_path),
        "meta": meta,
    }

@app.post("/generate-controls-all")
def generate_controls_all():
    done = []
    failed = []

    for meta_path in sorted(META_DIR.glob("*.json")):
        item_id = meta_path.stem
        try:
            meta = load_meta(item_id)
            if not meta:
                failed.append({"item_id": item_id, "error": "not found"})
                continue

            orig_path = Path(meta["original_path"])
            canny_path = CANNY_DIR / f"{item_id}.png"
            pose_path = POSE_DIR / f"{item_id}.png"
            depth_path = DEPTH_DIR / f"{item_id}.png"
            lineart_path = LINEART_DIR / f"{item_id}.png"

            if not canny_path.exists():
                make_canny(orig_path, canny_path)

            if not lineart_path.exists():
                make_lineart(orig_path, lineart_path)

            pose_method = make_pose(orig_path, pose_path)
            depth_method = make_depth(orig_path, depth_path)

            meta["canny_path"] = str(canny_path)
            meta["pose_path"] = str(pose_path)
            meta["depth_path"] = str(depth_path)
            meta["lineart_path"] = str(lineart_path)
            meta["pose_method"] = pose_method
            meta["depth_method"] = depth_method
            meta["lineart_method"] = "opencv_lineart"
            save_meta(item_id, meta)

            done.append({
                "item_id": item_id,
                "canny_path": str(canny_path),
                "pose_path": str(pose_path),
                "depth_path": str(depth_path),
                "lineart_path": str(lineart_path),
                "pose_method": pose_method,
                "depth_method": depth_method,
                "lineart_method": "opencv_lineart",
            })

        except Exception as e:
            failed.append({"item_id": item_id, "error": str(e)})

    return {
        "ok": True,
        "done_count": len(done),
        "failed_count": len(failed),
        "done": done,
        "failed": failed,
    }


@app.delete("/item/{item_id}")
def delete_item(item_id: str):
    global index, ids

    meta = load_meta(item_id)
    if not meta:
        try:
            build_index()
        except Exception:
            pass
        return {
            "ok": True,
            "item_id": item_id,
            "removed_count": 0,
            "removed": [],
            "index_count": len(ids),
            "already_deleted": True,
        }

    removed = []
    errors = []

    for key in [
        "original_path",
        "thumbnail_path",
        "canny_path",
        "pose_path",
        "depth_path",
        "lineart_path",
    ]:
        path_str = meta.get(key)
        if not path_str:
            continue
        try:
            path = Path(path_str)
            if path.exists():
                path.unlink()
                removed.append(path_str)
        except Exception as e:
            errors.append({"path": path_str, "error": str(e)})

    meta_path = META_DIR / f"{item_id}.json"
    try:
        if meta_path.exists():
            meta_path.unlink()
            removed.append(str(meta_path))
    except Exception as e:
        errors.append({"path": str(meta_path), "error": str(e)})

    try:
        build_index()
    except Exception as e:
        errors.append({"index_rebuild": str(e)})

    return {
        "ok": len(errors) == 0,
        "item_id": item_id,
        "removed_count": len(removed),
        "removed": removed,
        "index_count": len(ids),
        "errors": errors,
    }


@app.post("/generate", response_model=GenerateResponse)
def generate_image_endpoint(payload: GenerateRequest):
    try:
        if payload.width % 8 != 0 or payload.height % 8 != 0:
            raise HTTPException(status_code=400, detail="width and height must be multiples of 8")
        if payload.width < 256 or payload.height < 256:
            raise HTTPException(status_code=400, detail="width and height must be >= 256")
        if payload.steps < 1 or payload.steps > 100:
            raise HTTPException(status_code=400, detail="steps must be between 1 and 100")
        if payload.guidance_scale < 1.0 or payload.guidance_scale > 20.0:
            raise HTTPException(status_code=400, detail="guidance_scale must be between 1.0 and 20.0")

        return run_generation(
            prompt=payload.prompt,
            negative_prompt=payload.negative_prompt,
            width=payload.width,
            height=payload.height,
            steps=payload.steps,
            guidance_scale=payload.guidance_scale,
            seed=payload.seed,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@app.post("/generate-and-prepare")
def generate_and_prepare_endpoint(payload: GenerateAndPrepareRequest):
    try:
        if payload.width % 8 != 0 or payload.height % 8 != 0:
            raise HTTPException(status_code=400, detail="width and height must be multiples of 8")
        if payload.width < 256 or payload.height < 256:
            raise HTTPException(status_code=400, detail="width and height must be >= 256")
        if payload.steps < 1 or payload.steps > 100:
            raise HTTPException(status_code=400, detail="steps must be between 1 and 100")
        if payload.guidance_scale < 1.0 or payload.guidance_scale > 20.0:
            raise HTTPException(status_code=400, detail="guidance_scale must be between 1.0 and 20.0")

        result = run_generation(
            prompt=payload.prompt,
            negative_prompt=payload.negative_prompt,
            width=payload.width,
            height=payload.height,
            steps=payload.steps,
            guidance_scale=payload.guidance_scale,
            seed=payload.seed,
        )

        generated_path = Path(result["path"])
        if not generated_path.exists():
            raise HTTPException(status_code=500, detail=f"generated file not found: {generated_path}")

        pil_img = Image.open(generated_path).convert("RGB")

        extra_meta = {
            "source": "generated",
            "generated_filename": result["filename"],
            "generation": {
                "prompt": result["prompt"],
                "negative_prompt": result["negative_prompt"],
                "seed": result["seed"],
                "width": result["width"],
                "height": result["height"],
                "steps": result["steps"],
                "guidance_scale": result["guidance_scale"],
                "created_at": datetime.now().isoformat(),
            },
        }

        title = (payload.title or "").strip() or payload.prompt[:80]

        item_meta = register_pil_image_in_rag(
            pil_img=pil_img,
            original_filename=result["filename"],
            title=title,
            tags=payload.tags,
            extra_meta=extra_meta,
        )

        item_id = item_meta["id"]
        controls_result = None

        if payload.auto_generate_controls:
            controls_result = generate_controls(item_id)

        return {
            "ok": True,
            "generated": result,
            "item_id": item_id,
            "item": load_meta(item_id),
            "controls": controls_result,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/generated/{filename}")
def get_generated_image(filename: str):
    path = GENERATED_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Generated image not found")
    return FileResponse(path)




@app.post("/generate-from-item")
def generate_from_item_endpoint(payload: GenerateFromItemRequest):
    try:
        if payload.width % 8 != 0 or payload.height % 8 != 0:
            raise HTTPException(status_code=400, detail="width and height must be multiples of 8")
        if payload.width < 256 or payload.height < 256:
            raise HTTPException(status_code=400, detail="width and height must be >= 256")
        if payload.steps < 1 or payload.steps > 100:
            raise HTTPException(status_code=400, detail="steps must be between 1 and 100")
        if payload.guidance_scale < 1.0 or payload.guidance_scale > 20.0:
            raise HTTPException(status_code=400, detail="guidance_scale must be between 1.0 and 20.0")

        return run_generation_from_item(
            item_id=payload.item_id,
            prompt=payload.prompt,
            negative_prompt=payload.negative_prompt,
            width=payload.width,
            height=payload.height,
            steps=payload.steps,
            guidance_scale=payload.guidance_scale,
            seed=payload.seed,
            use_rag_context=payload.use_rag_context,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/generated-meta/{filename}")
def get_generated_meta_endpoint(filename: str):
    meta = load_generated_meta(filename)
    if not meta:
        raise HTTPException(status_code=404, detail="Generated metadata not found")
    return meta


@app.get("/generated-list")
def list_generated_images(limit: int = 100):
    files = sorted(GENERATED_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for meta_file in files[:limit]:
        try:
            meta = json.loads(meta_file.read_text())
            filename = meta.get("filename") or f"{meta_file.stem}.png"
            out.append({
                "filename": filename,
                "image_url": f"/generated/{filename}",
                "meta_url": f"/generated-meta/{filename}",
                "created_at": meta.get("created_at"),
                "seed": meta.get("seed"),
                "width": meta.get("width"),
                "height": meta.get("height"),
                "steps": meta.get("steps"),
                "guidance_scale": meta.get("guidance_scale"),
                "item_id": meta.get("item_id"),
                "prompt": meta.get("prompt_final") or meta.get("prompt_user"),
            })
        except Exception:
            continue
    return {"ok": True, "count": len(out), "items": out}


@app.post("/rebuild-index")
def rebuild_index():
    global index, ids

    index = faiss.IndexFlatIP(EMBED_DIM)
    ids = []

    metas = []
    for p in sorted(META_DIR.glob("*.json")):
        metas.append(json.loads(p.read_text()))

    for meta in metas:
        img = Image.open(meta["original_path"]).convert("RGB")
        emb = embed_image(img)
        index.add(emb)
        ids.append(meta["id"])

    save_index(index, ids)
    return {"ok": True, "count": len(ids)}

if __name__ == "__main__":
    uvicorn.run("rag_server:app", host="0.0.0.0", port=8899, reload=False)

# ===== ControlNet generation patch =====

from PIL import Image

try:
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
except Exception:
    ControlNetModel = None
    StableDiffusionControlNetPipeline = None

_CONTROLNET_PIPES = {}
_CONTROLNET_LOCK = threading.Lock()

# Ajuste ici si tu as déjà des modèles localement
CONTROLNET_MODEL_IDS = {
    "pose": "/home/belikan/models/models--lllyasviel--sd-controlnet-openpose/snapshots/df796456519d1ac5dbe674caa0653fcc9673bca8",
    "canny": "/home/belikan/models/models--lllyasviel--sd-controlnet-canny/snapshots/7f2f69197050967007f6bbd23ab5e52f0384162a",
    "depth": "/home/belikan/models/models--lllyasviel--sd-controlnet-depth/snapshots/35e42a3ea49845b3c76f202f145f257b9fb1b7d4",
    "lineart": "/home/belikan/models/models--lllyasviel--control_v11p_sd15_lineart/snapshots/8a158f547e031c5b8fbca19ead09a74767ff4db0",
}

_controlnet_pipes = {}



try:
    GenerateFromControlRequest
except NameError:
    class GenerateFromControlRequest(BaseModel):
        item_id: str
        control_type: str
        prompt: str = ""
        negative_prompt: str = ""
        width: int = 512
        height: int = 768
        steps: int = 28
        guidance_scale: float = 7.5
        seed: int = 1234
        control_strength: float = 1.0
        use_rag_context: bool = True


def _get_control_path_from_meta(meta: dict, control_type: str):
    mapping = {
        "pose": ("pose_path", "has_pose"),
        "canny": ("canny_path", "has_canny"),
        "depth": ("depth_path", "has_depth"),
        "lineart": ("lineart_path", "has_lineart"),
    }
    if control_type not in mapping:
        raise HTTPException(status_code=400, detail=f"unsupported control_type: {control_type}")

    path_key, has_key = mapping[control_type]
    p = meta.get(path_key)

    if not p:
        raise HTTPException(status_code=400, detail=f"missing {path_key} in metadata")

    pp = Path(p)
    if not pp.exists():
        raise HTTPException(status_code=404, detail=f"control image not found: {pp}")

    # On tolère has_key absent / null si le fichier existe réellement
    return pp


def _get_controlnet_pipe(control_type: str):
    global _CONTROLNET_PIPES

    if ControlNetModel is None or StableDiffusionControlNetPipeline is None:
        raise RuntimeError("ControlNet diffusers classes are not available in this environment")

    if control_type in _CONTROLNET_PIPES:
        return _CONTROLNET_PIPES[control_type]

    with _CONTROLNET_LOCK:
        if control_type in _CONTROLNET_PIPES:
            return _CONTROLNET_PIPES[control_type]

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for ControlNet generation")

        model_id = CONTROLNET_MODEL_IDS.get(control_type)
        if not model_id:
            raise RuntimeError(f"No ControlNet model configured for control_type={control_type}")

        # local_files_only=False pour permettre le téléchargement si nécessaire.
        # Si tu veux forcer local uniquement plus tard, on le changera.
        controlnet = ControlNetModel.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            local_files_only=True,
        )

        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            SD_MODEL_PATH,
            controlnet=controlnet,
            torch_dtype=torch.float16,
            safety_checker=None,
            local_files_only=True,
        ).to("cuda")

        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass

        try:
            pipe.vae.enable_slicing()
        except Exception:
            pass

        _CONTROLNET_PIPES[control_type] = pipe
        return pipe



def _get_qwen_vl():
    global _QWEN_VL_MODEL, _QWEN_VL_PROCESSOR, _QWEN_VL_MODEL_CLASS

    if _QWEN_VL_MODEL is not None and _QWEN_VL_PROCESSOR is not None:
        return _QWEN_VL_MODEL, _QWEN_VL_PROCESSOR

    with _QWEN_VL_LOCK:
        if _QWEN_VL_MODEL is not None and _QWEN_VL_PROCESSOR is not None:
            return _QWEN_VL_MODEL, _QWEN_VL_PROCESSOR

        if AutoProcessor is None or BitsAndBytesConfig is None:
            raise RuntimeError("transformers vision imports unavailable")

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Qwen VL 4-bit inference")

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as _ModelClass
        except Exception:
            try:
                from transformers import AutoModelForVision2Seq as _ModelClass
            except Exception as e:
                raise RuntimeError(f"No compatible Qwen VL model class in transformers: {e}")

        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        processor = AutoProcessor.from_pretrained(QWEN_VL_MODEL_PATH, trust_remote_code=True)
        model = _ModelClass.from_pretrained(
            QWEN_VL_MODEL_PATH,
            trust_remote_code=True,
            quantization_config=quant_cfg,
            device_map="auto",
        )

        _QWEN_VL_MODEL = model
        _QWEN_VL_PROCESSOR = processor
        _QWEN_VL_MODEL_CLASS = _ModelClass
        return _QWEN_VL_MODEL, _QWEN_VL_PROCESSOR


def _assist_with_qwen_vl(meta: dict, image_path: str, user_prompt: str, available_controls: List[str]) -> dict:
    model, processor = _get_qwen_vl()
    image = Image.open(image_path).convert("RGB")

    system_text = (
        "You are an assistant for image generation. "
        "The user writes their own main creative prompt. "
        "Do not rewrite the user's prompt. "
        "Only suggest: "
        "1) a concise negative prompt adapted to the selected image/item, "
        "2) the best recommended control among the available controls, "
        "3) a short reason. "
        "Return strict JSON with keys: negative_prompt, recommended_control, reason."
    )

    user_text = (
        f"User prompt: {user_prompt}\\n"
        f"Available controls: {available_controls}\\n"
        f"Metadata: {json.dumps(meta, ensure_ascii=False)}\\n"
        "Return strict JSON only."
    )

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_text},
            ],
        },
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=220, do_sample=False)

    generated = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    start = generated.find("{")
    end = generated.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Model did not return JSON: {generated[:500]}")

    parsed = json.loads(generated[start:end+1])

    rec = parsed.get("recommended_control")
    if rec not in available_controls:
        rec = _rules_based_recommended_control(meta, available_controls)

    return {
        "negative_prompt": str(parsed.get("negative_prompt", "")).strip(),
        "recommended_control": rec,
        "reason": str(parsed.get("reason", "")).strip(),
    }


def run_generation_from_control(
    item_id: str,
    control_type: str,
    prompt: str = "",
    negative_prompt: str = "",
    width: int = 512,
    height: int = 768,
    steps: int = 28,
    guidance_scale: float = 7.5,
    seed: int = 1234,
    control_strength: float = 1.0,
    use_rag_context: bool = True,
):
    meta = load_meta(item_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"item not found: {item_id}")

    control_path = _get_control_path_from_meta(meta, control_type)
    control_image = Image.open(control_path).convert("RGB").resize((width, height))

    final_prompt = build_prompt_from_meta(meta, user_prompt=prompt, use_rag_context=use_rag_context)
    pipe = _get_controlnet_pipe(control_type)

    generator = torch.Generator(device="cuda").manual_seed(seed)

    result = pipe(
        prompt=final_prompt or prompt,
        negative_prompt=negative_prompt,
        image=control_image,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        controlnet_conditioning_scale=control_strength,
        generator=generator,
    )

    image = result.images[0]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"genctrl_{control_type}_{ts}_seed{seed}.png"
    out_path = GENERATED_DIR / filename
    image.save(out_path)

    gen_meta = {
        "type": "generated_image",
        "source": "generate-from-control",
        "item_id": item_id,
        "control_type": control_type,
        "control_path": str(control_path),
        "created_at": datetime.now().isoformat(),
        "filename": filename,
        "path": str(out_path),
        "url": f"/generated/{filename}",
        "seed": seed,
        "width": width,
        "height": height,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "control_strength": control_strength,
        "prompt_user": prompt,
        "prompt_final": final_prompt or prompt,
        "negative_prompt": negative_prompt,
        "use_rag_context": use_rag_context,
    }
    save_generated_meta(filename, gen_meta)

    return {
        "ok": True,
        "filename": filename,
        "path": str(out_path),
        "url": f"/generated/{filename}",
        "seed": seed,
        "width": width,
        "height": height,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "control_strength": control_strength,
        "control_type": control_type,
        "control_path": str(control_path),
        "item_id": item_id,
        "prompt": final_prompt or prompt,
        "negative_prompt": negative_prompt,
    }


class ControlNetUnloadRequest(BaseModel):
    control_type: str




def _unload_controlnet_pipe(control_type: str) -> dict:
    pipe = _controlnet_pipes.pop(control_type, None)
    if pipe is None:
        return {"ok": True, "control_type": control_type, "was_loaded": False}

    try:
        pipe.to("cpu")
    except Exception:
        pass

    try:
        del pipe
    except Exception:
        pass

    gc.collect()

    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass

    return {"ok": True, "control_type": control_type, "was_loaded": True}


def _unload_all_controlnet_pipes() -> dict:
    loaded = list(_controlnet_pipes.keys())
    for control_type in loaded:
        _unload_controlnet_pipe(control_type)
    return {"ok": True, "unloaded": loaded}


def _controlnet_status_payload() -> dict:
    cuda_available = torch.cuda.is_available()
    gpu_memory = {}

    if cuda_available:
        try:
            gpu_memory = {
                "allocated_mb": round(torch.cuda.memory_allocated() / 1024 / 1024, 2),
                "reserved_mb": round(torch.cuda.memory_reserved() / 1024 / 1024, 2),
            }
        except Exception:
            gpu_memory = {}

    return {
        "ok": True,
        "loaded_controlnets": list(_controlnet_pipes.keys()),
        "available_controlnets": list(CONTROLNET_MODEL_IDS.keys()),
        "cuda_available": cuda_available,
        "gpu_memory": gpu_memory,
    }


@app.get("/controlnet/status")
def controlnet_status():
    try:
        return _controlnet_status_payload()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Status failed: {type(e).__name__}: {e}")


@app.post("/controlnet/unload")
def unload_controlnet(req: ControlNetUnloadRequest):
    try:
        if req.control_type not in CONTROLNET_MODEL_IDS:
            raise HTTPException(status_code=400, detail="Unknown control_type")
        return _unload_controlnet_pipe(req.control_type)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unload failed: {type(e).__name__}: {e}")


@app.post("/controlnet/unload-all")
def unload_all_controlnets():
    try:
        return _unload_all_controlnet_pipes()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unload all failed: {type(e).__name__}: {e}")



@app.post("/generation-assist", response_model=GenerationAssistResponse)
def generation_assist_endpoint(payload: GenerationAssistRequest):
    meta = load_meta(payload.item_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"item not found: {payload.item_id}")

    available_controls = _available_controls_from_meta(meta)
    recommended_control = _rules_based_recommended_control(meta, available_controls)
    negative_prompt = _rules_based_negative_prompt(meta)
    reason = _rules_based_reason(meta, recommended_control)
    source = "rules"

    # Qwen-VL temporarily disabled: stable rules-only mode

    return GenerationAssistResponse(
        ok=True,
        item_id=payload.item_id,
        available_controls=available_controls,
        recommended_control=recommended_control,
        negative_prompt=negative_prompt,
        reason=reason,
        source=source,
    )


@app.post("/generate-from-control")
def generate_from_control_endpoint(payload: GenerateFromControlRequest):
    try:
        if payload.width % 8 != 0 or payload.height % 8 != 0:
            raise HTTPException(status_code=400, detail="width and height must be multiples of 8")
        if payload.width < 256 or payload.height < 256:
            raise HTTPException(status_code=400, detail="width and height must be >= 256")
        if payload.steps < 1 or payload.steps > 100:
            raise HTTPException(status_code=400, detail="steps must be between 1 and 100")
        if payload.guidance_scale < 1.0 or payload.guidance_scale > 20.0:
            raise HTTPException(status_code=400, detail="guidance_scale must be between 1.0 and 20.0")
        if payload.control_strength < 0.0 or payload.control_strength > 2.0:
            raise HTTPException(status_code=400, detail="control_strength must be between 0.0 and 2.0")

        return run_generation_from_control(
            item_id=payload.item_id,
            control_type=payload.control_type,
            prompt=payload.prompt,
            negative_prompt=payload.negative_prompt,
            width=payload.width,
            height=payload.height,
            steps=payload.steps,
            guidance_scale=payload.guidance_scale,
            seed=payload.seed,
            control_strength=payload.control_strength,
            use_rag_context=payload.use_rag_context,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ===== end ControlNet generation patch =====
