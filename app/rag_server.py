import io
import json
import tempfile
import zipfile
import os
import uuid
from pathlib import Path

import cv2
import faiss
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks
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

def load_meta(item_id: str):
    p = meta_path(item_id)
    if not p.exists():
        return None
    return json.loads(p.read_text())

def save_meta(item_id: str, meta: dict):
    meta_path(item_id).write_text(json.dumps(meta, indent=2))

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
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)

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
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    return FileResponse(meta["original_path"])

@app.get("/thumb/{item_id}")
def get_thumb(item_id: str):
    meta = load_meta(item_id)
    if not meta:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    return FileResponse(meta["thumbnail_path"])

@app.get("/control/{item_id}/{kind}")
def get_control(item_id: str, kind: str):
    meta = load_meta(item_id)
    if not meta:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)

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
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)

    removed = []

    for key in [
        "original_path",
        "thumbnail_path",
        "canny_path",
        "pose_path",
        "depth_path",
        "lineart_path",
    ]:
        path_str = meta.get(key)
        if path_str and Path(path_str).exists():
            Path(path_str).unlink()
            removed.append(path_str)

    meta_path = META_DIR / f"{item_id}.json"
    if meta_path.exists():
        meta_path.unlink()
        removed.append(str(meta_path))

    build_index()

    return {
        "ok": True,
        "item_id": item_id,
        "removed_count": len(removed),
        "removed": removed,
        "index_count": len(ids),
    }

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
