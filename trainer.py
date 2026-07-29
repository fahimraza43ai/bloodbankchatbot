# ========================================
# SALOMI Trainer Portal (backend)
# Mounted into salomi.py via `app.include_router(trainer_router)`.
# Runs in the SAME process as the chatbot — so any change saved here
# is written straight to data/salomi_prompt.json, which salomi.py's
# `load_system_prompt()` already re-reads on every /chat request.
# That means edits made here reflect in the live chatbot immediately,
# with NO restart of the app required.
#
# Access it at: http://127.0.0.1:8717/trainer
# ========================================
import os
import json
from fastapi import APIRouter, Request, Header
from fastapi.responses import HTMLResponse, JSONResponse

router = APIRouter()

# Same relative path used by salomi.py's load_system_prompt()
PROMPT_FILE = "data/salomi_prompt.json"

# Optional protection: if you set TRAINER_PASSWORD in your .env, the
# trainer portal will require it before reading or saving anything.
# If it's left unset, the portal is open (fine for local-only use).
TRAINER_PASSWORD = os.getenv("TRAINER_PASSWORD", "").strip()

DEFAULT_DATA = {
    "company_overview": "",
    "trainer_name": "",
    "additional_services": "",
    "custom_guidelines": "",
    "uploaded_texts": [],   # list of {"filename": str, "content": str}
    "image_library": [],    # list of {"caption": str, "keywords": str, "url": str}
    "video_library": []     # list of {"name": str, "keywords": str, "url": str}
}


# ========================================
# 🧠 HELPERS
# ========================================
def _ensure_data_dir():
    folder = os.path.dirname(PROMPT_FILE) or "."
    os.makedirs(folder, exist_ok=True)


def _load_data():
    _ensure_data_dir()
    if os.path.exists(PROMPT_FILE):
        try:
            with open(PROMPT_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            data = {}
    else:
        data = {}

    merged = {**DEFAULT_DATA, **data}
    for list_field in ("uploaded_texts", "image_library", "video_library"):
        if not isinstance(merged.get(list_field), list):
            merged[list_field] = []
    return merged


def _save_data(data):
    _ensure_data_dir()
    with open(PROMPT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _check_auth(x_trainer_key):
    """No password configured -> always allowed. Otherwise must match."""
    if not TRAINER_PASSWORD:
        return True
    return x_trainer_key == TRAINER_PASSWORD


def _unauthorized():
    return JSONResponse({"error": "Unauthorized"}, status_code=401)


# ========================================
# 🏠 TRAINER FRONTEND
# ========================================
@router.get("/trainer", response_class=HTMLResponse)
def trainer_home():
    """Serve the trainer portal frontend."""
    try:
        with open("trainer.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(
            content="<h1>Error: trainer.html not found</h1>",
            status_code=404
        )


@router.get("/trainer/api/auth-status")
def trainer_auth_status():
    """Tell the frontend whether a password gate is active."""
    return JSONResponse({"password_required": bool(TRAINER_PASSWORD)})


# ========================================
# 📖 READ current training data
# ========================================
@router.get("/trainer/api/data")
def trainer_get_data(x_trainer_key: str = Header(default=None)):
    if not _check_auth(x_trainer_key):
        return _unauthorized()
    return JSONResponse(_load_data())


# ========================================
# 💾 SAVE core fields (overview / trainer name / services / guidelines)
# ========================================
@router.post("/trainer/api/data")
async def trainer_save_data(request: Request, x_trainer_key: str = Header(default=None)):
    if not _check_auth(x_trainer_key):
        return _unauthorized()

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    data = _load_data()
    for field in ["company_overview", "trainer_name", "additional_services", "custom_guidelines"]:
        if field in payload:
            data[field] = str(payload[field])

    _save_data(data)
    return JSONResponse({"status": "saved", "data": data})


# ========================================
# ➕ ADD a training text block
# ========================================
@router.post("/trainer/api/texts")
async def trainer_add_text(request: Request, x_trainer_key: str = Header(default=None)):
    if not _check_auth(x_trainer_key):
        return _unauthorized()

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    filename = str(payload.get("filename", "")).strip() or "Untitled"
    content = str(payload.get("content", "")).strip()
    # Content can start empty here — a fresh block is added so the owner
    # can type into it, then Save (PUT) fills it in.

    data = _load_data()
    data["uploaded_texts"].append({"filename": filename, "content": content})
    _save_data(data)
    return JSONResponse({"status": "added", "data": data})


# ========================================
# ✏️ EDIT an existing training text block
# ========================================
@router.put("/trainer/api/texts/{index}")
async def trainer_edit_text(index: int, request: Request, x_trainer_key: str = Header(default=None)):
    if not _check_auth(x_trainer_key):
        return _unauthorized()

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    data = _load_data()
    texts = data["uploaded_texts"]
    if index < 0 or index >= len(texts):
        return JSONResponse({"error": "Index out of range"}, status_code=404)

    if "filename" in payload:
        texts[index]["filename"] = str(payload["filename"]).strip() or "Untitled"
    if "content" in payload:
        texts[index]["content"] = str(payload["content"]).strip()

    _save_data(data)
    return JSONResponse({"status": "updated", "data": data})


# ========================================
# 🗑️ DELETE a training text block
# ========================================
@router.delete("/trainer/api/texts/{index}")
def trainer_delete_text(index: int, x_trainer_key: str = Header(default=None)):
    if not _check_auth(x_trainer_key):
        return _unauthorized()

    data = _load_data()
    texts = data["uploaded_texts"]
    if index < 0 or index >= len(texts):
        return JSONResponse({"error": "Index out of range"}, status_code=404)

    removed = texts.pop(index)
    _save_data(data)
    return JSONResponse({"status": "deleted", "removed": removed, "data": data})


# ========================================
# 🖼️ IMAGE LIBRARY (deterministic keyword → image link matching)
# Each entry: {"caption": str, "keywords": "comma, separated, words", "url": str}
# salomi.py matches `keywords` against the user's message in plain Python —
# Gemini never sees this list, so it costs 0 extra tokens.
# ========================================
@router.post("/trainer/api/images")
async def trainer_add_image(request: Request, x_trainer_key: str = Header(default=None)):
    if not _check_auth(x_trainer_key):
        return _unauthorized()
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    data = _load_data()
    data["image_library"].append({
        "caption": str(payload.get("caption", "")).strip() or "Untitled image",
        "keywords": str(payload.get("keywords", "")).strip(),
        "url": str(payload.get("url", "")).strip()
    })
    _save_data(data)
    return JSONResponse({"status": "added", "data": data})


@router.put("/trainer/api/images/{index}")
async def trainer_edit_image(index: int, request: Request, x_trainer_key: str = Header(default=None)):
    if not _check_auth(x_trainer_key):
        return _unauthorized()
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    data = _load_data()
    items = data["image_library"]
    if index < 0 or index >= len(items):
        return JSONResponse({"error": "Index out of range"}, status_code=404)

    if "caption" in payload:
        items[index]["caption"] = str(payload["caption"]).strip() or "Untitled image"
    if "keywords" in payload:
        items[index]["keywords"] = str(payload["keywords"]).strip()
    if "url" in payload:
        items[index]["url"] = str(payload["url"]).strip()

    _save_data(data)
    return JSONResponse({"status": "updated", "data": data})


@router.delete("/trainer/api/images/{index}")
def trainer_delete_image(index: int, x_trainer_key: str = Header(default=None)):
    if not _check_auth(x_trainer_key):
        return _unauthorized()

    data = _load_data()
    items = data["image_library"]
    if index < 0 or index >= len(items):
        return JSONResponse({"error": "Index out of range"}, status_code=404)

    removed = items.pop(index)
    _save_data(data)
    return JSONResponse({"status": "deleted", "removed": removed, "data": data})


# ========================================
# 🎬 VIDEO LIBRARY (deterministic keyword → video link matching)
# Each entry: {"name": str, "keywords": "comma, separated, words", "url": str}
# Same idea as images — matched in plain Python inside salomi.py, never sent
# to Gemini, so it never adds tokens or risks the model picking wrong.
# ========================================
@router.post("/trainer/api/videos")
async def trainer_add_video(request: Request, x_trainer_key: str = Header(default=None)):
    if not _check_auth(x_trainer_key):
        return _unauthorized()
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    data = _load_data()
    data["video_library"].append({
        "name": str(payload.get("name", "")).strip() or "Untitled video",
        "keywords": str(payload.get("keywords", "")).strip(),
        "url": str(payload.get("url", "")).strip()
    })
    _save_data(data)
    return JSONResponse({"status": "added", "data": data})


@router.put("/trainer/api/videos/{index}")
async def trainer_edit_video(index: int, request: Request, x_trainer_key: str = Header(default=None)):
    if not _check_auth(x_trainer_key):
        return _unauthorized()
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    data = _load_data()
    items = data["video_library"]
    if index < 0 or index >= len(items):
        return JSONResponse({"error": "Index out of range"}, status_code=404)

    if "name" in payload:
        items[index]["name"] = str(payload["name"]).strip() or "Untitled video"
    if "keywords" in payload:
        items[index]["keywords"] = str(payload["keywords"]).strip()
    if "url" in payload:
        items[index]["url"] = str(payload["url"]).strip()

    _save_data(data)
    return JSONResponse({"status": "updated", "data": data})


@router.delete("/trainer/api/videos/{index}")
def trainer_delete_video(index: int, x_trainer_key: str = Header(default=None)):
    if not _check_auth(x_trainer_key):
        return _unauthorized()

    data = _load_data()
    items = data["video_library"]
    if index < 0 or index >= len(items):
        return JSONResponse({"error": "Index out of range"}, status_code=404)

    removed = items.pop(index)
    _save_data(data)
    return JSONResponse({"status": "deleted", "removed": removed, "data": data})