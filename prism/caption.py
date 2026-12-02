"""VLM figure captioning. Public contract: ``caption_image(img_path) -> str``.

Backend chosen via ``PRISM_CAPTION_BACKEND`` env var:
  - ``stub`` (default): returns "" so figures are skipped at index time. Safe
    default because ``transformers`` is an optional dependency — live VLM
    captioning must be opted into explicitly.
  - ``qwen2vl``: local Qwen/Qwen2-VL-2B-Instruct via transformers. Requires
    ``transformers`` + ``torch`` installed.

Captions are cached on disk keyed by ``sha256(backend + model + image_bytes)`` so
different backends (or model versions) don't share cache entries — a stub run
producing "" no longer poisons a later Qwen2-VL run of the same image.
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

CACHE_DIR = Path(os.environ.get("PRISM_CAPTION_CACHE", ".caption_cache"))
DEFAULT_BACKEND = "stub"
QWEN_VL_MODEL = os.environ.get("PRISM_QWEN_VL_MODEL", "Qwen/Qwen2-VL-2B-Instruct")
STUB_MODEL_TAG = "stub"
PROMPT = (
    "Describe this figure precisely. Include axis labels, units, legend "
    "entries, visible values, and the trend or comparison being shown."
)


def _current_backend() -> str:
    return os.environ.get("PRISM_CAPTION_BACKEND", DEFAULT_BACKEND).lower()


def _model_tag(backend: str) -> str:
    if backend == "stub":
        return STUB_MODEL_TAG
    if backend == "qwen2vl":
        return QWEN_VL_MODEL
    raise ValueError(f"Unknown PRISM_CAPTION_BACKEND: {backend!r}")


def _cache_key(img_path: str | Path, backend: str, model_tag: str) -> str:
    h = hashlib.sha256()
    h.update(backend.encode("utf-8"))
    h.update(b"\x00")
    h.update(model_tag.encode("utf-8"))
    h.update(b"\x00")
    with open(img_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _cache_path(img_path: str | Path, backend: str, model_tag: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{_cache_key(img_path, backend, model_tag)}.txt"


def caption_image(img_path: str | Path) -> str:
    backend = _current_backend()
    model_tag = _model_tag(backend)
    cache = _cache_path(img_path, backend, model_tag)
    if cache.exists():
        return cache.read_text(encoding="utf-8")

    if backend == "stub":
        caption = ""
    else:
        caption = _qwen2vl_caption(str(img_path))

    cache.write_text(caption, encoding="utf-8")
    return caption


@lru_cache(maxsize=1)
def _qwen2vl():
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN_VL_MODEL, torch_dtype="auto", device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(QWEN_VL_MODEL)
    return model, processor


def _qwen2vl_caption(img_path: str) -> str:
    from PIL import Image

    model, processor = _qwen2vl()
    image = Image.open(img_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(
        model.device
    )
    generated = model.generate(**inputs, max_new_tokens=256)
    decoded = processor.batch_decode(
        generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
    )[0]
    return decoded.strip()
