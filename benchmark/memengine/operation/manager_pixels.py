#!/usr/bin/env python3
"""
manager_pixels.py — everything the OPTIONAL "pixel_instruction" manager mode needs to show
image pixels to the manager.

Active ONLY when MEMORY_R1_MANAGER_PROMPT_VERSION=pixel_instruction. With the default
("original") every function here is a no-op / never called, so the text-only pipeline is
byte-for-byte what it was.

What the mode does
  * prompt   : each NEW image block gets a `pixels: <|vision_start|><|image_pad|><|vision_end|>`
               line right after its `path:` line (Existing memories stay text-only);
  * inputs   : the prompt + the session's image files go through the model's processor, so the
               manager receives real image tokens (generation, policy log-probs, reference log-probs);
  * outputs  : the manager emits image objects as {img_id, role} only; the harness fills path /
               caption / round / date from the img_id (memory_manager.fill_image_objects).

Used by BOTH memengine/operation/MemoryR1Store.py (evaluation write path) and
benchmark/train_memr1/{episode_rollout,train_manager_grpo_episodes}.py (GRPO), so training and
inference build identical manager inputs.

Supported policy: Qwen3.5 (Qwen3VLProcessor; raw-text prompts with the placeholder expand to
image tokens, 0.5 MP = 484 tokens). Other architectures are refused.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

VISION_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
_NEW_BLOCK_MARKER = "\n\nNew incoming conversation:\n"
SUPPORTED_MODEL_TYPES = ("qwen3_5", "qwen3_5_moe")

_PROCESSORS: Dict[str, Any] = {}


def enabled() -> bool:
    """True iff the pixel_instruction prompt is selected."""
    from memengine.operation import memory_manager as mm
    return bool(mm.MANAGER_PROMPT_EXPECTS_PIXELS)


def image_max_pixels() -> int:
    """Per-image pixel budget for the MANAGER (not the answerer). 0.5 MP ~ 484 vision tokens."""
    return int(os.environ.get("MEMORY_R1_MANAGER_IMAGE_MAX_PIXELS", "524288") or 524288)


def check_model_type(model_type: str, component: str) -> None:
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise NotImplementedError(
            f"{component}: pixel_instruction mode supports {SUPPORTED_MODEL_TYPES} managers only "
            f"(got model_type={model_type!r}).")


def get_processor(model_path: str) -> Any:
    if model_path not in _PROCESSORS:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        tok = proc.tokenizer
        tok.padding_side = "left"
        tok.truncation_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        _PROCESSORS[model_path] = proc
    return _PROCESSORS[model_path]


_ACTIVE: Dict[str, Any] = {"processor": None}


def set_active_processor(processor: Any) -> None:
    """The trainer loads ONE policy; it registers that policy's processor here so the rollout and
    log-prob helpers (which only receive a tokenizer) can build image inputs."""
    _ACTIVE["processor"] = processor


def active_processor() -> Any:
    proc = _ACTIVE["processor"]
    if proc is None:
        raise NotImplementedError("pixel_instruction mode: no processor registered "
                                  "(manager_pixels.set_active_processor was never called)")
    return proc


def _obs_list(observation: Any) -> List[Dict[str, Any]]:
    return list(observation) if isinstance(observation, (list, tuple)) else [observation]


def _obs_images(obs: Dict[str, Any]) -> List[Dict[str, Any]]:
    ims = obs.get("images") if isinstance(obs, dict) else None
    if isinstance(ims, list) and ims:
        return [im for im in ims if isinstance(im, dict)]
    im = obs.get("image") if isinstance(obs, dict) else None
    return [im] if isinstance(im, dict) and im.get("path") else []


def insert_pixel_lines(prompt: str, observation: Any) -> Tuple[str, List[str]]:
    """
    Add a `pixels:` line after the `path:` line of every NEW image whose file exists.
    Returns (prompt, image paths in the order their placeholders appear). Images with a missing
    file keep their text block only (caption-only for that image, exactly like today).
    """
    cut = prompt.rfind(_NEW_BLOCK_MARKER)
    if cut < 0:
        return prompt, []
    head, tail = prompt[:cut], prompt[cut:]
    paths: List[str] = []
    search_from = 0
    for obs in _obs_list(observation):
        for im in _obs_images(obs):
            p = str(im.get("path", "") or "")
            if not p or not os.path.isfile(p):
                continue
            m = re.compile(r"^([ \t]*)path: " + re.escape(p) + r"[ \t]*$", flags=re.M).search(tail, search_from)
            if not m:
                continue
            line = f"\n{m.group(1)}pixels: {VISION_PLACEHOLDER}"
            tail = tail[: m.end()] + line + tail[m.end():]
            search_from = m.end() + len(line)
            paths.append(p)
    assert tail.count(VISION_PLACEHOLDER) == len(paths), "pixel placeholder / image count mismatch"
    return head + tail, paths


def load_image(path: str, max_pixels: Optional[int] = None) -> Any:
    from PIL import Image
    max_pixels = int(max_pixels or image_max_pixels())
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = (max_pixels / float(w * h)) ** 0.5
    if s < 1:
        im = im.resize((max(32, int(w * s) // 32 * 32), max(32, int(h * s) // 32 * 32)))
    return im


def build_inputs(processor: Any, prompts: Sequence[str],
                 image_paths_per_prompt: Sequence[Sequence[str]]) -> Dict[str, Any]:
    """Tokenise prompts that contain pixel placeholders together with their images (left padded)."""
    images = [[load_image(p) for p in paths] for paths in image_paths_per_prompt]
    if not any(images):
        return dict(processor.tokenizer(list(prompts), return_tensors="pt", padding=True, truncation=False))
    flat = [im for row in images for im in row]
    return dict(processor(text=list(prompts), images=flat, return_tensors="pt", padding=True))


def _self_test() -> None:
    import tempfile
    from PIL import Image
    tmp = tempfile.mkdtemp(prefix="mpix_")
    a, b = os.path.join(tmp, "a.jpg"), os.path.join(tmp, "b.jpg")
    Image.new("RGB", (2000, 1000), (200, 10, 10)).save(a)
    Image.new("RGB", (64, 64), (10, 10, 200)).save(b)
    obs = [{"text": "u: x", "images": [{"img_id": "S1:IMG_001", "path": a, "caption": "c"}]},
           {"text": "u: y", "images": []},
           {"text": "u: z", "images": [{"img_id": "S1:IMG_002", "path": b, "caption": "d"},
                                       {"img_id": "S1:IMG_003", "path": os.path.join(tmp, "missing.jpg")}]}]
    prompt = ("SYSTEM\n\nExisting memories:\n  Image 0.0:\n    img_id: OLD\n    path: " + a + "\n    caption: old"
              "\n\nNew incoming conversation:\nObservation 0\nimages:\n  Image 0.0:\n    img_id: S1:IMG_001\n    path: " + a +
              "\n    caption: c\n\nObservation 2\nimages:\n  Image 2.0:\n    img_id: S1:IMG_002\n    path: " + b +
              "\n    caption: d\n  Image 2.1:\n    img_id: S1:IMG_003\n    path: " + os.path.join(tmp, "missing.jpg") +
              "\n\nReturn JSON only.")
    out, paths = insert_pixel_lines(prompt, obs)
    assert paths == [a, b], paths
    head = out[: out.rfind(_NEW_BLOCK_MARKER)]
    assert VISION_PLACEHOLDER not in head, "existing memories must stay text-only"
    assert out.count(VISION_PLACEHOLDER) == 2
    assert out.index("pixels:") > out.index("New incoming conversation")
    assert f"    path: {a}\n    pixels: {VISION_PLACEHOLDER}\n    caption: c" in out
    assert "missing.jpg\n    pixels" not in out
    im = load_image(a, 524288)
    assert im.size[0] * im.size[1] <= 524288 and im.size[0] % 32 == 0 and im.size[1] % 32 == 0, im.size
    assert load_image(b, 524288).size == (64, 64)
    assert insert_pixel_lines("no marker here", obs) == ("no marker here", [])
    print("manager_pixels self-test OK")


if __name__ == "__main__":
    _self_test()
