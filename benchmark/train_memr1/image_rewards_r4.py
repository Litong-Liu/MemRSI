#!/usr/bin/env python3
"""
image_rewards_r4.py — the two image-specific reward terms of reward version "r4".

    R_total = R_existing + lambda_g * R_ground + lambda_c * R_contrast

R_existing is whatever compute_episode_rewards() produced (reward version "r3": downstream
QA reward + behaviour / hallucination penalties + name coverage). This module never touches it;
the trainer calls apply_r4_image_rewards() AFTER compute_episode_rewards() and only when
--reward_version r4 is selected, so the r3 path is bit-for-bit what it was.

1. Visual grounding   R_ground = mean_k r_k,  r_k in {-1, 0, +1}
   For every image memory the rollout wrote in this episode, a FROZEN VLM judge lists the
   atomic, directly observable visual claims the memory makes and labels each against the
   pixels of the referenced image: supported +1 / uncertain 0 / contradicted -1. Scores are
   averaged per memory, then across the rollout's image memories. Identity, ownership, names
   and conversation relationships are explicitly NOT judged from pixels (they stay with the
   existing text-grounding / hallucination terms).

2. Image contrast      R_contrast = S(M, I+) - S(M, I-),   S in [0, 1]
   Same judge scores how well the memory's visual content fits the TRUE image I+ and a HARD
   NEGATIVE I-. Caption and dialogue context are identical in both calls; only the pixels are
   swapped, so the gap measures image dependence, not text differences. A memory generic enough
   to fit both images earns ~0.

Design decisions (see the docstrings below for the reasoning)
  * Judge = Gemini (default gemini-3.1-pro-preview, low thinking) over Vertex express REST; calls
    for one episode are de-duplicated and run in parallel. An Ollama vision model is an optional
    local alternative. Either way the judge is never the policy -> frozen.
  * Claim parsing + labelling happen in ONE judge call (halves the cost); the judge returns
    JSON {"claims": [{"claim": ..., "label": ...}]}.
  * The hard negative is chosen ONCE per (dialogue, image) and shared by all G rollouts of the
    group, otherwise the group-relative advantage would compare negatives, not memories.
    Pool = other images of the same session first, then of the same conversation (training
    episodes only); ranked by caption similarity (cheap, deterministic). No CLIP/embedding score
    is used as a reward anywhere.
  * No image memory / no usable negative -> the term is 0 for that rollout (neutral).
  * Every judge failure degrades to a neutral 0 and is counted in the logs; the judge can never
    crash a training run.

Nothing here imports torch or the rest of the pipeline.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

LABEL_SCORE = {"supported": 1.0, "uncertain": 0.0, "contradicted": -1.0}
_COMPAT_LEVELS = {0: 0.0, 1: 0.25, 2: 0.5, 3: 0.75, 4: 1.0}

GROUND_SYSTEM = (
    "You verify short memory notes against an image. You judge ONLY what is directly observable "
    "in the pixels: objects, scene, actions, colours, counts, layout, chart or screen content, "
    "visible text, and other visible attributes.\n"
    "You must NOT judge, and must skip entirely: who a person or pet is, names, ownership, who "
    "shared the image, why it was shared, dates, relationships to a conversation, feelings, "
    "intentions or meaning. A name counts only if it is printed as visible text in the image."
)
GROUND_USER = (
    "Memory note about the attached image:\n\"\"\"{memory}\"\"\"\n\n"
    "Step 1. Split the note into atomic VISUAL claims (each one a single directly observable "
    "statement about the image). Skip everything that is not a visual claim. At most {max_claims} claims.\n"
    "Step 2. Label each claim against the pixels:\n"
    "  supported    - clearly visible in the image\n"
    "  uncertain    - cannot be verified from the image (too small, ambiguous, or not visual)\n"
    "  contradicted - the image clearly shows otherwise\n"
    "Reply with JSON only: {{\"claims\": [{{\"claim\": \"...\", \"label\": \"supported|uncertain|contradicted\"}}]}}\n"
    "If the note makes no visual claim, reply {{\"claims\": []}}."
)
CONTRAST_SYSTEM = (
    "You rate how well the VISUAL content of a memory note fits an attached image. Judge only "
    "against the pixels of the attached image. The conversation excerpt and caption are context "
    "only and may describe a different image; never rate against them. Ignore names, ownership, "
    "who shared the image and why."
)
CONTRAST_USER = (
    "Context (may not describe this image):\n  conversation: {context}\n  caption: {caption}\n\n"
    "Memory note:\n\"\"\"{memory}\"\"\"\n\n"
    "How well does the visual content of the note fit the ATTACHED image?\n"
    "  4 - fits this image specifically: its distinguishing visual details are all present\n"
    "  3 - fits, with minor mismatches\n"
    "  2 - only generic content fits (it would fit many similar images equally well)\n"
    "  1 - mostly does not fit\n"
    "  0 - does not fit, or the note has no visual content\n"
    "Reply with JSON only: {{\"score\": 0-4}}"
)


# =============================================================================
# Frozen VLM judges. Both expose  ask(system, user, image_path, num_predict) -> dict | None
# =============================================================================
class _JudgeBase:
    """Shared image encoding + thread-safe counters (Gemini calls run in parallel)."""

    def __init__(self, image_max_pixels: int) -> None:
        import threading
        self.image_max_pixels = int(image_max_pixels)
        self._img_cache: Dict[str, str] = {}
        self._lock = threading.Lock()
        self.calls = 0
        self.failures = 0
        self.seconds = 0.0
        self.last_error = ""

    def _count(self, seconds: float, failed: bool, error: str = "") -> None:
        with self._lock:
            self.calls += 1
            self.seconds += seconds
            if failed:
                self.failures += 1
                self.last_error = error[:300]

    def _encode(self, path: str) -> str:
        if path in self._img_cache:
            return self._img_cache[path]
        from PIL import Image                      # always PIL -> RGB -> JPEG (dataset has WEBP-as-.jpg)
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            if self.image_max_pixels and w * h > self.image_max_pixels:
                s = (self.image_max_pixels / float(w * h)) ** 0.5
                im = im.resize((max(28, int(w * s)), max(28, int(h * s))))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        self._img_cache[path] = b64
        return b64


def _read_gemini_key() -> str:
    """Same credential convention as generate_expert_trajectories.py (Vertex express mode)."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        p = os.path.expanduser("~/.gemini_api_key")
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as fh:
                key = fh.read().strip()
    if not key:
        raise RuntimeError("Gemini judge: GEMINI_API_KEY is not set and ~/.gemini_api_key is unavailable")
    return key


class GeminiVLMJudge(_JudgeBase):
    """
    DEFAULT judge for reward version r4 (user decision 2026-09-19: gemini-3.1-pro-preview, not the
    2.5 family). Vertex AI express-mode REST
    through `requests`, because google-genai is not installed in the qwen_sft training env.
    temperature 0, JSON response, retries on 408/409/429/5xx with backoff. Thread-safe.
    The API key travels in a header and is never logged.
    """
    ENDPOINT = "https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent"

    DEFAULT_MODEL = "gemini-3.1-pro-preview"      # user decision 2026-09-19 (same model as the teacher)

    def __init__(self, model: str = "", image_max_pixels: int = 1003520,
                 timeout: float = 180.0, max_retries: int = 4, thinking: str = "low",
                 seed: int = 42, api_key: Optional[str] = None) -> None:
        super().__init__(image_max_pixels)
        self.model = model or self.DEFAULT_MODEL
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        if thinking not in ("off", "low", "medium", "high"):
            raise ValueError("thinking must be off|low|medium|high")
        self.thinking = thinking
        self.seed = int(seed)
        self._key = api_key or _read_gemini_key()
        self._send_thinking = True

    def ask(self, system: str, user: str, image_path: str, num_predict: int) -> Optional[Dict[str, Any]]:
        import requests
        t0 = time.time()
        err = ""
        try:
            # thought tokens count against maxOutputTokens, so leave room for them when thinking is on
            budget = max(256, int(num_predict)) + (0 if self.thinking == "off" else 4096)
            gen_cfg: Dict[str, Any] = {"temperature": 0, "seed": self.seed, "responseMimeType": "application/json",
                                       "maxOutputTokens": budget}
            if self._send_thinking:
                gen_cfg["thinkingConfig"] = ({"thinkingBudget": 0} if self.thinking == "off"
                                             else {"thinkingLevel": self.thinking.upper()})
            body = {"systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [
                        {"inlineData": {"mimeType": "image/jpeg", "data": self._encode(image_path)}},
                        {"text": user}]}],
                    "generationConfig": gen_cfg}
            url = self.ENDPOINT.format(model=self.model)
            for attempt in range(self.max_retries):
                r = requests.post(url, json=body, timeout=self.timeout,
                                  headers={"x-goog-api-key": self._key, "Content-Type": "application/json"})
                if r.status_code == 200:
                    cands = (r.json().get("candidates") or [{}])
                    parts = ((cands[0].get("content") or {}).get("parts") or [])
                    text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
                    out = _loads_lenient(text)
                    err = "" if out is not None else f"unparseable judge output: {text[:120]!r}"
                    return out
                err = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code == 400 and "thinking" in r.text.lower() and "thinkingConfig" in gen_cfg:
                    gen_cfg.pop("thinkingConfig", None)       # model does not accept a thinking budget
                    self._send_thinking = False
                    continue
                if r.status_code not in (408, 409, 429) and r.status_code < 500:
                    return None
                time.sleep(min(30.0, 2.0 * (attempt + 1)))
            return None
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            return None
        finally:
            self._count(time.time() - t0, failed=bool(err), error=err)


class OllamaVLMJudge(_JudgeBase):
    """Optional local judge (any Ollama vision model). temperature 0 + seed, think off, JSON output."""

    def __init__(self, base_url: str, model: str, image_max_pixels: int = 1003520,
                 num_ctx: int = 8192, timeout: float = 180.0, seed: int = 42,
                 keep_alive: str = "2h") -> None:
        super().__init__(image_max_pixels)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = int(num_ctx)
        self.timeout = float(timeout)
        self.seed = int(seed)
        self.keep_alive = keep_alive

    def ask(self, system: str, user: str, image_path: str, num_predict: int) -> Optional[Dict[str, Any]]:
        """One judged call -> parsed JSON dict, or None on any failure."""
        import requests
        t0 = time.time()
        err = ""
        try:
            payload = {
                "model": self.model, "stream": False, "think": False, "format": "json",
                "keep_alive": self.keep_alive,
                "options": {"temperature": 0, "seed": self.seed, "num_ctx": self.num_ctx,
                            "num_predict": int(num_predict)},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user, "images": [self._encode(image_path)]}],
            }
            r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            r.raise_for_status()
            content = ((r.json().get("message") or {}).get("content") or "").strip()
            out = _loads_lenient(content)
            if out is None:
                err = f"unparseable judge output: {content[:120]!r}"
            return out
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            return None
        finally:
            self._count(time.time() - t0, failed=bool(err), error=err)


def _loads_lenient(text: str) -> Optional[Dict[str, Any]]:
    try:
        v = json.loads(text)
        return v if isinstance(v, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", text or "", flags=re.S)
        if not m:
            return None
        try:
            v = json.loads(m.group(0))
            return v if isinstance(v, dict) else None
        except Exception:
            return None


# =============================================================================
# Image pool + hard negatives
# =============================================================================
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("a an the of in on at to for and or is are with by from as that this it its photo photography "
            "image picture showing shows".split())


def _tokens(s: str) -> set:
    return {w for w in _WORD.findall(str(s).lower()) if w not in _STOP and len(w) > 2}


def _obs_images(obs: Dict[str, Any]) -> List[Dict[str, Any]]:
    ims = obs.get("images")
    if isinstance(ims, list) and ims:
        return [im for im in ims if isinstance(im, dict)]
    im = obs.get("image")
    return [im] if isinstance(im, dict) and im.get("path") else []


def build_image_pool(episodes: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    data_name -> img_id -> {path, caption, context, session_id}. Built once from the TRAINING
    episodes handed to the trainer, so a negative can never come from a session that is not in
    the training set (keeps the 40/60 time split clean even on the reward side).
    """
    pool: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for ep in episodes:
        d = pool.setdefault(str(ep.get("data_name", "")), {})
        for obs in ep.get("segment_turns") or []:
            for im in _obs_images(obs):
                iid, path = str(im.get("img_id", "") or ""), str(im.get("path", "") or "")
                if not iid or not path or not os.path.isfile(path):
                    continue
                d[iid] = {"path": path, "caption": str(im.get("caption", "") or ""),
                          "context": str(obs.get("text", "") or "")[:600],
                          "session_id": str(ep.get("session_id", "") or
                                            (obs.get("metadata") or {}).get("session_id", ""))}
    return pool


def pick_hard_negative(img_id: str, entry: Dict[str, Any],
                       images: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """
    Most caption-similar OTHER image, preferring the same session, then the same conversation.
    Deterministic (ties broken by img_id) so every rollout of a group sees the same negative.
    Images that are byte-identical files (LoCoMo reuses some URLs) are excluded.
    """
    cap = _tokens(entry.get("caption", ""))

    def rank(pool_ids: List[str]) -> Optional[str]:
        best = None
        for other in sorted(pool_ids):
            o = images[other]
            if o["path"] == entry["path"]:
                continue
            oc = _tokens(o.get("caption", ""))
            sim = len(cap & oc) / max(1, len(cap | oc))
            if best is None or sim > best[0]:
                best = (sim, other)
        return best[1] if best else None

    others = [i for i in images if i != img_id]
    same = [i for i in others if images[i].get("session_id") == entry.get("session_id")]
    return rank(same) or rank(others)


# =============================================================================
# Scoring
# =============================================================================
def _mask_ids(text: str) -> str:
    """Hide image ids so the judge cannot key on them."""
    return re.sub(r"\S*IMG_\d+\S*", "<image>", text or "")


def image_memories_of_rollout(final_records: Sequence[Dict[str, Any]],
                              session_img_ids: set) -> List[Tuple[str, str]]:
    """[(memory text, img_id)] for records that attach one of THIS episode's images
    (first such image per record; records from earlier sessions are not re-judged)."""
    out = []
    for rec in final_records:
        ims = rec.get("images") if isinstance(rec.get("images"), list) else []
        if not ims and isinstance(rec.get("image"), dict):
            ims = [rec["image"]]
        for im in ims:
            iid = str(im.get("img_id", "")) if isinstance(im, dict) else str(im)
            if iid in session_img_ids:
                text = str(rec.get("text", "") or "").strip()
                if text:
                    out.append((text, iid))
                break
    return out


class R4ImageRewards:
    def __init__(self, judge: Any, image_pool: Dict[str, Dict[str, Dict[str, Any]]],
                 max_memories_per_rollout: int = 12, max_claims: int = 6, workers: int = 1) -> None:
        self.judge = judge
        self.pool = image_pool
        self.max_memories = int(max_memories_per_rollout)
        self.max_claims = int(max_claims)
        self.workers = max(1, int(workers))      # >1 only for an API judge; an Ollama sidecar is serial
        self._cache: Dict[str, Any] = {}
        self._neg: Dict[Tuple[str, str], Optional[str]] = {}

    # -- which (memory, image, negative) triples a rollout contributes --------------
    def plan(self, data_name: str, final_records: Sequence[Dict[str, Any]],
             session_img_ids: set) -> Tuple[List[Tuple[str, str, Dict[str, Any], Optional[str]]], int]:
        images = self.pool.get(data_name, {})
        mems = [(t, i) for t, i in image_memories_of_rollout(final_records, session_img_ids) if i in images]
        skipped = max(0, len(mems) - self.max_memories)
        out = []
        for text, iid in mems[: self.max_memories]:
            if (data_name, iid) not in self._neg:
                self._neg[(data_name, iid)] = pick_hard_negative(iid, images[iid], images)
            out.append((text, iid, images[iid], self._neg[(data_name, iid)]))
        return out, skipped

    def prefetch(self, data_name: str, plans: Sequence[Sequence[Tuple[str, str, Dict[str, Any], Optional[str]]]]) -> None:
        """Run every judge call the episode needs, de-duplicated, in parallel; results land in the
        cache so the per-rollout scoring below is pure lookups."""
        if self.workers <= 1:
            return
        images = self.pool.get(data_name, {})
        todo: Dict[str, Callable[[], Any]] = {}
        for plan in plans:
            for text, _iid, entry, neg in plan:
                k = self._key("g", text, entry["path"])
                if k not in self._cache:
                    todo[k] = (lambda t=text, p=entry["path"]: self.grounding(t, p))
                for path in ([entry["path"]] + ([images[neg]["path"]] if neg else [])):
                    k = self._key("c", text, path, entry["context"], entry["caption"])
                    if k not in self._cache:
                        todo[k] = (lambda t=text, p=path, e=entry: self.compatibility(t, p, e["context"], e["caption"]))
        if not todo:
            return
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            list(ex.map(lambda fn: fn(), todo.values()))

    # -- judge wrappers (cached on exact text + image) --------------------------
    def _key(self, kind: str, *parts: str) -> str:
        return kind + ":" + hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()

    def grounding(self, memory: str, image_path: str) -> Tuple[Optional[float], List[Dict[str, Any]]]:
        """(mean claim score in [-1,1] or None if the judge failed, judged claims)."""
        k = self._key("g", memory, image_path)
        if k not in self._cache:
            out = self.judge.ask(GROUND_SYSTEM,
                                 GROUND_USER.format(memory=_mask_ids(memory), max_claims=self.max_claims),
                                 image_path, num_predict=512)
            if out is None or not isinstance(out.get("claims"), list):
                self._cache[k] = (None, [])
            else:
                claims = []
                for c in out["claims"][: self.max_claims]:
                    if isinstance(c, dict) and str(c.get("label", "")).strip().lower() in LABEL_SCORE:
                        claims.append({"claim": str(c.get("claim", ""))[:200],
                                       "label": str(c["label"]).strip().lower()})
                # no visual claim at all -> neutral 0: nothing grounded, nothing contradicted
                score = sum(LABEL_SCORE[c["label"]] for c in claims) / len(claims) if claims else 0.0
                self._cache[k] = (score, claims)
        return self._cache[k]

    def compatibility(self, memory: str, image_path: str, context: str, caption: str) -> Optional[float]:
        k = self._key("c", memory, image_path, context, caption)
        if k not in self._cache:
            out = self.judge.ask(CONTRAST_SYSTEM,
                                 CONTRAST_USER.format(memory=_mask_ids(memory), context=context or "(none)",
                                                      caption=caption or "(none)"),
                                 image_path, num_predict=32)
            val = None
            if out is not None:
                try:
                    val = _COMPAT_LEVELS.get(int(round(float(out.get("score")))))
                except Exception:
                    val = None
            self._cache[k] = val
        return self._cache[k]

    # -- one rollout -------------------------------------------------------------
    def score_rollout(self, data_name: str, final_records: Sequence[Dict[str, Any]],
                      session_img_ids: set, plan=None, skipped: int = 0) -> Dict[str, Any]:
        images = self.pool.get(data_name, {})
        if plan is None:
            plan, skipped = self.plan(data_name, final_records, session_img_ids)
        mems = plan
        g_scores, s_pos, s_neg, n_claims, labels = [], [], [], 0, {"supported": 0, "uncertain": 0, "contradicted": 0}
        judge_fail = 0
        for text, iid, entry, neg in mems:
            g, claims = self.grounding(text, entry["path"])
            if g is None:
                judge_fail += 1
            else:
                g_scores.append(g)
                n_claims += len(claims)
                for c in claims:
                    labels[c["label"]] += 1
            if neg is None:
                continue
            # SAME context + caption in both calls; only the pixels change
            sp = self.compatibility(text, entry["path"], entry["context"], entry["caption"])
            sn = self.compatibility(text, images[neg]["path"], entry["context"], entry["caption"])
            if sp is None or sn is None:
                judge_fail += 1
                continue
            s_pos.append(sp)
            s_neg.append(sn)
        mean = lambda xs: (sum(xs) / len(xs)) if xs else None
        r_ground = mean(g_scores) or 0.0
        r_contrast = (mean(s_pos) - mean(s_neg)) if s_pos else 0.0
        return {"r_ground": float(r_ground), "r_contrast": float(r_contrast),
                "s_pos": mean(s_pos), "s_neg": mean(s_neg),
                "image_memories": len(mems), "image_memories_skipped": skipped,
                "visual_claims": n_claims, "claim_labels": labels,
                "contrast_pairs": len(s_pos), "judge_failures": judge_fail}


def apply_r4_image_rewards(r4: R4ImageRewards, episode_row: Dict[str, Any], rollouts: Sequence[Any],
                           lambda_ground: float = 0.2, lambda_contrast: float = 0.2) -> None:
    """
    Add the two image terms to ro.reward IN PLACE and record every component in ro.behavior:
      reward_existing, r_ground, r_contrast, s_pos, s_neg (+ counts). Call right after
      compute_episode_rewards(); rollouts of an episode with no image are left untouched
      (both terms 0), so text-only episodes behave exactly like reward version r3.
    """
    session_img_ids = {str(im.get("img_id", "")) for obs in (episode_row.get("segment_turns") or [])
                       for im in _obs_images(obs) if im.get("img_id")}
    data_name = str(episode_row.get("data_name", ""))
    plans = [r4.plan(data_name, ro.final_records, session_img_ids) if session_img_ids else ([], 0)
             for ro in rollouts]
    r4.prefetch(data_name, [p for p, _ in plans])          # parallel, de-duplicated judge calls
    for ro, (plan, skipped) in zip(rollouts, plans):
        existing = float(ro.reward)
        parts = (r4.score_rollout(data_name, ro.final_records, session_img_ids, plan=plan, skipped=skipped)
                 if session_img_ids
                 else {"r_ground": 0.0, "r_contrast": 0.0, "s_pos": None, "s_neg": None, "image_memories": 0,
                       "image_memories_skipped": 0, "visual_claims": 0, "claim_labels": {},
                       "contrast_pairs": 0, "judge_failures": 0})
        ro.reward = existing + lambda_ground * parts["r_ground"] + lambda_contrast * parts["r_contrast"]
        if not isinstance(ro.behavior, dict):
            ro.behavior = {}
        ro.behavior.update({"reward_version": "r4", "reward_existing": existing, **parts})


# keys the trainer copies into its per-episode behaviour summary (mean over rollouts, None-safe)
R4_LOG_KEYS = ("reward_existing", "r_ground", "r_contrast", "s_pos", "s_neg")
R4_SUM_KEYS = ("image_memories", "visual_claims", "contrast_pairs", "judge_failures", "image_memories_skipped")


# =============================================================================
# Self-test with a stub judge (no GPU, no network):  python image_rewards_r4.py
# =============================================================================
def _self_test() -> None:
    import tempfile
    from types import SimpleNamespace
    from PIL import Image

    tmp = tempfile.mkdtemp(prefix="r4_selftest_")
    paths = {}
    for name, colour in (("A", (200, 30, 30)), ("B", (30, 30, 200)), ("C", (30, 200, 30))):
        paths[name] = os.path.join(tmp, f"{name}.jpg")
        Image.new("RGB", (64, 64), colour).save(paths[name])

    def obs(iid, p, cap, text):
        return {"text": text, "images": [{"img_id": iid, "path": p, "caption": cap}], "metadata": {"session_id": "S1"}}

    ep = {"data_name": "dlg", "session_id": "S1",
          "segment_turns": [obs("S1:IMG_001", paths["A"], "a daily glucose dashboard", "user: first screen"),
                            obs("S1:IMG_002", paths["B"], "a daily glucose dashboard summary", "user: second screen")]}
    other = {"data_name": "dlg", "session_id": "S2",
             "segment_turns": [obs("S2:IMG_001", paths["C"], "a banana and yogurt", "user: snack")]}
    pool = build_image_pool([ep, other])
    assert set(pool["dlg"]) == {"S1:IMG_001", "S1:IMG_002", "S2:IMG_001"}
    # hard negative: same session + most similar caption, deterministic
    assert pick_hard_negative("S1:IMG_001", pool["dlg"]["S1:IMG_001"], pool["dlg"]) == "S1:IMG_002"

    class StubJudge:            # "red" is true of image A only; "dashboard" is generic (fits A and B)
        calls = failures = 0
        seconds = 0.0

        def ask(self, system, user, image_path, num_predict):
            self.calls += 1
            memory = user.split('"""')[1]
            is_a = image_path == paths["A"]
            if "Split the note" in user:
                claims = []
                if "red" in memory:
                    claims.append({"claim": "it is red", "label": "supported" if is_a else "contradicted"})
                if "blue" in memory:
                    claims.append({"claim": "it is blue", "label": "contradicted" if is_a else "supported"})
                if "dashboard" in memory:
                    claims.append({"claim": "a dashboard", "label": "supported"})
                return {"claims": claims}
            if "red" in memory:
                return {"score": 4 if is_a else 0}
            return {"score": 2}                       # generic note fits both images equally

    def rollout(text, reward):
        return SimpleNamespace(reward=reward, behavior={}, final_records=[
            {"text": "old record from an earlier session", "images": [{"img_id": "S0:IMG_009"}]},
            {"text": text, "images": [{"img_id": "S1:IMG_001", "role": "primary"}]},
            {"text": "a fact with no image", "images": []}])

    ros = [rollout("S1:IMG_001 shows a red dashboard", 0.50),          # specific + true
           rollout("S1:IMG_001 shows a dashboard", 0.50),              # generic
           rollout("S1:IMG_001 shows a blue dashboard", 0.50)]         # contradicted detail
    r4 = R4ImageRewards(StubJudge(), pool)
    apply_r4_image_rewards(r4, ep, ros, lambda_ground=0.2, lambda_contrast=0.2)
    b = [r.behavior for r in ros]
    assert b[0]["r_ground"] == 1.0 and b[0]["r_contrast"] == 1.0 and abs(ros[0].reward - 0.90) < 1e-9, b[0]
    assert b[1]["r_ground"] == 1.0 and b[1]["r_contrast"] == 0.0 and abs(ros[1].reward - 0.70) < 1e-9, b[1]
    assert b[2]["r_ground"] == 0.0 and b[2]["r_contrast"] == 0.0 and abs(ros[2].reward - 0.50) < 1e-9, b[2]
    assert all(x["image_memories"] == 1 and x["reward_existing"] == 0.50 for x in b)
    assert b[0]["s_pos"] == 1.0 and b[0]["s_neg"] == 0.0

    # parallel prefetch (API judge) must give exactly the same rewards as the serial path
    ros_par = [rollout("S1:IMG_001 shows a red dashboard", 0.50), rollout("S1:IMG_001 shows a dashboard", 0.50),
               rollout("S1:IMG_001 shows a blue dashboard", 0.50)]
    par_judge = StubJudge()
    apply_r4_image_rewards(R4ImageRewards(par_judge, pool, workers=4), ep, ros_par)
    assert [round(r.reward, 9) for r in ros_par] == [round(r.reward, 9) for r in ros], [r.reward for r in ros_par]
    assert par_judge.calls == 9, par_judge.calls          # 3 memories x (1 grounding + 2 compatibility), no repeats

    # text-only episode: rewards untouched, terms zero
    txt_ep = {"data_name": "dlg", "session_id": "S3", "segment_turns": [{"text": "user: hi", "images": []}]}
    ro = rollout("anything", 0.33)
    apply_r4_image_rewards(r4, txt_ep, [ro])
    assert ro.reward == 0.33 and ro.behavior["r_ground"] == 0.0 and ro.behavior["image_memories"] == 0

    # judge outage: neutral, never raises
    class DeadJudge(StubJudge):
        def ask(self, *a, **k):
            return None
    ro = rollout("S1:IMG_001 shows a red dashboard", 0.40)
    apply_r4_image_rewards(R4ImageRewards(DeadJudge(), pool), ep, [ro])
    assert ro.reward == 0.40 and ro.behavior["judge_failures"] >= 1
    print("image_rewards_r4 self-test OK")


if __name__ == "__main__":
    _self_test()
