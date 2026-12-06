#!/usr/bin/env python3
"""Convert external benchmarks into the Mem-Gallery dialogue schema.

Output tree (per benchmark):  benchmark/data_ext/<bench>/
    dialog/<data_name>.json        character_profile / multi_session_dialogues / human-annotated QAs
    image/<data_name>/<file>       images referenced as ../image/<data_name>/<file>
    all_qa.jsonl                   one row per QA (same core fields as benchmark/splits/all_qa.jsonl
                                   + native_category / native_answer / evidence_image_missing / extra)
    data_names.txt                 dialogue list, one per line
    CONVERSION_REPORT.json         per-dialogue counts
Run with:  MEM_GALLERY_DATA_ROOT=benchmark/data_ext/<bench> python benchmark/run/run_bench.py --data_name <name> ...

Adapters
  locomo   two human speakers -> one round per turn (speaker_a = user (<name>), speaker_b_label = friend (<name>));
           real image when the crawl recovered it, else the BLIP caption is appended to the turn text;
           categories 1 multi-hop / 2 temporal / 3 open-domain / 4 single-hop / 5 adversarial -> point AR, gold "Not mentioned."
  memeye   schema already Mem-Gallery; image paths rewritten; MCQ expanded into its 4 option rotations
           (point MCQ, gold = letter) and merged with the open-ended mirror (point OPEN) when both files share
           identical dialogues (7/8 tasks), else two dialogues (<task>, <task>_Open).
  memlens  195-question canonical agent subset of the 32k split; one dialogue per question; sessions sorted
           chronologically and renamed D<k>; user+assistant turns paired into rounds; question date prepended;
           answer_refusal -> point AR, gold "Not mentioned." (native answer kept).
  longmemeval  cleaned LongMemEval-S release; one independent dialogue per question; timestamped sessions are
           renamed D<k>, paired into rounds, and retain has_answer evidence labels; abstention question IDs
           use point AR and the shared "Not mentioned." evaluation answer while retaining the native answer.
  longmemevalv2  LongMemEval-v2 public small/medium haystack; one dialogue per domain-shared haystack, one
           session per agent trajectory, and one round per browser state. Accessibility trees remain text
           evidence while original state and question screenshots are linked as multimodal evidence.
  personamem  PersonaMem-v1 public 32k release; one dialogue per unique causal context prefix
           (shared_context_id, end_index_in_shared_context), with all questions at the same cutoff bundled
           together. Repeated system persona messages delimit source conversation blocks/sessions. Official
           multiple-choice options and answer letters are retained for benchmark-native accuracy.
"""
import argparse, ast, collections, csv, hashlib, io, json, os, re, shutil, sys
from datetime import datetime
from pathlib import Path
from PIL import Image

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REFUSAL = "Not mentioned."

# ----------------------------------------------------------------- helpers
def ensure(d): os.makedirs(d, exist_ok=True); return d

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def save_image(src_path, dst_path, max_side=None):
    """Copy an image; optionally downscale (longest side <= max_side) and re-encode as JPEG q90."""
    ensure(os.path.dirname(dst_path))
    with Image.open(src_path) as im:
        im.load(); w, h = im.size
        if max_side and max(w, h) > max_side:
            s = max_side / float(max(w, h)); im = im.convert("RGB").resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
            im.save(dst_path, "JPEG", quality=90); return im.size
    shutil.copyfile(src_path, dst_path); return (w, h)

def write_dialog(out_root, data_name, profile, sessions, qas):
    ensure(os.path.join(out_root, "dialog"))
    obj = {"character_profile": profile, "multi_session_dialogues": sessions, "human-annotated QAs": qas}
    with open(os.path.join(out_root, "dialog", f"{data_name}.json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)

def qa_row(bench, data_name, idx, qa, native_category, native_answer, evidence_image_missing=False, extra=None):
    return {"bench": bench, "data_name": data_name, "qa_index": idx, "id": f"{data_name}::qa_{idx:04d}",
            "qa_id": f"{data_name}::qa_{idx:04d}", "category": qa["point"], "native_category": native_category,
            "question": qa["question"], "answer": qa["answer"], "native_answer": native_answer,
            "session_id": qa.get("session_id", []), "clue": qa.get("clue", []),
            "evidence_image_missing": bool(evidence_image_missing), "extra": extra or {}}

def finish(out_root, rows, report):
    with open(os.path.join(out_root, "all_qa.jsonl"), "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_root, "data_names.txt"), "w") as f:
        for n in report["dialogues"]: f.write(n + "\n")
    report["totals"] = {k: sum(d.get(k, 0) for d in report["dialogues"].values()) for k in ("sessions", "rounds", "images", "images_missing", "question_images", "qas")}
    report["qas_by_category"] = dict(collections.Counter(r["category"] for r in rows))
    with open(os.path.join(out_root, "CONVERSION_REPORT.json"), "w") as f: json.dump(report, f, indent=1)
    print(json.dumps(report["totals"]), report["qas_by_category"])

# ----------------------------------------------------------------- LoCoMo
LOCOMO_CAT = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}

def convert_locomo(src, out_root, max_side):
    data = json.load(open(os.path.join(src, "repo", "data", "locomo10.json")))
    manifest = {(r["sample_id"], r["dia_id"], r["idx"]): r for r in json.load(open(os.path.join(src, "image_manifest.json")))}
    rows, report = [], {"bench": "locomo", "source": src, "dialogues": {}}
    for conv in data:
        sid = conv["sample_id"]; data_name = "locomo_" + sid.replace("-", "")
        c = conv["conversation"]; a, b = c["speaker_a"], c["speaker_b"]
        profile = {"name": a, "speaker_b_label": f"friend ({b})",
                   "persona_summary": f"A multi-session chat between two friends, {a} and {b}. Both share personal updates and photos.",
                   "traits": [], "conversation_style": "", "source": "LoCoMo (Maharana et al., 2024)", "source_sample_id": sid}
        keys = sorted([k for k in c if re.fullmatch(r"session_\d+", k)], key=lambda k: int(k.split("_")[1]))
        sessions, n_rounds, n_img, n_missing = [], 0, 0, 0; missing_turns = set()
        for k in keys:
            snum = int(k.split("_")[1]); dt_raw = c.get(f"{k}_date_time", "")
            try: dt = datetime.strptime(dt_raw, "%I:%M %p on %d %B, %Y"); date, tm = dt.strftime("%Y-%m-%d"), dt.strftime("%H:%M")
            except Exception: date, tm = dt_raw, ""
            rounds, img_counter = [], 0
            for t in c[k]:
                text = t.get("text", "") or ""; rid = t["dia_id"]
                rd = {"round": rid, "user": "", "assistant": "", "image_id": [], "input_image": [], "image_caption": [],
                      "speaker": t["speaker"], "source_time": tm}
                urls = t.get("img_url") or []; urls = [urls] if isinstance(urls, str) else urls
                cap = t.get("blip_caption") or ""
                if urls:
                    rec = manifest.get((sid, rid, 0))
                    if rec and rec.get("path") and os.path.exists(os.path.join(src, rec["path"])):
                        img_counter += 1; fname = f"D{snum}_IMG_{img_counter:03d}.jpg"
                        save_image(os.path.join(src, rec["path"]), os.path.join(out_root, "image", data_name, fname), max_side)
                        rd["image_id"] = [f"D{snum}:IMG_{img_counter:03d}"]; rd["input_image"] = [f"../image/{data_name}/{fname}"]
                        rd["image_caption"] = [cap]; rd["image_source"] = rec.get("source"); n_img += 1
                    else:
                        text = (text + "\n" if text else "") + f"[shared an image: {cap}]"
                        rd["image_missing"] = True; rd["image_url"] = urls[0]; rd["image_caption_fallback"] = cap
                        n_missing += 1; missing_turns.add(rid)
                if t["speaker"] == a: rd["user"] = text
                else: rd["assistant"] = text
                rounds.append(rd); n_rounds += 1
            sessions.append({"session_id": f"D{snum}", "date": date, "source_date_time": dt_raw, "dialogues": rounds})
        all_round_ids = {r["round"] for sx in sessions for r in sx["dialogues"]}
        qas = []
        for i, q in enumerate(conv["qa"]):
            cat = int(q.get("category", 0)); native = LOCOMO_CAT.get(cat, str(cat))
            ans = q.get("answer"); ans_s = ", ".join(map(str, ans)) if isinstance(ans, list) else ("" if ans is None else str(ans))
            gold = REFUSAL if cat == 5 else ans_s
            raw_ev = [str(e) for e in (q.get("evidence") or [])]
            ev = []  # LoCoMo evidence strings are hand-typed: "D8:6; D9:17", "D:11:26", "D30:05", "D9:1 D4:4" ...
            for e in raw_ev:
                for tok in re.split(r"[;,\s]+", e.strip()):
                    m = re.fullmatch(r"D:?0*(\d+):0*(\d+)", tok)
                    if m: ev.append(f"D{m.group(1)}:{m.group(2)}")
            ev = [e for e in ev if e in all_round_ids] or ev  # keep normalized ids that exist; else keep as-is for the trace
            sess = sorted({e.split(":")[0] for e in ev if ":" in e}, key=lambda s: int(re.sub(r"\D", "", s) or 0))
            qa = {"point": "AR" if cat == 5 else native, "question": q["question"], "answer": gold, "session_id": sess, "clue": ev,
                  "native_category": native, "native_answer": ans_s, "native_evidence": raw_ev, "evidence_image_missing": any(e in missing_turns for e in ev)}
            qas.append(qa)
            rows.append(qa_row("locomo", data_name, i, qa, native, ans_s, qa["evidence_image_missing"], {"locomo_category": cat}))
        write_dialog(out_root, data_name, profile, sessions, qas)
        report["dialogues"][data_name] = {"sessions": len(sessions), "rounds": n_rounds, "images": n_img, "images_missing": n_missing, "qas": len(qas)}
        print(f"{data_name}: sessions {len(sessions)} rounds {n_rounds} images {n_img} (+{n_missing} caption-only) qas {len(qas)}")
    finish(out_root, rows, report)

# ----------------------------------------------------------------- MemEye
def _memeye_rewrite_images(dialogues, src_img_root, out_root, data_name):
    n = 0; filled = 0
    for s in dialogues:
        counter = 0
        for r in s["dialogues"]:
            new = []
            paths = r.get("input_image") or []
            ids = list(r.get("image_id") or []); caps = r.get("image_caption") or []
            caps = [caps] if isinstance(caps, str) else list(caps)
            for j in range(len(paths)):  # fill missing ids/captions so id/caption/path stay aligned
                if j >= len(ids) or not ids[j]:
                    counter += 1; ids.insert(j, f"{s['session_id']}:IMG_{counter:03d}") if j >= len(ids) else ids.__setitem__(j, f"{s['session_id']}:IMG_{counter:03d}"); filled += 1
                if j >= len(caps): caps.append("")
            r["image_id"] = ids[:len(paths)]; r["image_caption"] = caps[:len(paths)]
            for p in paths:
                flat = p.replace("/", "__"); srcp = os.path.join(src_img_root, p); dst = os.path.join(out_root, "image", data_name, flat)
                if not os.path.exists(srcp): raise FileNotFoundError(srcp)
                if not os.path.exists(dst): save_image(srcp, dst, None)
                new.append(f"../image/{data_name}/{flat}"); n += 1
            r["input_image"] = new
    if filled: print(f"  note: {data_name}: synthesized {filled} missing image_id(s)")
    return n

def _memeye_levels(q):
    p = q.get("point"); x = y = None
    try: x = p[0][0] if isinstance(p[0], list) else p[0]; y = p[1][0] if isinstance(p[1], list) else p[1]
    except Exception: pass
    return x, y

def _memeye_expand_mcq(qas):
    out = []
    for q in qas:
        x, y = _memeye_levels(q)
        for ri, rot in enumerate(q.get("options") or []):
            letters = [L for L in "ABCDEF" if L in rot]
            text = q["question"].rstrip() + "\nOptions:\n" + "\n".join(f"{L}. {rot[L]}" for L in letters) + "\nAnswer with the option letter only."
            out.append(({"point": "MCQ", "question": text, "answer": rot["answer"], "session_id": q.get("session_id", []), "clue": q.get("clue", []),
                         "source_question_id": q.get("question_id"), "rotation": ri, "x_level": x, "y_level": y}, f"MCQ:{x}:{y}"))
    return out

def _memeye_open(qas):
    out = []
    for q in qas:
        x, y = _memeye_levels(q)
        out.append(({"point": "OPEN", "question": q["question"], "answer": q["answer"], "session_id": q.get("session_id", []), "clue": q.get("clue", []),
                     "source_question_id": q.get("question_id"), "x_level": x, "y_level": y}, f"OPEN:{x}:{y}"))
    return out

def convert_memeye(src, out_root):
    dlg_dir, img_dir = os.path.join(src, "data", "dialog"), os.path.join(src, "data", "image")
    tasks = sorted(f[:-5] for f in os.listdir(dlg_dir) if f.endswith(".json") and not f.startswith("concat") and not f.endswith("_Open.json"))
    rows, report = [], {"bench": "memeye", "source": src, "dialogues": {}}
    def emit(data_name, dialogues, qa_pairs, profile):
        n_img = _memeye_rewrite_images(dialogues, img_dir, out_root, data_name)
        qas = []
        for i, (qa, native) in enumerate(qa_pairs):
            qas.append(qa); rows.append(qa_row("memeye", data_name, i, qa, native, qa["answer"], False,
                {k: qa.get(k) for k in ("source_question_id", "rotation", "x_level", "y_level") if k in qa}))
        write_dialog(out_root, data_name, profile, dialogues, qas)
        report["dialogues"][data_name] = {"sessions": len(dialogues), "rounds": sum(len(s["dialogues"]) for s in dialogues), "images": n_img, "images_missing": 0, "qas": len(qas)}
        print(f"{data_name}: sessions {len(dialogues)} images {n_img} qas {len(qas)}")
    for t in tasks:
        mcq = json.load(open(os.path.join(dlg_dir, t + ".json"))); opn = json.load(open(os.path.join(dlg_dir, t + "_Open.json")))
        same = json.dumps(mcq["multi_session_dialogues"], sort_keys=True) == json.dumps(opn["multi_session_dialogues"], sort_keys=True)
        prof = dict(mcq["character_profile"]); prof["source"] = "MemEye (arXiv 2605.15128)"; prof["source_task"] = t
        if same:
            emit(f"memeye_{t}", mcq["multi_session_dialogues"], _memeye_expand_mcq(mcq["human-annotated QAs"]) + _memeye_open(opn["human-annotated QAs"]), prof)
        else:
            print(f"  note: {t} MCQ/Open dialogues differ -> two dialogues")
            emit(f"memeye_{t}", mcq["multi_session_dialogues"], _memeye_expand_mcq(mcq["human-annotated QAs"]), prof)
            emit(f"memeye_{t}_Open", opn["multi_session_dialogues"], _memeye_open(opn["human-annotated QAs"]), dict(opn["character_profile"], source=prof["source"], source_task=t))
    finish(out_root, rows, report)

# ----------------------------------------------------------------- MemLens
MEMLENS_CAT = {"information_extraction": "IE", "multi_session_reasoning": "MSR", "temporal_reasoning": "TR", "knowledge_update": "KU", "answer_refusal": "AR"}

def _role(r):
    r = (r or "").strip().lower()
    return "assistant" if "assistant" in r else "user"

def convert_memlens(src, out_root, split="dataset_32k.json"):
    data = json.load(open(os.path.join(src, split))); sub = json.load(open(os.path.join(src, "agent_subset_195.json")))["question_ids"]
    byid = {q["question_id"]: q for q in data}; img_root = os.path.join(src, "release_images")
    rows, report = [], {"bench": "memlens", "source": f"{src}/{split} (agent_subset_195)", "dialogues": {}}
    for qid in sub:
        q = byid[qid]; data_name = f"memlens_{qid}"
        trip = list(zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]))
        def pdate(s):
            try: return datetime.strptime(s, "%Y/%m/%d (%a) %H:%M")
            except Exception: return datetime.max
        trip.sort(key=lambda x: pdate(x[1]))
        sid_map, sessions, n_rounds, n_img, n_missing, clue_rounds = {}, [], 0, 0, 0, []
        for k, (sid, dts, turns) in enumerate(trip, 1):
            new_sid = f"D{k}"; sid_map[sid] = new_sid; dt = pdate(dts)
            rounds, img_counter, i, t_idx = [], 0, 0, 0
            while i < len(turns):
                t = turns[i]; rd_turns = [t]; i += 1
                if _role(t["role"]) == "user" and i < len(turns) and _role(turns[i]["role"]) == "assistant": rd_turns.append(turns[i]); i += 1
                t_idx += 1; rid = f"{new_sid}:{t_idx}"
                rd = {"round": rid, "user": "", "assistant": "", "image_id": [], "input_image": [], "image_caption": []}
                images = []
                for tt in rd_turns:
                    if _role(tt["role"]) == "user": rd["user"] = (rd["user"] + "\n" if rd["user"] else "") + (tt.get("content") or "")
                    else: rd["assistant"] = (rd["assistant"] + "\n" if rd["assistant"] else "") + (tt.get("content") or "")
                    images += [im for im in (tt.get("images") or []) if isinstance(im, dict)]
                has_ans = any(tt.get("has_answer") for tt in rd_turns)
                extra_rounds = []
                for j, im in enumerate(images):
                    srcp = os.path.join(img_root, im.get("file", "")); cap = im.get("blip_caption") or ""
                    ok = os.path.exists(srcp)
                    if ok:
                        try: Image.open(srcp).verify()
                        except Exception: ok = False
                    target = rd if j == 0 else {"round": None, "user": "(additional image shared in the same message)", "assistant": "", "image_id": [], "input_image": [], "image_caption": []}
                    if ok:
                        img_counter += 1; fname = f"D{k}_IMG_{img_counter:03d}.jpg"
                        save_image(srcp, os.path.join(out_root, "image", data_name, fname), None)
                        target["image_id"] = [f"D{k}:IMG_{img_counter:03d}"]; target["input_image"] = [f"../image/{data_name}/{fname}"]; target["image_caption"] = [cap]; n_img += 1
                    else:
                        target["user"] = (target["user"] + "\n" if target["user"] else "") + f"[shared an image: {cap}]"; target["image_missing"] = True; n_missing += 1
                    if j > 0: extra_rounds.append(target)
                rounds.append(rd); n_rounds += 1
                if has_ans: clue_rounds.append(rid)
                for er in extra_rounds:
                    t_idx += 1; er["round"] = f"{new_sid}:{t_idx}"; rounds.append(er); n_rounds += 1
                    if has_ans: clue_rounds.append(er["round"])
            sessions.append({"session_id": new_sid, "date": dt.strftime("%Y-%m-%d") if dt != datetime.max else dts, "source_session_id": sid, "source_date_time": dts, "dialogues": rounds})
        native = q["question_type"]; refusal = native == "answer_refusal"
        qa = {"point": MEMLENS_CAT.get(native, native), "question": f"[Question date: {q['question_date']}] {q['question']}",
              "answer": REFUSAL if refusal else str(q["answer"]), "session_id": [sid_map[s] for s in q.get("answer_session_ids", []) if s in sid_map],
              "clue": clue_rounds, "native_category": native, "native_answer": str(q["answer"]), "question_subtype": q.get("question_subtype"), "question_date": q["question_date"]}
        profile = {"persona_summary": "A user chatting with an AI assistant across many sessions (MemLens haystack).", "traits": [], "conversation_style": "",
                   "source": "MemLens (arXiv 2605.14906) 32k split, agent_subset_195", "source_question_id": qid}
        write_dialog(out_root, data_name, profile, sessions, [qa])
        rows.append(qa_row("memlens", data_name, 0, qa, native, str(q["answer"]), False, {"question_subtype": q.get("question_subtype"), "question_date": q["question_date"], "session_id_map": sid_map}))
        report["dialogues"][data_name] = {"sessions": len(sessions), "rounds": n_rounds, "images": n_img, "images_missing": n_missing, "qas": 1}
    finish(out_root, rows, report)

# ----------------------------------------------------------------- LongMemEval
LONGMEMEVAL_CAT = {
    "single-session-user": "SSU",
    "single-session-assistant": "SSA",
    "single-session-preference": "PREF",
    "temporal-reasoning": "TR",
    "knowledge-update": "KU",
    "multi-session": "MSR",
}

def convert_longmemeval(src, out_root):
    source_path = src if os.path.isfile(src) else os.path.join(src, "longmemeval_s_cleaned.json")
    data = json.load(open(source_path, encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"LongMemEval source must be a non-empty list: {source_path}")
    rows, report = [], {
        "bench": "longmemeval",
        "source": source_path,
        "source_sha256": sha256_file(source_path),
        "dialogues": {},
    }
    seen_ids = set()
    for item in data:
        qid = str(item["question_id"])
        if qid in seen_ids:
            raise ValueError(f"duplicate LongMemEval question_id: {qid}")
        seen_ids.add(qid)
        data_name = "longmemeval_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", qid)
        trip = list(zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]))
        if not (len(trip) == len(item["haystack_session_ids"]) == len(item["haystack_dates"]) == len(item["haystack_sessions"])):
            raise ValueError(f"misaligned LongMemEval history arrays: {qid}")

        def parse_date(value):
            for fmt in ("%Y/%m/%d (%a) %H:%M", "%Y-%m-%d", "%Y/%m/%d"):
                try: return datetime.strptime(value, fmt)
                except Exception: pass
            return datetime.max

        trip.sort(key=lambda entry: parse_date(str(entry[1])))
        sid_map, sessions, clue_rounds, n_rounds = {}, [], [], 0
        for session_index, (source_sid, date_value, turns) in enumerate(trip, 1):
            session_id = f"D{session_index}"
            sid_map[str(source_sid)] = session_id
            rounds, turn_index, cursor = [], 0, 0
            while cursor < len(turns):
                current = turns[cursor]
                bundle = [current]
                cursor += 1
                if _role(current.get("role")) == "user" and cursor < len(turns) and _role(turns[cursor].get("role")) == "assistant":
                    bundle.append(turns[cursor]); cursor += 1
                rendered = [
                    (_role(turn.get("role")), str(turn.get("content") or ""))
                    for turn in bundle
                ]
                if not any(content for _, content in rendered):
                    # The cleaned release contains a small number of empty
                    # turns.  They carry no retrievable observation and the
                    # strict loader intentionally omits them, so omit them at
                    # conversion time as well and keep manifest counts exact.
                    continue
                turn_index += 1
                round_id = f"{session_id}:{turn_index}"
                round_row = {
                    "round": round_id,
                    "user": "",
                    "assistant": "",
                    "image_id": [],
                    "input_image": [],
                    "image_caption": [],
                }
                for role, content in rendered:
                    round_row[role] = (round_row[role] + "\n" if round_row[role] else "") + content
                if any(bool(turn.get("has_answer")) for turn in bundle):
                    clue_rounds.append(round_id)
                rounds.append(round_row)
                n_rounds += 1
            parsed = parse_date(str(date_value))
            sessions.append({
                "session_id": session_id,
                "date": parsed.strftime("%Y-%m-%d") if parsed != datetime.max else str(date_value),
                "source_session_id": str(source_sid),
                "source_date_time": str(date_value),
                "dialogues": rounds,
            })

        native = str(item.get("question_type") or "unknown")
        refusal = qid.endswith("_abs")
        native_answer = str(item.get("answer") or "")
        answer_sessions = [sid_map[str(value)] for value in item.get("answer_session_ids", []) if str(value) in sid_map]
        qa = {
            "qa_id": qid,
            "point": "AR" if refusal else LONGMEMEVAL_CAT.get(native, native),
            "question": f"[Question date: {item.get('question_date', '')}] {item['question']}",
            "answer": REFUSAL if refusal else native_answer,
            "session_id": answer_sessions,
            "clue": clue_rounds,
            "native_category": native,
            "native_answer": native_answer,
            "question_date": item.get("question_date"),
        }
        profile = {
            "persona_summary": "A user interacting with a personal chat assistant across timestamped sessions.",
            "traits": [],
            "conversation_style": "",
            "source": "LongMemEval-cleaned (ICLR 2025)",
            "source_question_id": qid,
        }
        write_dialog(out_root, data_name, profile, sessions, [qa])
        rows.append(qa_row(
            "longmemeval", data_name, 0, qa, native, native_answer, False,
            {"question_id": qid, "question_date": item.get("question_date"), "session_id_map": sid_map},
        ))
        report["dialogues"][data_name] = {
            "sessions": len(sessions), "rounds": n_rounds,
            "images": 0, "images_missing": 0, "qas": 1,
        }
    finish(out_root, rows, report)

# ----------------------------------------------------------------- LongMemEval-v2
LONGMEMEVALV2_CAT = {
    "static-environment": "STATIC",
    "dynamic-environment": "DYNAMIC",
    "procedure": "PROCEDURE",
    "errors-gotchas": "GOTCHA",
    "static-environment-abs": "STATIC-ABS",
    "dynamic-environment-abs": "DYNAMIC-ABS",
    "procedure-abs": "PROCEDURE-ABS",
}

def _read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]

def _link_image(source, destination):
    source = Path(source).resolve(); destination = Path(destination)
    if not source.is_file():
        raise FileNotFoundError(source)
    ensure(str(destination.parent))
    if destination.exists() or destination.is_symlink():
        if destination.resolve() != source:
            raise RuntimeError(f"image link collision: {destination}")
        return
    destination.symlink_to(os.path.relpath(source, start=destination.parent))

def convert_longmemevalv2(src, out_root, domain, tier):
    src = Path(src).resolve()
    if domain not in {"web", "enterprise"}:
        raise ValueError(f"invalid LongMemEval-v2 domain: {domain}")
    if tier not in {"small", "medium"}:
        raise ValueError(f"invalid LongMemEval-v2 tier: {tier}")
    question_path = src / "questions.jsonl"
    trajectory_path = src / "trajectories.jsonl"
    haystack_path = src / "haystacks" / f"lme_v2_{tier}.json"
    questions = [row for row in _read_jsonl(question_path) if row.get("domain") == domain]
    trajectories = {str(row["id"]): row for row in _read_jsonl(trajectory_path)}
    haystacks = json.loads(haystack_path.read_text())
    if not questions:
        raise ValueError(f"no LongMemEval-v2 questions for {domain}")
    signatures = {tuple(haystacks[str(row["id"])]) for row in questions}
    if len(signatures) != 1:
        raise ValueError(
            f"{domain}/{tier} has {len(signatures)} haystacks; converter requires the official shared-haystack tier"
        )
    trajectory_ids = list(next(iter(signatures)))
    if len(trajectory_ids) != len(set(trajectory_ids)):
        raise ValueError(f"duplicate trajectory id in {domain}/{tier} haystack")
    missing = [value for value in trajectory_ids if value not in trajectories]
    if missing:
        raise ValueError(f"unknown LongMemEval-v2 trajectories: {missing[:3]}")
    if any(trajectories[value].get("domain") != domain for value in trajectory_ids):
        raise ValueError(f"cross-domain trajectory in {domain}/{tier} haystack")

    data_name = f"longmemevalv2_{domain}_{tier}"
    image_dir = Path(out_root) / "image" / data_name
    sessions, n_rounds, n_images = [], 0, 0
    for session_index, trajectory_id in enumerate(trajectory_ids, 1):
        trajectory = trajectories[trajectory_id]
        session_id = f"D{session_index}"
        rounds = []
        states = trajectory.get("states")
        if not isinstance(states, list) or not states:
            raise ValueError(f"trajectory {trajectory_id} has no states")
        for local_index, state in enumerate(states, 1):
            if not isinstance(state, dict):
                raise ValueError(f"trajectory {trajectory_id} state is not an object")
            thought = str(state.get("thought") or "").strip()
            action = str(state.get("action") or "").strip()
            user_parts = []
            if local_index == 1:
                user_parts.extend([
                    f"Trajectory goal: {trajectory.get('goal', '')}",
                    f"Start URL: {trajectory.get('start_url', '')}",
                ])
            if thought: user_parts.append(f"Agent thought: {thought}")
            if action: user_parts.append(f"Agent action: {action}")
            assistant_parts = [f"Page URL: {state.get('url', '')}"]
            tree = str(state.get("accessibility_tree") or "").strip()
            if tree: assistant_parts.append("Accessibility tree:\n" + tree)
            if local_index == len(states):
                assistant_parts.append(f"Trajectory outcome: {trajectory.get('outcome', '')}")
            image_ids, image_paths, image_captions = [], [], []
            screenshot = state.get("screenshot")
            if screenshot:
                source_image = src / str(screenshot)
                if not source_image.is_file():
                    raise FileNotFoundError(
                        f"missing LongMemEval-v2 state screenshot {source_image}; fetch and prepare screenshots first"
                    )
                suffix = source_image.suffix or ".png"
                filename = f"D{session_index:03d}_STATE_{local_index:04d}{suffix}"
                _link_image(source_image, image_dir / filename)
                image_ids = [f"{session_id}:STATE_{local_index:04d}"]
                image_paths = [f"../image/{data_name}/{filename}"]
                image_captions = [f"Browser state for trajectory {trajectory_id}, step {state.get('step', local_index - 1)}."]
                n_images += 1
            rounds.append({
                "round": f"{session_id}:{local_index}",
                "user": "\n".join(user_parts),
                "assistant": "\n".join(assistant_parts),
                "image_id": image_ids,
                "input_image": image_paths,
                "image_caption": image_captions,
                "source_trajectory_id": trajectory_id,
                "source_state_index": state.get("state_index"),
            })
            n_rounds += 1
        sessions.append({
            "session_id": session_id,
            "date": f"sequence-{session_index:03d}",
            "source_trajectory_id": trajectory_id,
            "environment": trajectory.get("environment"),
            "outcome": trajectory.get("outcome"),
            "dialogues": rounds,
        })

    qas, rows, question_images = [], [], 0
    for qa_index, item in enumerate(questions):
        question_id = str(item["id"])
        native_category = str(item.get("question_type") or "unknown")
        qa = {
            "qa_id": question_id,
            "point": LONGMEMEVALV2_CAT.get(native_category, native_category),
            "question": str(item["question"]),
            "answer": str(item.get("answer") or ""),
            "session_id": [],
            "clue": [],
            "native_category": native_category,
            "native_answer": str(item.get("answer") or ""),
            "eval_function": item.get("eval_function"),
        }
        question_image = item.get("image")
        if question_image:
            source_image = src / str(question_image)
            if not source_image.is_file():
                raise FileNotFoundError(
                    f"missing LongMemEval-v2 question screenshot {source_image}; fetch screenshots first"
                )
            suffix = source_image.suffix or ".png"
            filename = f"QA_{question_id}{suffix}"
            _link_image(source_image, image_dir / filename)
            qa["question_image"] = f"../image/{data_name}/{filename}"
            qa["image_caption"] = "Screenshot supplied with the benchmark question."
            question_images += 1
        qas.append(qa)
        rows.append(qa_row(
            f"longmemevalv2_{domain}", data_name, qa_index, qa,
            native_category, qa["native_answer"], False,
            {"question_id": question_id, "domain": domain, "tier": tier,
             "environment": item.get("environment"), "eval_function": item.get("eval_function")},
        ))

    profile = {
        "persona_summary": (
            f"A long history of multimodal {domain} agent trajectories from LongMemEval-v2. "
            "Each session records a task goal, actions, interface state, and original screenshots."
        ),
        "traits": [],
        "conversation_style": "agent-environment trajectories",
        "source": f"LongMemEval-v2 public {tier} tier",
        "source_domain": domain,
    }
    write_dialog(out_root, data_name, profile, sessions, qas)
    report = {
        "bench": f"longmemevalv2_{domain}",
        "source": str(src),
        "source_files": {
            path.name: sha256_file(path)
            for path in (question_path, trajectory_path, haystack_path)
        },
        "domain": domain,
        "tier": tier,
        "shared_haystack": True,
        "trajectory_ids": trajectory_ids,
        "dialogues": {
            data_name: {
                "sessions": len(sessions), "rounds": n_rounds,
                "images": n_images, "images_missing": 0,
                "question_images": question_images, "qas": len(qas),
            }
        },
    }
    finish(out_root, rows, report)

# ----------------------------------------------------------------- PersonaMem-v1
def _personamem_options(value):
    """Parse the official CSV's serialized option list without executing code."""
    if isinstance(value, list):
        options = value
    else:
        text = str(value or "").strip()
        if not text:
            raise ValueError("PersonaMem row has empty all_options")
        try:
            options = json.loads(text)
        except json.JSONDecodeError:
            options = ast.literal_eval(text)
    if not isinstance(options, list) or len(options) < 2 or any(
        not isinstance(option, str) or not option.strip() for option in options
    ):
        raise ValueError(f"invalid PersonaMem all_options: {value!r}")
    return [option.strip() for option in options]


def _personamem_answer_letter(value):
    match = re.search(r"\b([a-zA-Z])\b", str(value or "").strip(" ()[]{}"))
    if not match:
        raise ValueError(f"invalid PersonaMem correct_answer: {value!r}")
    return match.group(1).upper()


def _personamem_context_index(path):
    """Load the official single-key JSONL rows and reject ambiguous duplicates."""
    contexts = {}
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or len(row) != 1:
                raise ValueError(f"{path}:{line_number}: expected one context id")
            context_id, messages = next(iter(row.items()))
            if context_id in contexts:
                raise ValueError(f"{path}:{line_number}: duplicate context {context_id}")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{path}:{line_number}: context must be a non-empty list")
            cleaned = []
            for message_index, message in enumerate(messages):
                if not isinstance(message, dict):
                    raise ValueError(
                        f"{path}:{line_number}: message {message_index} is not an object"
                    )
                role = str(message.get("role") or "").strip().lower()
                content = message.get("content")
                if role not in {"system", "user", "assistant"}:
                    raise ValueError(
                        f"{path}:{line_number}: unsupported role {role!r}"
                    )
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(
                        f"{path}:{line_number}: empty content at message {message_index}"
                    )
                cleaned.append({"role": role, "content": content.strip()})
            contexts[str(context_id)] = cleaned
    if not contexts:
        raise ValueError(f"no PersonaMem contexts in {path}")
    return contexts


def _personamem_sessions(messages):
    """Convert an official causal prefix into block-level memory sessions."""
    blocks = []
    current = []
    for message in messages:
        if message["role"] == "system" and current:
            blocks.append(current)
            current = []
        current.append(message)
    if current:
        blocks.append(current)

    sessions, total_rounds = [], 0
    for session_index, block in enumerate(blocks, 1):
        session_id = f"D{session_index}"
        rounds = []
        cursor = 0
        while cursor < len(block):
            first = block[cursor]
            bundle = [first]
            cursor += 1
            # Pair a user message with its immediate assistant response. A
            # system persona message remains a separate source observation so
            # it is visible to the manager and cannot be silently dropped.
            if (
                first["role"] == "user"
                and cursor < len(block)
                and block[cursor]["role"] == "assistant"
            ):
                bundle.append(block[cursor])
                cursor += 1
            user_parts, assistant_parts = [], []
            for message in bundle:
                if message["role"] == "assistant":
                    assistant_parts.append(message["content"])
                elif message["role"] == "system":
                    user_parts.append("[System persona context] " + message["content"])
                else:
                    user_parts.append(message["content"])
            round_index = len(rounds) + 1
            rounds.append({
                "round": f"{session_id}:{round_index}",
                "user": "\n".join(user_parts),
                "assistant": "\n".join(assistant_parts),
                "image_id": [],
                "input_image": [],
                "image_caption": [],
            })
            total_rounds += 1
        sessions.append({
            "session_id": session_id,
            "date": f"sequence-{session_index:03d}",
            "source_block_index": session_index - 1,
            "dialogues": rounds,
        })
    return sessions, total_rounds


def convert_personamem(src, out_root, split="32k"):
    """Convert PersonaMem-v1 while preserving each question's causal cutoff."""
    src = Path(src).resolve()
    ensure(os.path.join(out_root, "image"))
    question_path = src / f"questions_{split}.csv"
    context_path = src / f"shared_contexts_{split}.jsonl"
    if not question_path.is_file() or not context_path.is_file():
        raise FileNotFoundError(
            f"PersonaMem {split} requires {question_path.name} and {context_path.name}"
        )
    contexts = _personamem_context_index(context_path)
    with question_path.open(newline="", encoding="utf-8") as handle:
        questions = list(csv.DictReader(handle))
    if not questions:
        raise ValueError(f"no PersonaMem questions in {question_path}")

    required = {
        "persona_id", "question_id", "question_type", "topic",
        "user_question_or_message", "correct_answer", "all_options",
        "shared_context_id", "end_index_in_shared_context",
    }
    missing_columns = required - set(questions[0])
    if missing_columns:
        raise ValueError(f"PersonaMem CSV missing columns: {sorted(missing_columns)}")

    grouped = collections.defaultdict(list)
    seen_question_ids = set()
    for row in questions:
        question_id = str(row["question_id"])
        if question_id in seen_question_ids:
            raise ValueError(f"duplicate PersonaMem question_id: {question_id}")
        seen_question_ids.add(question_id)
        context_id = str(row["shared_context_id"])
        if context_id not in contexts:
            raise ValueError(f"unknown PersonaMem shared_context_id: {context_id}")
        try:
            cutoff = int(row["end_index_in_shared_context"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid PersonaMem cutoff for {question_id}") from exc
        if cutoff <= 0 or cutoff > len(contexts[context_id]):
            raise ValueError(
                f"PersonaMem cutoff {cutoff} outside context length "
                f"{len(contexts[context_id])} for {question_id}"
            )
        grouped[(context_id, cutoff)].append(row)

    rows, report = [], {
        "bench": "personamem",
        "source": str(src),
        "split": split,
        "causal_prefix_grouping": True,
        "source_files": {
            question_path.name: sha256_file(question_path),
            context_path.name: sha256_file(context_path),
        },
        "source_questions": len(questions),
        "source_contexts": len(contexts),
        "unique_causal_prefixes": len(grouped),
        "dialogues": {},
    }
    used_names = set()
    for (context_id, cutoff), group in sorted(grouped.items()):
        prefix = contexts[context_id][:cutoff]
        sessions, n_rounds = _personamem_sessions(prefix)
        persona_ids = sorted({str(item["persona_id"]) for item in group})
        if len(persona_ids) != 1:
            raise ValueError(
                f"one PersonaMem prefix maps to multiple personas: {persona_ids}"
            )
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", persona_ids[0]) or "unknown"
        digest = hashlib.sha256(context_id.encode()).hexdigest()[:12]
        data_name = f"personamem_{slug}_{digest}_{cutoff:06d}"
        if data_name in used_names:
            raise ValueError(f"PersonaMem converted-name collision: {data_name}")
        used_names.add(data_name)

        qas = []
        for qa_index, item in enumerate(sorted(group, key=lambda value: value["question_id"])):
            options = _personamem_options(item["all_options"])
            answer = _personamem_answer_letter(item["correct_answer"])
            option_lines = []
            for option_index, option in enumerate(options):
                # The official release usually includes '(a)' prefixes. Add a
                # deterministic label only when it does not.
                if re.match(r"^\s*\([a-zA-Z]\)", option):
                    option_lines.append(option)
                else:
                    option_lines.append(f"({chr(97 + option_index)}) {option}")
            native_category = str(item["question_type"])
            question = (
                str(item["user_question_or_message"]).strip()
                + "\n\nOptions:\n" + "\n".join(option_lines)
                + "\nAnswer with the option letter only."
            )
            qa = {
                "qa_id": str(item["question_id"]),
                "point": "MCQ",
                "question": question,
                "answer": answer,
                "session_id": [],
                "clue": [],
                "native_category": native_category,
                "native_answer": str(item["correct_answer"]),
                "options": options,
                "topic": str(item["topic"]),
                "shared_context_id": context_id,
                "end_index_in_shared_context": cutoff,
                "groundtruth_info": str(item.get("groundtruth_info") or ""),
            }
            qas.append(qa)
            rows.append(qa_row(
                "personamem", data_name, qa_index, qa, native_category,
                qa["native_answer"], False,
                {
                    "persona_id": persona_ids[0],
                    "question_id": qa["qa_id"],
                    "topic": qa["topic"],
                    "shared_context_id": context_id,
                    "end_index_in_shared_context": cutoff,
                    "context_length_in_tokens": item.get("context_length_in_tokens"),
                    "distance_to_ref_in_blocks": item.get("distance_to_ref_in_blocks"),
                    "distance_to_ref_in_tokens": item.get("distance_to_ref_in_tokens"),
                    "num_irrelevant_tokens": item.get("num_irrelevant_tokens"),
                    "groundtruth_info": qa["groundtruth_info"],
                },
            ))
        profile = {
            "name": f"PersonaMem user {persona_ids[0]}",
            "speaker_b_label": "assistant",
            "persona_summary": (
                "A user interacting with assistants across multiple topics; "
                "preferences and personal facts can evolve over time."
            ),
            "traits": [],
            "conversation_style": "multi-session personalized assistant history",
            "source": f"PersonaMem-v1 public {split} split",
            "source_persona_id": persona_ids[0],
            "shared_context_id": context_id,
            "end_index_in_shared_context": cutoff,
        }
        write_dialog(out_root, data_name, profile, sessions, qas)
        report["dialogues"][data_name] = {
            "sessions": len(sessions), "rounds": n_rounds,
            "images": 0, "images_missing": 0, "qas": len(qas),
        }
    finish(out_root, rows, report)

# ----------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench", choices=["locomo", "memeye", "memlens", "longmemeval", "longmemevalv2", "personamem"])
    ap.add_argument("--src", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--locomo-max-side", type=int, default=1600, help="downscale LoCoMo images to this longest side (0 = keep)")
    ap.add_argument("--lmev2-domain", choices=["web", "enterprise"])
    ap.add_argument("--lmev2-tier", choices=["small", "medium"], default="small")
    ap.add_argument("--personamem-split", choices=["32k", "128k", "1M"], default="32k")
    a = ap.parse_args(); out = a.out or os.path.join(PROJ, "benchmark", "data_ext", a.bench)
    if os.path.exists(out) and os.listdir(out): sys.exit(f"refusing to write into non-empty {out}")
    ensure(out); ensure(os.path.join(out, "image"))
    {"locomo": lambda: convert_locomo(a.src, out, a.locomo_max_side or None), "memeye": lambda: convert_memeye(a.src, out), "memlens": lambda: convert_memlens(a.src, out), "longmemeval": lambda: convert_longmemeval(a.src, out), "longmemevalv2": lambda: convert_longmemevalv2(a.src, out, a.lmev2_domain or sys.exit("--lmev2-domain is required"), a.lmev2_tier), "personamem": lambda: convert_personamem(a.src, out, a.personamem_split)}[a.bench]()
    print("written to", out)
