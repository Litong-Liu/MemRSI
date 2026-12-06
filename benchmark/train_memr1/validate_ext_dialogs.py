#!/usr/bin/env python3
"""Validate a converted external-benchmark tree (benchmark/data_ext/<bench>) against what
benchmark/run/run_bench.py's loader assumes. Usage: python validate_ext_dialogs.py benchmark/data_ext/locomo"""
import json, os, sys, collections, re
root = os.path.abspath(sys.argv[1]); dlg, img = os.path.join(root, "dialog"), os.path.join(root, "image")
names = [l.strip() for l in open(os.path.join(root, "data_names.txt")) if l.strip()]
qa_rows = [json.loads(l) for l in open(os.path.join(root, "all_qa.jsonl"))]
qa_by = collections.Counter(r["data_name"] for r in qa_rows)
problems = []; tot = collections.Counter(); caplen = []
for n in names:
    p = os.path.join(dlg, f"{n}.json")
    if not os.path.exists(p): problems.append(f"{n}: dialog file missing"); continue
    d = json.load(open(p))
    for k in ("character_profile", "multi_session_dialogues", "human-annotated QAs"):
        if k not in d: problems.append(f"{n}: missing top-level {k}")
    seen_ids, seen_rounds = set(), set()
    for s in d["multi_session_dialogues"]:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(s.get("date", ""))): problems.append(f"{n}/{s.get('session_id')}: date not YYYY-MM-DD: {s.get('date')!r}")
        if not s.get("dialogues"): problems.append(f"{n}/{s.get('session_id')}: empty session")
        for r in s["dialogues"]:
            tot["rounds"] += 1
            if not (r.get("user") or r.get("assistant")): problems.append(f"{n}/{r.get('round')}: no text (loader would skip it)")
            rid = r.get("round", "")
            if rid in seen_rounds: problems.append(f"{n}: duplicate round id {rid}")
            seen_rounds.add(rid)
            if not (isinstance(rid, str) and ":" in rid): problems.append(f"{n}: round id without ':' -> {rid!r}")
            ii, ic, ip = r.get("image_id") or [], r.get("image_caption") or [], r.get("input_image") or []
            if len(ip) > 1: problems.append(f"{n}/{rid}: {len(ip)} images in one round (loader keeps only the first)")
            if ip:
                tot["images"] += 1
                if not (len(ii) == len(ic) == len(ip)): problems.append(f"{n}/{rid}: image_id/caption/path length mismatch ({len(ii)}/{len(ic)}/{len(ip)})"); continue
                if ii[0] in seen_ids: problems.append(f"{n}: duplicate image_id {ii[0]}")
                seen_ids.add(ii[0]); caplen.append(len(ic[0] or ""))
                if not ip[0].startswith("../image/"): problems.append(f"{n}/{rid}: input_image not ../image/ relative: {ip[0]}")
                full = os.path.join(img, ip[0].replace("../image/", ""))
                if not os.path.isfile(full): problems.append(f"{n}/{rid}: image file missing {full}")
            if r.get("image_missing"): tot["images_caption_only"] += 1
    qas = d["human-annotated QAs"]; tot["qas"] += len(qas)
    if qa_by.get(n, 0) != len(qas): problems.append(f"{n}: all_qa.jsonl has {qa_by.get(n,0)} rows but dialog has {len(qas)} QAs")
    for i, q in enumerate(qas):
        for k in ("point", "question", "answer", "session_id", "clue"):
            if k not in q: problems.append(f"{n}/qa{i}: missing {k}")
        if not str(q.get("question", "")).strip(): problems.append(f"{n}/qa{i}: empty question")
        if not str(q.get("answer", "")).strip(): problems.append(f"{n}/qa{i}: empty answer")
        for c in q.get("clue", []):
            if c not in seen_rounds: problems.append(f"{n}/qa{i}: clue {c} not a round id")
    tot["sessions"] += len(d["multi_session_dialogues"])
print(f"{root}: dialogues {len(names)} sessions {tot['sessions']} rounds {tot['rounds']} images {tot['images']} caption-only {tot['images_caption_only']} qas {tot['qas']}")
if caplen: print(f"caption length: max {max(caplen)} mean {sum(caplen)/len(caplen):.0f} (>500 chars are capped in the manager prompt: {sum(1 for c in caplen if c>500)})")
print(f"problems: {len(problems)}"); [print("  " + p) for p in problems[:30]]
sys.exit(1 if problems else 0)
