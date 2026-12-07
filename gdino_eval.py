#!/usr/bin/env python3
"""
gdino_eval — score Grounding DINO boxes against approved CVAT boxes.

  predict  Run Grounding DINO over a folder of images with the same model,
           preprocessing and thresholds as GroundingDINO's
           demo/inference_on_a_image.py, and write every kept box to a CSV
           (the demo only draws them). Run it with the GroundingDINO venv:
             ../GroundingDINO/.venv/bin/python gdino_eval.py predict \
               --gdino ../GroundingDINO --images <dir> --out raw_predictions.csv

  sheet    Contact sheet: every frame with its approved boxes drawn and
           numbered (<out>/frames/*.jpg plus overview pages).

  score    Match predictions to approved boxes and write the per-box CSV and
           the per-class count table.
             - correct: same class and IoU >= --iou with an approved box; each
               approved box takes one prediction, highest score first
             - missed:  approved box with no correct prediction
             - wrong:   any other prediction, duplicates included
           A box labelled with several class words ("sword axe") takes the
           class whose word scored highest. Borderline cases are flagged.
"""
from __future__ import annotations

import argparse
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = ("sword", "axe", "mace", "shield")
COLORS = {"sword": (230, 25, 75), "axe": (245, 130, 49), "mace": (145, 30, 180), "shield": (67, 99, 216)}


# ---------------------------------------------------------------- predict

def cmd_predict(a) -> None:
    sys.path.insert(0, str(Path(a.gdino).resolve()))
    sys.path.insert(0, str(Path(a.gdino).resolve() / "demo"))
    import torch
    from inference_on_a_image import load_image, load_model  # the demo's own functions
    from groundingdino.util.utils import get_phrases_from_posmap

    model = load_model(a.config or str(Path(a.gdino) / "groundingdino/config/GroundingDINO_SwinT_OGC.py"),
                       a.weights or str(Path(a.gdino) / "weights/groundingdino_swint_ogc.pth"), cpu_only=True)
    caption = a.prompt.lower().strip()
    if not caption.endswith("."):
        caption += "."  # same as the demo
    tok = model.tokenizer
    tokenized = tok(caption)
    # token positions of each class word in the caption
    pos = {}
    for c in CLASSES:
        ids = tok(c, add_special_tokens=False)["input_ids"]
        seq = tokenized["input_ids"]
        for i in range(len(seq) - len(ids) + 1):
            if seq[i:i + len(ids)] == ids:
                pos[c] = list(range(i, i + len(ids)))
                break
    rows = []
    for img in sorted(Path(a.images).glob("*.png")):
        pil, image = load_image(str(img))
        W, H = pil.size
        with torch.no_grad():
            out = model(image[None], captions=[caption])
        logits = out["pred_logits"].sigmoid()[0]
        boxes = out["pred_boxes"][0]
        keep = logits.max(dim=1)[0] > a.box_threshold
        for logit, box in zip(logits[keep], boxes[keep]):
            phrase = get_phrases_from_posmap(logit > a.text_threshold, tokenized, tok)
            words = [c for c in CLASSES if c in phrase.split()]
            cls_scores = {c: float(logit[pos[c]].max()) for c in pos}
            cls = max(words, key=lambda c: cls_scores[c]) if words else ""
            cx, cy, w, h = (box * torch.tensor([W, H, W, H])).tolist()
            rows.append(dict(frame=img.stem, phrase=phrase, pred_class=cls, score=round(float(logit.max()), 4),
                             x1=round(cx - w / 2, 1), y1=round(cy - h / 2, 1),
                             x2=round(cx + w / 2, 1), y2=round(cy + h / 2, 1),
                             **{f"score_{c}": round(cls_scores.get(c, 0.0), 4) for c in CLASSES}))
        print(f"[predict] {img.name}: {int(keep.sum())} boxes")
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "phrase", "pred_class", "score", "x1", "y1", "x2", "y2",
                                           *[f"score_{c}" for c in CLASSES]])
        w.writeheader()
        w.writerows(rows)
    print(f"[predict] {len(rows)} boxes -> {a.out}")


# ---------------------------------------------------------------- approved boxes

def approved(xml: Path) -> dict[str, list[dict]]:
    """frame -> approved boxes, numbered 1.. in annotation order (ID = frame#n)."""
    out = {}
    for img in ET.parse(xml).getroot().findall("image"):
        frame = Path(img.get("name")).stem
        boxes = []
        for b in img.findall("box"):
            if b.get("label") not in CLASSES:
                continue
            n = len(boxes) + 1
            boxes.append(dict(id=f"{frame}#{n}", n=n, cls=b.get("label"),
                              box=[float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")]))
        out[frame] = boxes
    return out


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------- contact sheet

def cmd_sheet(a) -> None:
    from PIL import Image, ImageDraw, ImageFont
    gt = approved(Path(a.xml))
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=22)
    thumbs = []
    for frame in sorted(gt):
        im = Image.open(Path(a.images) / f"{frame}.png").convert("RGB")
        d = ImageDraw.Draw(im)
        for g in gt[frame]:
            col = COLORS[g["cls"]]
            d.rectangle(g["box"], outline=col, width=3)
            tag = f"#{g['n']} {g['cls']}"
            x, y = g["box"][0], max(0, g["box"][1] - 22)
            d.rectangle([x, y, x + d.textlength(tag, font=font) + 6, y + 22], fill=col)
            d.text((x + 3, y + 1), tag, fill=(255, 255, 255), font=font)
        cap = f"{frame}  ({len(gt[frame])} approved)"
        d.rectangle([0, im.height - 30, d.textlength(cap, font=small) + 12, im.height], fill=(0, 0, 0))
        d.text((6, im.height - 28), cap, fill=(255, 255, 255), font=small)
        im.save(out / "frames" / f"{frame}.jpg", quality=92)
        thumbs.append(im.resize((640, 360), Image.LANCZOS))
    per = 10
    for p in range(0, len(thumbs), per):
        page = Image.new("RGB", (1280, 360 * 5), (0, 0, 0))
        for i, t in enumerate(thumbs[p:p + per]):
            page.paste(t, ((i % 2) * 640, (i // 2) * 360))
        page.save(out / f"contact_sheet_{p // per + 1}.jpg", quality=90)
    print(f"[sheet] {len(thumbs)} frames -> {out}")


# ---------------------------------------------------------------- score

def cmd_score(a) -> None:
    gt = approved(Path(a.xml))
    preds: dict[str, list[dict]] = {f: [] for f in gt}
    with open(a.pred) as fh:
        for r in csv.DictReader(fh):
            r["box"] = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
            r["score"] = float(r["score"])
            preds.setdefault(r["frame"], []).append(r)
    unknown = sorted(set(preds) - set(gt))
    if unknown:
        sys.exit(f"predictions for frames not in the annotations: {unknown}")

    rows, counts = [], {c: dict(approved=0, correct=0, missed=0, wrong=0) for c in CLASSES}
    for frame in sorted(gt):
        g = gt[frame]
        for x in g:
            counts[x["cls"]]["approved"] += 1
        taken = {}
        for p in sorted(preds[frame], key=lambda r: -r["score"]):
            cls = p["pred_class"]
            ious = [(iou(p["box"], x["box"]), x) for x in g]
            same = [(v, x) for v, x in ious if x["cls"] == cls]
            free = [(v, x) for v, x in same if x["id"] not in taken and v >= a.iou]
            flags = []
            if " " in p["phrase"].strip():
                flags.append(f"mixed label '{p['phrase']}'")
            if free:
                v, x = max(free, key=lambda t: t[0])
                taken[x["id"]] = p
                status, match, best = "correct", x["id"], v
                if v < a.iou + a.border:
                    flags.append(f"IoU {v:.2f} just above {a.iou}")
            else:
                status = "wrong"
                v, x = max(ious, key=lambda t: t[0]) if ious else (0.0, None)
                match, best = (x["id"] if x and v > 0 else ""), v
                if not cls:
                    flags.append("no class word above text threshold")
                elif x and v >= a.iou and x["cls"] != cls:
                    flags.append(f"wrong class: overlaps approved {x['cls']} {x['id']}")
                elif x and v >= a.iou and x["id"] in taken:
                    flags.append(f"duplicate of a correct box on {x['id']}")
                elif same and max(s[0] for s in same) >= a.iou - a.border:
                    flags.append(f"IoU {max(s[0] for s in same):.2f} just below {a.iou}")
            if cls in counts:
                counts[cls][status] += 1
            rows.append(dict(frame=frame, row_type="prediction", predicted_class=cls or "(none)",
                             label_text=p["phrase"], score=f"{p['score']:.3f}",
                             x1=f"{p['box'][0]:.1f}", y1=f"{p['box'][1]:.1f}",
                             x2=f"{p['box'][2]:.1f}", y2=f"{p['box'][3]:.1f}",
                             annotation_id=match, approved_class=x["cls"] if match and x else "",
                             iou=f"{best:.3f}" if match else "", status=status,
                             review="; ".join(flags)))
        for x in g:
            if x["id"] not in taken:
                counts[x["cls"]]["missed"] += 1
                rows.append(dict(frame=frame, row_type="approved", predicted_class="", label_text="", score="",
                                 x1=f"{x['box'][0]:.1f}", y1=f"{x['box'][1]:.1f}",
                                 x2=f"{x['box'][2]:.1f}", y2=f"{x['box'][3]:.1f}",
                                 annotation_id=x["id"], approved_class=x["cls"], iou="", status="missed",
                                 review=""))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "counts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "approved", "correct", "missed", "wrong"])
        for c in CLASSES:
            w.writerow([c, *(counts[c][k] for k in ("approved", "correct", "missed", "wrong"))])
    unclassed = sum(1 for r in rows if r["predicted_class"] == "(none)")
    flagged = sum(1 for r in rows if r["review"])
    print(f"{'class':<8}{'approved':>9}{'correct':>9}{'missed':>8}{'wrong':>7}")
    for c in CLASSES:
        print(f"{c:<8}" + "".join(f"{counts[c][k]:>{n}}" for k, n in
                                  (("approved", 9), ("correct", 9), ("missed", 8), ("wrong", 7))))
    print(f"[score] {sum(1 for r in rows if r['row_type'] == 'prediction')} predictions, "
          f"{unclassed} with no class word, {flagged} flagged for review -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--gdino", required=True, help="GroundingDINO repo folder")
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config")
    p.add_argument("--weights")
    p.add_argument("--prompt", default="sword . axe . mace . shield .")
    p.add_argument("--box-threshold", type=float, default=0.30)
    p.add_argument("--text-threshold", type=float, default=0.25)
    s = sub.add_parser("sheet")
    s.add_argument("--xml", required=True)
    s.add_argument("--images", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("score")
    c.add_argument("--xml", required=True)
    c.add_argument("--pred", required=True, help="CSV from predict")
    c.add_argument("--out", required=True)
    c.add_argument("--iou", type=float, default=0.5)
    c.add_argument("--border", type=float, default=0.1, help="IoU margin flagged as borderline")
    a = ap.parse_args()
    {"predict": cmd_predict, "sheet": cmd_sheet, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
