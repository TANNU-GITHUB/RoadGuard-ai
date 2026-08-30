"""
Evaluate detection / ANPR / event metrics from labeled JSON files.

This script never fabricates scores. If a ground-truth file is missing,
it reports that evaluation cannot be computed.

Expected files (pass with flags):
  Detection GT: JSON list of {image_id, bbox:[x1,y1,x2,y2], class, confidence?}
  Predictions:  same schema
  ANPR GT:      JSON list of {id, plate}
  ANPR pred:    JSON list of {id, plate}
  Event GT:     JSON list of {event_type, track_id?, timestamp?}
  Event pred:   JSON list of {event_type, track_id?, timestamp?, pipeline_status?}

Example:
  python scripts/evaluate.py --det-gt path.json --det-pred path.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))


def _load(path: str | None):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        print(f"SKIP: file not found: {p}")
        return None
    with open(p) as f:
        return json.load(f)


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def detection_metrics(gt, pred, iou_thresh: float = 0.5) -> dict:
    """Per-box precision/recall/F1. mAP is reported only if ranked scores exist."""
    matched_gt = set()
    tp = 0
    ranked = []
    for i, p in enumerate(pred):
        best_j, best_iou = None, 0.0
        for j, g in enumerate(gt):
            if j in matched_gt:
                continue
            if str(p.get("class")) != str(g.get("class")):
                continue
            if p.get("image_id") != g.get("image_id"):
                continue
            iou = _iou(p["bbox"], g["bbox"])
            if iou > best_iou:
                best_iou, best_j = iou, j
        hit = best_j is not None and best_iou >= iou_thresh
        if hit:
            tp += 1
            matched_gt.add(best_j)
        ranked.append((float(p.get("confidence", 0.0)), hit))
    fp = len(pred) - tp
    fn = len(gt) - tp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    out = {
        "kind": "model_detection",
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "iou_threshold": iou_thresh,
        "gt_count": len(gt),
        "pred_count": len(pred),
    }
    if any("confidence" in p for p in pred):
        ranked.sort(key=lambda x: x[0], reverse=True)
        cum_tp = 0
        precs = []
        recs = []
        for k, (_, hit) in enumerate(ranked, start=1):
            if hit:
                cum_tp += 1
            precs.append(cum_tp / k)
            recs.append(cum_tp / len(gt) if gt else 0.0)
        # 11-point interpolated AP as a simple mAP proxy for a single class/IoU.
        ap = 0.0
        for t in [i / 10 for i in range(11)]:
            ps = [p for p, r in zip(precs, recs) if r >= t]
            ap += max(ps) if ps else 0.0
        out["ap_11pt_iou50"] = round(ap / 11.0, 4)
        out["map_note"] = "Single IoU=0.5 11-point AP over the provided boxes; not COCO mAP@[.5:.95]."
    else:
        out["ap_11pt_iou50"] = None
        out["map_note"] = "mAP not computed because predictions have no confidence scores."
    return out


def _edit_distance(a: str, b: str) -> int:
    a, b = a or "", b or ""
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, start=1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def anpr_metrics(gt, pred) -> dict:
    gt_map = {str(x["id"]): str(x.get("plate") or "") for x in gt}
    pred_map = {str(x["id"]): str(x.get("plate") or "") for x in pred}
    ids = sorted(set(gt_map) | set(pred_map))
    exact = 0
    char_ok = 0
    char_total = 0
    distances = []
    compared = 0
    for i in ids:
        if i not in gt_map or i not in pred_map:
            continue
        g, p = gt_map[i], pred_map[i]
        compared += 1
        if g == p:
            exact += 1
        n = max(len(g), 1)
        char_total += n
        char_ok += sum(1 for k, ch in enumerate(g) if k < len(p) and p[k] == ch)
        distances.append(_edit_distance(g, p))
    return {
        "kind": "anpr",
        "compared": compared,
        "exact_plate_accuracy": round(exact / compared, 4) if compared else None,
        "character_accuracy": round(char_ok / char_total, 4) if char_total else None,
        "mean_edit_distance": round(sum(distances) / len(distances), 4) if distances else None,
        "gt_count": len(gt),
        "pred_count": len(pred),
    }


def event_metrics(gt, pred) -> dict:
    pred_confirmed = [
        p
        for p in pred
        if str(p.get("pipeline_status", "CONFIRMED")).upper() in {"CONFIRMED", "DETECTED"}
    ]
    gt_keys = [_event_key(x) for x in gt]
    pred_keys = [_event_key(x) for x in pred_confirmed]
    gt_set = list(gt_keys)
    tp = 0
    used = set()
    for pk in pred_keys:
        for i, gk in enumerate(gt_set):
            if i in used:
                continue
            if pk == gk:
                tp += 1
                used.add(i)
                break
    fp = len(pred_keys) - tp
    fn = len(gt_keys) - tp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tp) if (fp + tp) else 0.0
    return {
        "kind": "system_event",
        "note": "Event metrics are system/rule metrics, not detector mAP.",
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "false_positive_rate": round(fpr, 4),
        "gt_count": len(gt),
        "pred_count": len(pred_confirmed),
    }


def _event_key(item: dict) -> tuple:
    return (
        str(item.get("event_type") or item.get("type") or ""),
        str(item.get("track_id") or ""),
        str(item.get("camera_id") or ""),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--det-gt")
    parser.add_argument("--det-pred")
    parser.add_argument("--anpr-gt")
    parser.add_argument("--anpr-pred")
    parser.add_argument("--event-gt")
    parser.add_argument("--event-pred")
    parser.add_argument("--out", help="optional JSON output path")
    args = parser.parse_args()

    report = {"computed": [], "skipped": []}

    det_gt, det_pred = _load(args.det_gt), _load(args.det_pred)
    if det_gt is not None and det_pred is not None:
        report["detection"] = detection_metrics(det_gt, det_pred)
        report["computed"].append("detection")
    else:
        report["skipped"].append("detection (provide --det-gt and --det-pred)")

    anpr_gt, anpr_pred = _load(args.anpr_gt), _load(args.anpr_pred)
    if anpr_gt is not None and anpr_pred is not None:
        report["anpr"] = anpr_metrics(anpr_gt, anpr_pred)
        report["computed"].append("anpr")
    else:
        report["skipped"].append("anpr (provide --anpr-gt and --anpr-pred)")

    ev_gt, ev_pred = _load(args.event_gt), _load(args.event_pred)
    if ev_gt is not None and ev_pred is not None:
        report["events"] = event_metrics(ev_gt, ev_pred)
        report["computed"].append("events")
    else:
        report["skipped"].append("events (provide --event-gt and --event-pred)")

    if not report["computed"]:
        print("No evaluation computed. Pass labeled JSON files; this script does not invent metrics.")
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
