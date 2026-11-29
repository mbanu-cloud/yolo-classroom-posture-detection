"""Two-stage rule-based annotation cleaning (Algorithm 1 of the paper).

Stage 1  Duplicate removal: within one image, two boxes of the SAME class with
         IoU >= 0.90 are duplicates; the box that appears later in the label
         file is removed. Boxes of different classes are never compared.
         Same-class pairs with 0.50 <= IoU < 0.90 (neighbouring students) are
         kept and only logged.
Stage 2  Boundary correction: boxes are clipped to [0, 1]; a clipped box whose
         width or height is below 0.002 is removed as degenerate; a coordinate
         change larger than 1e-4 is logged as "clipped".
No class label is ever changed.

Usage
  python src/clean_labels.py --raw <raw_labels_dir> --out <clean_labels_dir> --log annotation_change_log.csv

<raw_labels_dir> may contain YOLO .txt files directly or in sub-folders (e.g. train/val/test);
the folder structure is mirrored in <clean_labels_dir>.
"""
import argparse, csv, os

CLASSES = ["hand_raising", "reading", "writing", "bowing_head", "turn_head"]
DUP_IOU, PROTECT_LOW, MIN_WH, COORD_EPS = 0.90, 0.50, 0.002, 1e-4


def read_labels(path):
    out = []
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 5:
                out.append((int(float(p[0])), *map(float, p[1:5])))
    return out


def to_xyxy(b):
    c, x, y, w, h = b
    return c, x - w / 2, y - h / 2, x + w / 2, y + h / 2


def iou(a, b):
    _, ax1, ay1, ax2, ay2 = to_xyxy(a)
    _, bx1, by1, bx2, by2 = to_xyxy(b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def fmt(b):
    return " ".join(f"{v:.6f}" for v in b[1:])


def clean_boxes(boxes, image, log):
    kept = []                                            # Stage 1
    for i, b in enumerate(boxes):
        dup_of = next((j for j, k in kept if k[0] == b[0] and iou(k, b) >= DUP_IOU), None)
        if dup_of is not None:
            log.append(dict(image=image, box=i, cls=CLASSES[b[0]], action="removed_duplicate", ref_box=dup_of,
                            iou=round(iou(boxes[dup_of], b), 4), old=fmt(b), new=""))
            continue
        for j, k in kept:
            v = iou(k, b)
            if k[0] == b[0] and PROTECT_LOW <= v < DUP_IOU:
                log.append(dict(image=image, box=i, cls=CLASSES[b[0]], action="kept_overlap", ref_box=j,
                                iou=round(v, 4), old=fmt(b), new=""))
        kept.append((i, b))
    out = []                                             # Stage 2
    for i, b in kept:
        c, x1, y1, x2, y2 = to_xyxy(b)
        x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
        w, h = x2 - x1, y2 - y1
        if w < MIN_WH or h < MIN_WH:
            log.append(dict(image=image, box=i, cls=CLASSES[c], action="removed_degenerate", ref_box="", iou="",
                            old=fmt(b), new=""))
            continue
        nb = (c, x1 + w / 2, y1 + h / 2, w, h)
        if max(abs(p - q) for p, q in zip(nb[1:], b[1:])) > COORD_EPS:
            log.append(dict(image=image, box=i, cls=CLASSES[c], action="clipped", ref_box="", iou="",
                            old=fmt(b), new=fmt(nb)))
        out.append(nb)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="folder with raw YOLO label files")
    ap.add_argument("--out", required=True, help="output folder for cleaned label files")
    ap.add_argument("--log", default="annotation_change_log.csv", help="CSV file for the change log")
    a = ap.parse_args()
    log, n_raw, n_clean = [], 0, 0
    for root, _, files in os.walk(a.raw):
        for f in sorted(files):
            if not f.endswith(".txt") or f == "classes.txt":
                continue
            src = os.path.join(root, f)
            boxes = read_labels(src)
            clean = clean_boxes(boxes, os.path.splitext(f)[0], log)
            dst = os.path.join(a.out, os.path.relpath(src, a.raw))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "w") as fh:
                fh.writelines(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in clean)
            n_raw += len(boxes); n_clean += len(clean)
    with open(a.log, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["image", "box", "cls", "action", "ref_box", "iou", "old", "new"])
        wr.writeheader(); wr.writerows(log)
    counts = {}
    for r in log:
        counts[r["action"]] = counts.get(r["action"], 0) + 1
    print(f"boxes: raw {n_raw} -> clean {n_clean} (removed {n_raw - n_clean})")
    print("changes:", counts)


if __name__ == "__main__":
    main()
