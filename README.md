# Annotation Cleaning, Model Capacity, and Input Resolution in YOLO-Based Classroom Posture Detection

Code, configurations, partition records, and results for the article

> M. B. Setyawan, E. P. Nimasari, I. A. Zulkarnain, and C. Y. Mirielle, "Annotation Cleaning, Model Capacity, and Input Resolution in YOLO-Based Classroom Posture Detection on a Public Dataset," *Journal of Information Systems and Informatics*, 2027.

The study detects five observable classroom postures (`hand_raising`, `reading`, `writing`, `bowing_head`, `turn_head`). The postures are behavioral indicators, **not** measures of attention or engagement.

## Repository contents

| Path | Content |
|---|---|
| `src/clean_labels.py` | Two-stage rule-based annotation cleaning (Algorithm 1) with a per-box change log |
| `src/check_near_duplicates.py` | Cross-partition near-duplicate check (MD5 + 64-bit dHash, Hamming distance ≤ 4) |
| `notebooks/rebuild_train_evaluate.ipynb` | The Colab notebook used for the paper: cleaning, frame merging, video-level split, training of C1–C5, evaluation, benchmark |
| `configs/` | Ultralytics training arguments (`args.yaml`) of all nine runs |
| `results/training_logs/` | Per-epoch `results.csv` of all nine runs |
| `results/` | Final metrics, seed repeats, class support, split and cleaning statistics, inference benchmark, software environment |
| `data/` | Partition manifest and annotation change log (see `data/README.md`) |

## Pipeline

1. **Data**: two public subsets of the SCB Dataset (F. Yang, arXiv:2304.02488; F. Yang and T. Wang, arXiv:2310.02522): `hrw` (hand_raising, reading, writing; 6,864 images) and `bth` (bowing_head, turn_head; 2,410 images). The images are not redistributed here; download them from the original providers.
2. **Cleaning** (`src/clean_labels.py`)
   - Stage 1: same class and IoU ≥ 0.90 → the later box is removed as a duplicate; boxes of different classes are never compared; same-class pairs with 0.50 ≤ IoU < 0.90 are kept and logged.
   - Stage 2: boxes are clipped to [0, 1]; width or height < 0.002 → removed as degenerate; coordinate change > 10⁻⁴ → logged as clipped.
   - Result: 63,490 → 60,486 boxes (3,001 duplicates and 3 degenerate boxes removed; 293 clipped; 194 overlapping pairs protected). No class label is changed.
3. **Frame merging**: 1,309 frames that occur in both subsets (same video, frame number, and MD5) are merged into one image with the union of both label files → 7,965 images.
4. **Partition by source video**: 178 videos → train 5,580 images (121 videos), val 1,592 (40), test 793 (17). After the split, 2 validation images (0.13%) and no test image have a near-duplicate in an earlier partition.
5. **Training**: identical settings for all configurations — 50 epochs, SGD (lr0 0.01, momentum 0.937), patience 50 (no early stopping), batch 8, seed 0, AMP, Ultralytics 8.4.197, Tesla T4.

| ID | Model | Labels | imgsz |
|---|---|---|---|
| C1 | YOLOv8n | raw | 416 |
| C2 | YOLOv8n | cleaned | 416 |
| C3 | YOLOv8s | cleaned | 416 |
| C4 | YOLOv8s | cleaned | 512 |
| C5 | YOLO11s | cleaned | 512 |

C1 and C2 were additionally trained with seeds 1 and 2.

6. **Evaluation**: all models on the same cleaned labels, `best.pt` (highest validation fitness 0.1·mAP50 + 0.9·mAP50-95), confidence 0.001, NMS IoU 0.7. Main mode is **subset-aware**: task-related classes are scored on `hrw` and merged images, head-orientation classes on `bth` and merged images, so correct detections of classes that were not annotated in an image are not counted as false positives.

## Main results (seed 0, subset-aware, test partition)

| ID | mAP50 | mAP50-95 |
|---|---|---|
| C1 YOLOv8n raw 416 | 0.4201 | 0.2642 |
| C2 YOLOv8n clean 416 | 0.4530 | 0.2916 |
| C3 YOLOv8s clean 416 | 0.4885 | 0.3211 |
| C4 YOLOv8s clean 512 | 0.5316 | 0.3746 |
| C5 YOLO11s clean 512 | 0.5553 | 0.3836 |

Over three seeds, cleaning changed test mAP50 by +1.75 pp and validation mAP50 by −0.70 pp (`results/seed_repeats_*.csv`). Validation results, per-class AP, and standard-mode results are in `results/metrics_val_test.csv`.

## Reproducing

```bash
pip install -r requirements.txt
# 1) clean raw labels and write the change log
python src/clean_labels.py --raw <raw_labels_dir> --out <clean_labels_dir> --log data/annotation_change_log.csv
# 2) frame merging, video-level split, training, and evaluation
#    open notebooks/rebuild_train_evaluate.ipynb in Google Colab (GPU runtime) and set PROJECT in Section 0
# 3) optional: verify the partition
python src/check_near_duplicates.py --data <dataset_root>
```

In `configs/`, `<PROJECT>` stands for the Google Drive project folder used during training.

## License

Code: MIT (see `LICENSE`). The SCB images and original annotations remain under the terms of their providers.
