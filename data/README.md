# Data records

Place the following two files here (they are produced by Section 1 of `notebooks/rebuild_train_evaluate.ipynb`
and stored in the dataset folder `scb_v3_grouped_clean/` on Google Drive):

| File | Content |
|---|---|
| `manifest.csv` | One row per image: name, tag (`hrw`, `bth`, `both`), source video, frame, split, number of boxes per class, near-duplicate flag |
| `annotation_change_log.csv` | One row per changed box: image, box index, class, action (`removed_duplicate`, `kept_overlap`, `clipped`, `removed_degenerate`), reference box, IoU, old and new coordinates |

The images and label files themselves are not redistributed; they can be rebuilt from the public SCB subsets with
`src/clean_labels.py` and the notebook.
