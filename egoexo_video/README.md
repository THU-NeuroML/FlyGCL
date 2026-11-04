# Continual ego-exo video understanding

This package provides FlyGCL training and evaluation pipelines for EgoExoLearn skill assessment and action anticipation. It uses video-specific adapter experts, analytic routing, and EMA-based predictions over evolving first- and third-person experience.

## Coverage

| Task | Sessions | Input settings | Evaluation |
|---|---:|---|---|
| Skill assessment | 4 | TL ego-exo, RN ego-exo, ego-only | Ranking accuracy, `A_last`, `F_T`, `A_auc` |
| Action anticipation | 8 | Ego-exo, ego-only | Top-5 verb/noun recall, `A_last`, `A_auc` |

Both tasks use a single-pass continual stream with 50% disjoint and 30% blurry ratios. Skill sessions follow the action groups `06`, `18`, `20`, and `13/14/15`; anticipation sessions follow the eight procedures in the video metadata.

## Installation

```bash
conda create -n flygcl-egoexo python=3.10 -y
conda activate flygcl-egoexo
pip install -r requirements.txt
```

## Data

Obtain the annotations and extracted features from the official [EgoExoLearn project](https://github.com/OpenGVLab/EgoExoLearn). Set the paths under `data:` in `flygcl/configs/skill.yaml` or `flygcl/configs/anticipation.yaml`; relative paths are resolved from this package directory when using `reproduce.py`.

- **Skill assessment:** training and validation pair lists (each line contains the better and worse clip IDs), ego features as `<clip_id>.npz` files containing an `arr_0` array of shape `[T, 1024]`, and exo feature folders named `06`, `18`, `20`, and `131415`.
- **Action anticipation:** `ego_{train,val,test}_valid.csv` and `exo_{train,val,test}_valid.csv`, `valid_verbs.txt`, `valid_nouns.txt`, procedure metadata in `video_meta_downsampled.json`, and video features as `<video_id>.pt` tensors of shape `[T, D]`. Validation annotations are used for evaluation; test annotations are also read when constructing the stream to exclude overlapping training events.

## Reproduce

Run from this directory. Both commands use seeds 42, 43, and 44 by default and execute one job at a time.

```bash
python reproduce.py skill --device cuda --num-workers 4
```

```bash
python reproduce.py anticipation \
  --annotation-root data/balanced_full_annotation \
  --feature-root data/clip_features_5fps \
  --procedure-metadata data/video_meta_downsampled.json \
  --device cuda --num-workers 4
```

Use `--config` for a custom configuration, `--seeds 42` for one seed, or `--gpus 0,1,2` to distribute jobs across GPUs. Add `--dry-run` to list jobs before preparing data or starting training. Completed jobs with matching inputs are skipped; `--force` reruns them.

Results are written to `flygcl/runs/<benchmark>/<setting>/FlyGCL/seed-<seed>/final_results.json`. Skill assessment reports the three input settings above; anticipation reports ego/exo verb and noun recall plus their aggregate. Summaries contain means and standard errors across the completed seeds, in `flygcl/runs/summary/skill.csv` and `flygcl/runs/summary/anticipation.csv`. Stream manifests and training logs are stored under `flygcl/runs/manifests/` and `flygcl/runs/logs/`.

Implementation details are organized under `flygcl/`, with experiment settings in `flygcl/configs/`.
