# Continual ego-exo video understanding

This package provides FlyGCL training and evaluation pipelines for EgoExoLearn and EgoExo-Fitness.

## Coverage

| Dataset and task | Sessions | Input settings | Evaluation |
|---|---:|---|---|
| EgoExoLearn skill assessment | 4 | TL ego-exo, RN ego-exo, ego-only | Ranking accuracy, `A_last`, `F_T`, `A_auc` |
| EgoExoLearn action anticipation | 8 | Ego-exo, ego-only | Top-5 verb/noun recall, `A_last`, `A_auc` |
| EgoExo-Fitness skill assessment (`cvsd`) | 4 | TL ego-exo, RN ego-exo, ego-only | Ranking accuracy |
| EgoExo-Fitness action classification (`ac`) | 4 | Ego with auxiliary exo views, ego-only | 12-way accuracy |
| EgoExo-Fitness sequence verification (`cvsv`) | 4 | Ego-exo, ego-only | ROC-AUC, mAP, Rank-1 |
| EgoExo-Fitness guidance-based execution verification (`gev`) | 4 | Ego-exo, ego-only | Accuracy, F1 |

Both datasets use a single-pass training stream with 50% disjoint and 30% blurry ratios. On EgoExoLearn, skill sessions follow the action groups `06`, `18`, `20`, and `13/14/15`, and anticipation sessions follow the eight procedures. On EgoExo-Fitness, six of the twelve action classes are disjoint. The sampler moves 30% of the other six classes’ training samples outside their home session. Primary Fitness evaluation uses the disjoint classes of the seen sessions.

## Installation

```bash
conda create -n flygcl-egoexo python=3.10 -y
conda activate flygcl-egoexo
pip install -r requirements.txt
```

For EgoExo-Fitness, run `pip install -r fitness/requirements.txt` in the same environment. CVSD, CVSV and GEV require CUDA.

## Data

Obtain the annotations and extracted features from the official [EgoExoLearn project](https://github.com/OpenGVLab/EgoExoLearn). Set the paths under `data:` in `flygcl/configs/skill.yaml` or `flygcl/configs/anticipation.yaml`; relative paths are resolved from this package directory when using `reproduce.py`.

- **Skill assessment:** training and validation pair lists (each line contains the better and worse clip IDs), ego features as `<clip_id>.npz` files containing an `arr_0` array of shape `[T, 1024]`, and exo feature folders named `06`, `18`, `20`, and `131415`.
- **Action anticipation:** `ego_{train,val,test}_valid.csv` and `exo_{train,val,test}_valid.csv`, `valid_verbs.txt`, `valid_nouns.txt`, procedure metadata in `video_meta_downsampled.json`, and video features as `<video_id>.pt` tensors of shape `[T, D]`. Validation annotations are used for evaluation; test annotations are also read when constructing the stream to exclude overlapping training events.

For EgoExo-Fitness AC, pass the frame feature directory as `--feature-root` and the downloaded `subaction_level_annotations_ant13_style_v1.json` as `--annotation-file`. CVSD, CVSV and GEV read prepared `<clip_id>.npz` files with `arr_0` of shape `[1, T, 512]` for the supplied split lists. For ego-exo settings, supply action-specific exo clip features alongside the ego clips or via `--exo-feature-root`. [EgoExo-Fitness data and annotations](https://github.com/iSEE-Laboratory/EgoExo-Fitness/tree/main/Raw_annotations)

## Reproduce

Run from this directory. All commands use seeds 42, 43, and 44 by default.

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

For EgoExoLearn, use `--config` for a custom configuration or `--gpus 0,1,2` to distribute jobs across GPUs. Completed jobs with matching inputs are skipped; `--force` reruns them.

EgoExoLearn results are written to `flygcl/runs/<benchmark>/<setting>/FlyGCL/seed-<seed>/final_results.json`. Skill assessment reports the three input settings above; anticipation reports ego/exo verb and noun recall plus their aggregate. Summaries contain means and standard errors across the completed seeds, in `flygcl/runs/summary/skill.csv` and `flygcl/runs/summary/anticipation.csv`. Stream manifests and training logs are stored under `flygcl/runs/manifests/` and `flygcl/runs/logs/`.

Run a Fitness task by its name in the coverage table. For example, to run skill assessment with ego features:

```bash
python reproduce.py fitness cvsd --setting ego_only_raan --feature-root /path/to/clip_features
```

Fitness runs FlyGCL for all input settings by default. Use `--seeds 42` for a single seed or `--dry-run` to list the jobs. Per-seed matrices are saved under `flygcl/runs/fitness/<task>/<setting>/<method>/seed_<seed>/`, with mean and SEM in `flygcl/runs/fitness/summary/`.
