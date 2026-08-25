# Dataset scripts

All commands below assume repo root.
Replica meshes / Semantic-NeRF trajectories stay local (see [DATASET_GENERATION.md](../../DATASET_GENERATION.md)).

## Split train/test poses

```bash
bash scripts/dataset/split_train_test.sh
# POSE_ROOT=/path/to/Replica_Dataset INITIAL=15 bash scripts/dataset/split_train_test.sh
```

## Replay initial trajectories (Habitat -> NeRF dataset)

```bash
bash scripts/dataset/replay_initial.sh
```

## Merge into NeRF-style dataset (prefixed filenames)

```bash
bash scripts/dataset/merge_nerf_dataset.sh <collected_images_dir> [SCENE] [SEQ] [INITIAL_VIEW]
```

## Resize images

```bash
python scripts/dataset/resize_images.py path/to/images [--size 518]
```

See [DATASET_GENERATION.md](../DATASET_GENERATION.md) for the full data prep flow.
