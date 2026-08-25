## Dataset Generation

Replica meshes and Semantic-NeRF trajectories are **not** shipped here — download them locally.

1. Semantic-NeRF poses ([Dropbox](https://www.dropbox.com/scl/fo/puh6djua6ewgs0afsswmz/AGudMbll0n0v_iADmqrrRds?rlkey=ep5495umv628y2sk8hvnh8msc&e=1&dl=0)): put `traj_w_c.txt` under `Replica-Dataset/Replica_Dataset/<scene>/Sequence_1/` (or set `POSE_ROOT`).
2. Replica meshes ([official release](https://github.com/facebookresearch/Replica-Dataset?tab=readme-ov-file)): place under `Replica-Dataset/replica_v1/<scene>/habitat/`.
3. Split poses → replay → (optional) merge:
```bash
bash scripts/dataset/split_train_test.sh
bash scripts/dataset/replay_initial.sh
# merge: see scripts/dataset/README.md
```
