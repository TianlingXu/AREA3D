
<h1 align="center"> AREA3D: Active Reconstruction Agent with Unified Feed-Forward 3D Perception and Vision-Language Guidance </h1>

<div align="center">

#### [[Project Page]](https://area3d.github.io/) [[Paper]](https://area3d.github.io/area3d.pdf) [[ArXiv]]()

</div>
<!-- [Tianling Xu](https://wenlong.page)<sup>1</sup>, [Shengzhe Gan](https://www.chenwangjeremy.net/)<sup>1</sup>, [Leslie Gu](https://ai.stanford.edu/~zharu/)<sup>1</sup>, [Yuelei Li](https://yunzhuli.github.io/)<sup>1,2</sup>, [Fangneng Zhan](https://jiajunwu.com/)<sup>1</sup>, [Hanspeter Pfister](https://profiles.stanford.edu/fei-fei-li)<sup>1</sup>

<!-- <sup>1</sup>Southern University of Science and Technology, <sup>2</sup>Harvard University
<sup>3</sup>California Institute of Technology
<sup>4</sup>Massachusetts Institute of Technology --> -->

<img  src="media/teaser.png">


## TO DO
- [x] Release installation guide.
- [x] Release minimal start script.  
- [ ] Release evaluation code.


## 🔨Installation

- Create a conda environment (includes Habitat-Sim for scene-level runs):
```Shell
conda create -n area3d python=3.9
conda activate area3d
```
- Install PyTorch with a CUDA build matching your driver.

- Install dependencies:
```Shell
pip install -r src/vggt/requirements.txt
pip install -r src/vggt-omega/requirements.txt
pip install -e src/vggt-omega
# scene-level rendering also requires habitat-sim (see Habitat-Sim docs for your CUDA version)
```

Request access and download [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) weights, then set:

```Shell
export VGGT_OMEGA_CHECKPOINT=/path/to/vggt_omega_1b_512.pt
```

(`src/vggt/` is kept for reference; the default pipeline uses VGGT-Omega.)

## Dataset

- See https://github.com/facebookresearch/Replica-Dataset?tab=readme-ov-file for 3D asset download.
  Place meshes under `Replica-Dataset/replica_v1/<scene>/habitat/` (e.g. `mesh_semantic.ply`, `mesh_semantic.navmesh`).

- Initial benchmark poses and images: see [DATASET_GENERATION.md](DATASET_GENERATION.md).

## Scene-level

```bash
conda activate area3d
export VGGT_OMEGA_CHECKPOINT=/path/to/vggt_omega_1b_512.pt
export VLM_MODEL_NAME=/path/to/InternVL2_5-8B    # optional

bash scripts/run_active_recon.sh room_0
# bash scripts/run_active_recon.sh office_0 top_k_views=60
```

Entry point: `src/active_recon.py` (via `scripts/run_active_recon.sh`). Edit `src/configs/runs/<scene>.yaml` or pass `key=value` overrides.



If you find this work useful in your research, please cite using the following BibTeX:

```bibtex
@inproceedings{xu2026area3d,
  title={AREA3D: Active Reconstruction Agent with Unified Feed-Forward 3D Perception and Vision-Language Guidance},
  author={Xu, Tianling and Gan, Shengzhe and Gu, Leslie and Li, Yuelei and Zhan, Fangneng and Pfister, Hanspeter},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```
