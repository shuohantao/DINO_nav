# DINO-Nav

Training-free image-goal navigation with frozen DINOv2 features, a directed
observation/action graph, and local feature-space model-predictive control (MPC).
The reproducible demo navigates from a bedroom to a TV room in a real
Matterport3D scan rendered by Habitat-Sim.

No checkpoints, scene files, or generated results are included in this repository.
The commands below download the required assets and reproduce the complete pipeline.

## What the pipeline does

1. **Collect a route.** Execute 15 cm forward moves and 15 degree turns, saving
   RGB-D observations and frozen DINO features after every action. Each node
   stores a global CLS descriptor and a 16 x 16 patch-feature grid; each directed
   edge stores the action actually executed between observations.
2. **Retrieve and route.** Encode the current and goal images, retrieve graph
   nodes by CLS cosine similarity, and run Dijkstra with edge cost equal to
   recorded action count. CLS is a transformer token output, not mean-pooled patches.
3. **Traverse.** Replay the recorded actions along the selected path.
4. **Refine.** Lift current metric depth into local 3D points carrying DINO patch
   features. Render candidate future feature maps, evaluate patch cosine loss
   and visibility penalties, execute one action, observe again, and replan.
5. **Compare and visualize.** Run the same local MPC from the initial view without
   graph assistance; save both trials, numerical reports, RGB/DINO comparisons,
   and videos with fixed initial/goal images above the execution.

The default episode is a single directed route. Collection uses the navigation
mesh as an oracle; graph retrieval and local MPC do not receive the goal pose
or navigation mesh. MPC scores hypothetical views with its local point renderer,
without querying Habitat for lookahead images.

## 1. Set up Linux or WSL2

The tested setup is **x86-64 Ubuntu 24.04 under WSL2**, Python 3.9,
Habitat-Sim 0.3.3, and PyTorch 2.7.1 with CUDA 12.8. The experiment ran on an
8 GB RTX 5070 Laptop GPU. Native Windows Python is not the supported backend;
on Windows, run these commands inside an Ubuntu WSL2 terminal.

From the repository root:

```bash
# If these system prerequisites are missing:
sudo apt-get update
sudo apt-get install -y curl bzip2 ca-certificates libegl1 libgl1 libgl1-mesa-dri

bash setup_wsl.sh
```

Setup downloads micromamba into `.tools/` and creates an isolated environment
at `$HOME/.local/share/dino-nav-env`. It installs the Habitat base from
[`environment.yml`](environment.yml), PyTorch/torchvision from the CUDA 12.8
wheel index, and the pinned dependencies in [`requirements.txt`](requirements.txt).
It also installs the PyPI llvmlite wheel to avoid the shared-LLVM conflict
encountered with Mesa rendering in WSL. Allow several GB of disk space for
the environment and package caches.

`run_wsl.sh` invokes that environment's Python from the repository root; no
manual activation is needed. Despite its name, the wrapper also works on Linux.
For a different environment location, export `DINO_ENV_PATH` before **both**
setup and subsequent commands:

```bash
export DINO_ENV_PATH="$HOME/.local/share/my-dino-nav-env"
bash setup_wsl.sh
```

An NVIDIA driver exposing CUDA to Linux/WSL is needed for GPU inference.
The model falls back to CPU if CUDA is unavailable. For a CPU-only PyTorch
installation, set `DINO_TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`
when running setup; CPU performance has not been benchmarked.

From PowerShell, the equivalent wrapper form is:

```powershell
wsl -d Ubuntu-24.04 -- bash setup_wsl.sh
wsl -d Ubuntu-24.04 -- bash run_wsl.sh run_pipeline.py --help
```

Run these from this repository's directory, and substitute your installed WSL
distribution name if it differs.

## 2. Download the scene

```bash
bash run_wsl.sh download_real_scene.py
```

This downloads the official **67.8 MB Habitat Matterport3D example archive**,
checks its SHA-256, and extracts it into `data/mp3d_example/`. It includes:

```text
data/mp3d_example/
  mp3d.scene_dataset_config.json
  MP_TOS.pdf
  17DRP5sb8fy/
    17DRP5sb8fy.glb
    17DRP5sb8fy.navmesh
    17DRP5sb8fy.house
    17DRP5sb8fy_semantic.ply
```

The scene config supplies the coordinate orientation and navigation assets;
do not replace it with a synthetic-room config. Review the distributed
`MP_TOS.pdf` for dataset usage terms. Only this public example is required;
the full Matterport3D dataset is not needed.

To extract a previously downloaded archive or use another local destination:

```bash
bash run_wsl.sh download_real_scene.py \
  --archive /path/to/mp3d_example_v1.1.zip --output /path/to/mp3d_example
```

For a custom destination, pass `--data-dir /path/to/mp3d_example` to the runner.

## 3. Download the DINO checkpoint

```bash
bash run_wsl.sh download_checkpoints.py
```

This loads the same frozen **DINOv2 ViT-S/14** used by the pipeline, downloads
its official pretrained weights through Torch Hub, and verifies the output
shapes: 384-dimensional CLS and 16 x 16 x 384 patch features for a 224 x 224 image.

The Torch Hub source is pinned to commit
`e1277af2ba9496fbadf7aec6eba56e8d882d1e35` for Python 3.9 compatibility.
The default locations are:

```text
.cache/torch/hub/facebookresearch_dinov2_e1277af2ba9496fbadf7aec6eba56e8d882d1e35/
.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth
```

No training or fine-tuning is required. Set `TORCH_HOME` for a custom cache,
and use the same value when downloading and running:

```bash
export TORCH_HOME="$HOME/.cache/dino-nav/torch"
bash run_wsl.sh download_checkpoints.py
```

The first download requires internet access to GitHub and Meta's download host.
Subsequent runs reuse the cache. The runner can also trigger this download
automatically if the prefetch step is skipped.

## 4. Run the pipeline

```bash
# Collect the graph, execute graph + MPC, and compare against local MPC alone.
bash run_wsl.sh run_pipeline.py

# Check recorded-action replay and that the goal image is absent from collection.
bash run_wsl.sh verify_run.py --run-dir outputs/long_route

# Export RGB/DINO panels, collection/execution videos, and the combined video.
bash run_wsl.sh visualize.py --run-dir outputs/long_route
```

The episode comes from [`configs/long_route.json`](configs/long_route.json),
not from any pre-existing output files. Its goal looks inward into the TV room,
45 cm before the far collection endpoint. Collection passes near that location
with the opposite heading, continues to the endpoint, and turns inward; the
goal RGB image itself is held out.

The default shortest navigable distance is approximately **17.7 m**. The
navigation controller still uses a camera agent with navigation-mesh collision
constraints, not wheel or motor dynamics.

Use a new output directory for another run:

```bash
bash run_wsl.sh run_pipeline.py --output outputs/my_run --horizon 3 --action-budget 250
bash run_wsl.sh verify_run.py --run-dir outputs/my_run
bash run_wsl.sh visualize.py --run-dir outputs/my_run --fps 6
```

The runner refuses a nonempty destination by default. `--overwrite` explicitly
allows replacing results there; rerun visualization afterward to update media.
The action budget includes graph traversal and local refinement. The default
collection budget is 400 follower steps; final heading alignment follows.
Candidate enumeration grows exponentially with `--horizon` (supported: 1-6).
Run any entry point with `--help` for its options.

## Outputs

All generated files live beneath the selected output directory:

| File | Contents |
|---|---|
| `collection.npz` | Collected RGB-D, DINO patches/CLS, and evaluation positions |
| `edges.json`, `episode.json` | Directed recorded actions and episode configuration |
| `summary.json` | Both methods' distances, action counts, losses, and limitations |
| `graph_mpc/report.json`, `local_mpc/report.json` | Per-action traces and metrics |
| `graph_mpc/states.npz`, `local_mpc/states.npz` | Initial, goal, final, and execution tensors |
| `collection_rgb_dino.mp4` | Collection observations and DINO features |
| `graph_mpc/initial_goal_execution.mp4` | Fixed initial/goal RGB above execution RGB/DINO |
| `local_mpc/initial_goal_execution.mp4` | The same layout for the local-only comparison |
| `current_goal.png`, `final_comparison.png` | Shared-PCA feature comparisons |
| `trajectories.png` | Executed paths using evaluation-only ground truth |
| `execution_verification.json`, `media_verification.json` | Replay and video checks |

The visualizer uses a single PCA basis and color scale fitted to the collection.
Colors are a visualization of features, not semantic class labels. Video FPS
controls playback and does not represent physical execution time.

In the recorded reference trial, the graph had **165 nodes**, graph replay
executed **164 actions**, and local refinement executed **two forward moves**:

| Method | Final position error | Final heading error | Total traveled distance |
|---|---:|---:|---:|
| Graph + MPC | 0.167 m | approximately 0 degrees | 18.49 m |
| Local MPC only | 12.055 m (17.666 m navigable distance remaining) | 15 degrees | 0 m |

These are results from one deterministic episode, not a general success rate.
Renderer, dependency, and device differences may change numerical results.

## Checks and troubleshooting

```bash
# Core geometry, visibility, action direction, CLS retrieval, and directed routes.
# These checks do not construct Habitat or load model weights.
bash run_wsl.sh -m unittest -v test_core

# Confirm dependency metadata is consistent.
bash run_wsl.sh -m pip check
```

- **EGL or rendering failure:** the default `HABITAT_GPU_DEVICE=-1` lets Habitat
  choose its EGL device independently of CUDA. This used Mesa llvmpipe CPU
  rendering in the tested WSL setup, while DINO ran on CUDA. On native Linux
  with working NVIDIA EGL, try `HABITAT_GPU_DEVICE=0 bash run_wsl.sh run_pipeline.py`.
- **Missing scene:** rerun the scene downloader and ensure `--data-dir` names
  the directory containing `mp3d.scene_dataset_config.json`.
- **Torch Hub download failure:** check internet access, retry the checkpoint
  command, and ensure `TORCH_HOME` is the same for prefetch and execution.
- **Existing output folder:** choose a new `--output`, or explicitly use
  `--overwrite`. Old media are regenerated by the visualizer, not the runner.

## Scope

- The model, policy, and scene representation are not trained. Local lookahead
  uses point splatting, not optimized Gaussian splatting or a learned dynamics model.
- Metric RGB-D, calibrated planar actions, and a static scene are assumed.
- Data collection is navmesh-guided; autonomous exploration is not implemented.
- The graph in this demo is a directed chain. Traversal replays actions open-loop,
  then invokes local MPC. It does not yet test branching routes, online graph
  relocalization, motion noise, or physical mobile-robot dynamics.
- Local features are rebuilt from the current observation. Multi-view fusion
  and reliable handling of unseen space are not implemented.
- Local MPC can stop far from the goal. A low DINO loss is not a pose-success
  guarantee; use the independent pose metrics and visual comparisons.

## Source layout and Git policy

```text
configs/long_route.json  Reproducible benchmark episode
navigation.py           Frozen encoder, directed graph, feature renderer, MPC, Habitat backend
run_pipeline.py         Collection and matched navigation trials
visualize.py            Panels, videos, PCA, and media checks
verify_run.py           Recorded-action and held-out-image checks
download_real_scene.py  Official scene downloader with archive checksum
download_checkpoints.py Official DINO checkpoint prefetch and shape check
setup_wsl.sh            Portable environment setup
run_wsl.sh              Python wrapper for the isolated environment
environment.yml         Habitat/Python base dependencies
requirements.txt        Pinned Python dependencies
test_core.py            Lightweight correctness checks
```

`.gitignore` excludes `data/`, checkpoints/weights, `.cache/`, `.tools/`,
environments, `outputs/`, media, logs, and `local_notes/`. Local paper drafts
and previous results may be kept in `local_notes/`; they are not needed to run
the pipeline. Commit source, config, tests, and documentation only. Downloads
remain governed by their upstream licenses and dataset terms.

## Upstream sources

- [DINOv2 source and pretrained models](https://github.com/facebookresearch/dinov2)
- [Habitat-Sim v0.3.3 installation instructions](https://github.com/facebookresearch/habitat-sim/tree/v0.3.3)
- [Habitat official example dataset registry](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/src_python/habitat_sim/utils/datasets_download.py)
- [PyTorch 2.7.1 installation matrix](https://pytorch.org/get-started/previous-versions/#v271)
