# DINO-Nav

DINO-Nav uses a recorded RGB-D survey and frozen DINOv2 features to navigate to the pose of a goal photograph. This guide reproduces the report's **50 held-out episodes across ten HM3D mini-val scenes** and its **50-episode perturbation study in scan 00806**.

## What the pipeline does

1. **Record a survey.** A simulated robot in Habitat-Sim moves forward in 15 cm steps and turns in 15° increments. The survey records the executed actions along a route through the scene.
2. **Build and search the graph.** The evaluator replays the survey and encodes each 224 × 224 RGB image with frozen DINOv2. Graph nodes store image descriptors and can retain a 16 × 16 grid of patch features for controllers that use them. Directed edges store the recorded actions between views. The robot retrieves start and goal nodes by comparing image descriptors, then finds a route through the graph.
3. **Follow the route and approach the goal.** The replay baseline executes the recorded commands. Feature-space MPC uses depth to project live DINO features into nearby candidate views and chooses a short action sequence. Pose-space MPC searches directly over candidate camera poses and uses the best match to align at the start, correct drift during replay, and approach the goal photo.
4. **Score and visualize.** The evaluator uses the simulated robot's final pose to score success and writes per-episode results for comparison and video replay. The navigation mesh guides survey collection. During evaluation, the graph controllers navigate using the survey and camera observations.

## Which benchmark to run

| Benchmark | Survey and episodes | What it measures |
|---|---|---|
| MP3D course benchmark | One short survey per episode in the public example scan `17DRP5sb8fy`. There are 10 validation and 30 held-out episodes, evenly divided between within-room and across-room routes in each split. | The effects of graph memory, route replay, and local refinement on matched episodes in one building. |
| HM3D ten-scene evaluation | One shared coverage tour per scan. The first five pairs per scan are for tuning, and the next five produce the 50 held-out trials per method. | How the controllers generalize to held-out start and goal pairs across ten mapped scenes. |
| HM3D scan 00806 perturbation study | All 50 pairs from one shared tour, with a clean baseline and five sensor or actuation noise combinations. | How the same controllers respond to different kinds of noise on the same episodes. |

The bedroom-to-TV-room MP3D demo is the report's preliminary example. [Course benchmark and pilot commands](README.md#course-benchmark)

## 1. Set up Linux or WSL2

The reference setup used x86-64 Ubuntu 24.04 under WSL2, Python 3.9, Habitat-Sim 0.3.3, and an RTX 5070 Laptop GPU with 8 GB of VRAM. Run these commands in an Ubuntu shell.

Install the system tools and EGL/OpenGL libraries, clone the repository, and create its Python environment. Setup uses micromamba for Habitat-Sim and installs the pinned Python packages, including headless OpenCV for the map planner. The report identifies revision `52ef772` for the perturbation study.

```bash
sudo apt-get update
sudo apt-get install -y git curl bzip2 ca-certificates libegl1 libgl1 libgl1-mesa-dri
git clone https://github.com/shuohantao/DINO_nav.git
cd DINO_nav
git checkout --detach 52ef772
export DINO_ENV_PATH="$HOME/.local/share/dino-nav-report-env"
export TORCH_HOME="$PWD/.cache/torch"
bash setup_wsl.sh
bash run_wsl.sh download_checkpoints.py
```

`run_wsl.sh` selects the project Python on Linux and WSL. The checkpoint command downloads the pinned DINOv2 ViT-S/14 source and weights and verifies that the encoder works. Set the same environment variables again if you open a new shell. For CPU-only installation, set `DINO_TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu` before setup. The timings below are from GPU-enabled runs.

Example output, abbreviated:

```text
Environment ready: /home/user/.local/share/dino-nav-report-env
Checkpoint ready on cuda: patches=(16, 16, 384), CLS=(384,)
```

## 2. Install scene assets and choose trajectories

### Matterport3D and HM3D

Both datasets contain indoor scans from Matterport captures that Habitat-Sim can render. The repository's MP3D pilot and course benchmark use the public Matterport3D example. Run `bash run_wsl.sh download_real_scene.py` to fetch that scan and its Habitat dataset config into `data/mp3d_example/`. Additional MP3D scans require approved dataset access. The collector can use the room outlines in MP3D's `.house` files to select survey stops. [Matterport3D setup](README.md#more-matterport3d-scans)

The report tables use Habitat-Matterport 3D (HM3D) mini-val. For these scans, the collector chooses stops to cover navigable floor area and follows stairs where the navigation mesh connects floors. The Habitat-format archive supplies compressed `.basis.glb` meshes and matching `.basis.navmesh` files. HM3D meshes are already y-up, so the loader can use the scene and its adjacent navigation mesh directly.

### HM3D setup for the report

Sign in with a Matterport account, accept the dataset agreement, and download `hm3d-minival-habitat-v0.2.tar`. It supplies the ten scene meshes and navigation meshes. [HM3D download instructions](https://github.com/matterport/habitat-matterport-3dresearch)

Replace the archive path with your download location. Extract it so the directory passed to `--data-dir` directly contains the scan folders.

```bash
hm3d="$PWD/data/scene_datasets/hm3d/minival"
tours="$PWD/configs/hm3d_minival_tours"
runs="$PWD/outputs/reproduction"

mkdir -p "$hm3d"
tar -xf /path/to/hm3d-minival-habitat-v0.2.tar -C "$hm3d"
ls "$hm3d/00806-tQ5s4ShP627"
```

Use the **tracked** `configs/hm3d_minival_tours/` for the report runs. It contains the frozen action tapes and 50 start/goal pairs per scan. The commands generate fresh results in `outputs/reproduction/` from those files, the downloaded scene assets, and the checkpoint.

To repeat collection, use the same seed and sampling settings. The collector drives between coverage stops on the navigation mesh, records the actions, and samples pairs at least 3 m apart by navigable distance. The second command optionally verifies the tracked tours by replaying them with rendering.

```bash
bash run_wsl.sh collect_trajectories.py --data-dir "$hm3d" \
  --seed 8803 --episodes-per-scan 50 --d-min 3 --output "$runs/recollected_tours"

bash run_wsl.sh collect_trajectories.py --data-dir "$hm3d" --check "$tours"
```

On the reference setup, collection for all ten scans took **under a minute**, and the rendered check took **about five minutes**.

## 3. Run the ten-scene held-out evaluation

The evaluator replays each scan's survey to build its graph. The flags below skip the first five tuning pairs and select episodes **005–009** per scan, for 50 held-out episodes total. For a quick pipeline check, add `--scans 00806-tQ5s4ShP627`, use `--episodes-per-scan 1 --methods graph_mpc`, and choose a separate output directory.

```bash
bash run_wsl.sh evaluate_trajectories.py \
  --dataset "$tours" --data-dir "$hm3d" \
  --skip-episodes 5 --episodes-per-scan 5 --nominal-only \
  --methods graph_mpc closed_loop graph_mpc_pose map_planner \
  --output "$runs/heldout"
```

The pose-registration baseline uses `graph_pose` from revision `82d1d52`. Run it in a separate Git worktree with the same assets and the same held-out episode slice.

```bash
git worktree add --detach ../DINO_nav-registration 82d1d52
bash ../DINO_nav-registration/run_wsl.sh evaluate_trajectories.py \
  --dataset "$tours" --data-dir "$hm3d" \
  --skip-episodes 5 --episodes-per-scan 5 --methods graph_pose \
  --output "$runs/heldout_registration"
```

A trial succeeds when it issues STOP within 0.30 m and 15° of the goal. SPL is success weighted by path length. Each output directory has a `summary.json` with overall metrics and successes by scan. Per-episode reports also include the shortest navigable distance and distance along the recorded tour between the anchors, as used in the report appendix.

| Report controller | Method ID | Successes | Median position error | Median heading error | SPL |
|---|---|---:|---:|---:|---:|
| Replay + feature MPC | `graph_mpc` | 2/50 | 3.855 m | 15.0° | 0.025 |
| Belief-based follower | `closed_loop` | 9/50 | 2.328 m | 0.0° | 0.119 |
| Pose registration | `graph_pose` | 26/50 | 0.273 m | 0.0° | 0.263 |
| Pose-space MPC | `graph_mpc_pose` | 38/50 | 0.162 m | 0.0° | 0.371 |
| Metric map (SLAM) | `map_planner` | 40/50 | 0.09 m | — | 0.623 |

Example evaluator output:

```text
00800-TEEsavR23oF: building graph from 960 views
…
"graph_mpc_pose": {
  "episodes": 50,
  "successes": 38,
  "spl": 0.371
}
```

Budget **several hours**. It may take **3 hours** or more.

## 4. Run the scan 00806 perturbation study

The tracked `00806-tQ5s4ShP627` tour and pairs match the archived single-scene study. This command runs all 50 pairs with nine methods under nominal conditions and the five seeded combinations in `configs/perturbation.json`. The survey and goal image stay clean.

```bash
bash run_wsl.sh evaluate_trajectories.py \
  --dataset "$tours" --data-dir "$hm3d" \
  --scans 00806-tQ5s4ShP627 --episodes-per-scan 50 \
  --perturbations configs/perturbation.json \
  --methods local_mpc graph_replay graph_rgb_mpc graph_mpc graph_align_mpc \
            graph_closed_mpc closed_loop graph_mpc_pose map_planner \
  --output "$runs/scan00806"
```

The report uses RGB blur with Gaussian sigma 3.2 px, a mean of four patches per frame, and a typical patch radius of 50 px. Depth noise reaches 0.10 m near discontinuities. Actuation errors reach ±5 cm longitudinally, ±3 cm laterally, and ±5° per turn.

| Controller | Clean | RGB | Depth | Sensors | Motion | All |
|---|---:|---:|---:|---:|---:|---:|
| Local-only MPC | 0 | 0 | 0 | 0 | 0 | 0 |
| Graph replay | 2 | 2 | 2 | 2 | 0 | 0 |
| Replay + RGB MPC | 2 | 2 | 2 | 2 | 0 | 0 |
| Replay + feature MPC | 3 | 2 | 3 | 2 | 1 | 1 |
| Start alignment | 2 | 2 | 2 | 2 | 1 | 1 |
| Node following | 11 | 8 | 12 | 4 | 11 | 11 |
| Belief-based follower | 15 | 17 | 18 | 20 | 16 | 11 |
| Pose-space MPC | 45 | 45 | 45 | 45 | 37 | 35 |
| Metric map (SLAM) | 49 | 49 | 49 | 49 | 49 | 47 |

Each entry counts successes out of 50. The five `perturbation-*.json` files in the scan directory contain the condition results. `summary.json` contains clean medians across all trials, including failures. Its planning latency field takes the median recorded local-call time within each episode, then the median across episodes with timings.

All 50 pairs, nine methods, and six conditions total **2,700 trials**. Budget **several hours**. It may take **8 hours** or more.

## 5. View tables, videos, and MATLAB plots

Render the final results using the commnd below. The video replays the saved commands with the recorded noise seed and shows the camera, depth, DINO features, goal views, and path.

```bash
bash run_wsl.sh visualize_results.py \
  --run-dir "$runs/scan00806" --data-dir "$hm3d" --serve
```

The evaluator saves `results.mat` at the end. In MATLAB, run `plot_benchmark_results` and select that MAT file. Its plotting config selects the methods, perturbations, and metrics. Use the evaluator's JSON summaries when comparing the report's medians across all trials.
