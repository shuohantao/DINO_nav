# DINO-Nav

Training-free image-goal navigation with frozen DINOv2 features, a directed
observation/action graph, and local feature-space model-predictive control (MPC).
The reproducible demo navigates from a bedroom to a TV room in a real
Matterport3D scan rendered by Habitat-Sim. The final method,
[`graph_mpc_pose`](#final-method-graph_mpc_pose), runs the MPC over candidate
poses around the robot instead of short action sequences. It is evaluated on
the room-covering trajectories.

The repository collects navigation data in two ways. The
[course benchmark](#course-benchmark) records a short survey for each of 40
frozen episodes in one scan.
[Room-covering trajectories](#room-covering-trajectories-across-scans) record
one long trajectory per scan, across as many scans as requested, and sample
start/goal pairs around each one.

No checkpoints, scene files, or generated results are included in this repository.
The commands below download the public assets and reproduce the complete pipeline.
More scans come from Matterport3D (MP3D), which requires an approved access
request ([More Matterport3D scans](#more-matterport3d-scans)), or from HM3D,
which requires only a free Matterport account ([HM3D scans](#hm3d-scans)).

## Course benchmark

The benchmark measures whether graph memory helps reach a photographed goal
and whether local DINO feature planning improves the final pose. It uses one
Matterport3D scan (`17DRP5sb8fy`) from Habitat's MP3D v1.1 example. The data
consist of rendered 224 × 224 RGB-D observations, a goal RGB image, and a
directed survey recorded for each episode. Evaluation measures navigation
with prior coverage in this building. [Habitat dataset registry](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/src_python/habitat_sim/utils/datasets_download.py#L130-L135)

| Frozen split | Within one room | Across rooms | Use |
|---|---:|---:|---|
| Validation | 5 | 5 | Tune and freeze settings |
| Held-out test | 15 | 15 | Score all four methods on the same 30 episodes |

The minimum start-to-goal separation is **0.75 m along the survey within a
room** and **3.00 m along the survey across rooms**. On the held-out split,
the corresponding ranges are 0.75–1.65 m and 3.01–8.74 m. The
previous bedroom-to-TV-room demo is a separate pilot. Room interiors and
corridors can recur across splits. Each episode has a distinct start and
goal location. The split tests new episodes within a mapped scene. For many
scans with one shared trajectory each, see
[Room-covering trajectories across scans](#room-covering-trajectories-across-scans).

| Method | How it navigates | Question answered by comparing with the full method |
|---|---|---|
| Graph + feature MPC (`graph_mpc`) | Retrieve start and goal nodes with DINO CLS, replay the route, then refine with projected patch features. | Full method |
| Local feature MPC (`local_mpc`) | Run the same feature MPC directly from the start using the current RGB-D view and goal image. | Does prior route memory help, particularly across rooms? |
| Graph replay (`graph_replay`) | Use the same retrieval and recorded actions, then issue STOP at the retrieved node. | How much position and heading error does local refinement remove? |
| Graph + RGB-splat MPC (`graph_rgb_mpc`) | Follow the same replay, project current RGB into each candidate view, then encode that view with DINO to score it. | What changes in alignment and decision time when the controller projects features directly? |

**Episode construction.** The fixed manifest stores start and goal poses as
`[world_x, -world_z, yaw_radians]`. Mapping always begins at `survey_start`
and executes the original `survey` tape (`F`, `L`, `R`). Navigation begins
at the separately sampled `start`. A seeded sampler places both navigation
poses 0.12–0.60 m walking distance from their nearest recorded waypoint
(their **anchor**), with a heading offset of up to 30°. The start anchor
precedes the goal anchor on the directed route. Sampling gives preference
to underrepresented goal thirds within each split and route class. The 30
test goals fall in the early, middle, and late thirds in counts of 8, 10,
and 12. The shortest within-room survey is 0.90 m long.
[Frozen episode manifest](configs/course_benchmark.json)

For each survey step, Habitat measures the shortest navigable distance between
its consecutive camera positions. `along_survey_m` sums those distances from
the start anchor to the goal anchor. Turns in place and the off-route offsets
contribute zero. This sum determines eligibility. The manifest also records
the unrestricted shortest path between the sampled poses (`geodesic_m`) and
their straight-line distance (`straight_line_m`) for analysis. The data check
replays the survey, verifies both anchors and the separation, and checks that
both navigation images are absent from the survey.

**Matched trials.** Every method starts at the same sampled navigation pose with the same
goal photograph, deterministic 15 cm forward and 15° turn actions, and a
250-action budget including STOP. The three graph methods share identical
memory, retrieval, and edge costs. All local controllers use horizon 3, the
same collision checks, patch loss, visibility mask, and STOP candidate. The
RGB predictor splats at image resolution, leaves uncovered pixels black, and
re-encodes with the same frozen ViT-S/14. The feature predictor splats
directly to the 16 × 16 patch grid. Goal pose and global geometry are
available only to episode setup and scoring.

**Scoring.** A success requires an explicit STOP within **0.30 m Euclidean
position error and 15° wrapped heading error**. Budget exhaustion and an
unreachable retrieved node both count as failures. Report successes out of 30 overall and out of 15 per route group,
with the paired difference in success rate between methods. Report median
final position and heading errors across all trials, distance traveled,
action count, and planning latency. The runner records graph retrieval and
routing time once and local decision time per replan in milliseconds. Local
timing includes current-view encoding and candidate scoring. It excludes
survey collection, goal encoding, simulator stepping, and file writes.
Compare median per-episode local decision times for the two graph + MPC
methods on the same device. The proposal targets correspond to at least
24/30 full-method successes, six more successes than local MPC, and lower
median final position error than replay alone.

After the environment, scene, and checkpoint setup below, run:

```bash
# Check every episode in Habitat. No model inference is needed.
bash run_wsl.sh benchmark.py --split all --check-data

# Generate another seeded draw on the same surveys into a new file.
bash run_wsl.sh resample_benchmark.py --seed 42 --output configs/alternative_pairs.json
bash run_wsl.sh benchmark.py --manifest configs/alternative_pairs.json --split all --check-data

# Run all four methods on a single validation episode.
bash run_wsl.sh benchmark.py --episode val-short-01 --output outputs/course_one_episode

# Use validation for tuning. Run the held-out split with the frozen settings.
bash run_wsl.sh benchmark.py --split val --output outputs/course_val
bash run_wsl.sh benchmark.py --split test --output outputs/course_test
```

Each run writes one compact JSON report per episode, with all four outcomes,
action traces, and timings. Use a fresh output directory for a repeat. The
original demo and its visualizations use the separate pipeline below.

To watch the **collected benchmark surveys**, run
`bash run_wsl.sh visualize_benchmark.py`. It replays the frozen actions in
Habitat and writes 720p MP4s to `outputs/benchmark_videos_resampled/`. The four
compilations group episodes by split and route length. The `val/` and `test/`
subdirectories hold individual clips. Each frame pairs RGB, metric depth,
and DINO features with the navigation start, held-out goal, and survey camera path. All clips share
one depth scale and one feature-color projection fitted on validation surveys.

## Room-covering trajectories across scans

[`collect_trajectories.py`](collect_trajectories.py) builds a second kind of
dataset from MP3D or HM3D scans. Instead of one short survey per episode, each
scan gets **one long trajectory that covers its reachable floor**. Many
start/goal pairs are then drawn around that trajectory.

**Trajectory.** The collector chooses a set of stops and orders them into a
short open tour, found by trying nearest neighbor from every start, then
2-opt. Habitat's greedy geodesic follower drives the tour with the
benchmark's 15 cm and 15° actions. On reaching each stop, the agent turns
right 23 times for a full view. The tour climbs stairs when the navmesh
connects floors. The result is stored like the surveys: a start pose and an
`F`/`L`/`R` tape. Collection is deterministic and does not depend on
`--seed`. Stops are chosen in one of two ways:

- **Room tour, for scans with a `.house` file (MP3D).** Rooms are the
  annotated regions in that file. Stairs, outdoor areas, and junk regions are
  left out by default (`--exclude-labels`). For each room, the collector
  samples walkable floor inside the room outline every 0.2 m. It selects a
  stop deep inside the room, favoring distance from the outline and
  discounting points with less than 0.3 m of open floor around them. It keeps
  the navmesh island that reaches the most rooms. Each room is reported as
  `covered` (the trajectory entered its outline), `missed`, `unreachable` (no
  walkable floor on the chosen island, such as a floor without navigable
  stairs), or `excluded`.
- **Area tour, for scans without one (HM3D).** HM3D has no room outlines.
  The collector draws one random walkable point per 0.05 m² of the largest
  navmesh island and keeps the points on level floor (defined under
  Episodes). Stair flights and ramps are therefore walked between floors but
  never stopped on. The most open uncovered point becomes a stop, and every
  point within `--cover-radius` (default 3 m) of it by walking distance counts
  as covered. This repeats until every point is covered. The report gives the
  stops reached and the fraction of the level floor that reached stops cover.

**Episodes.** Each endpoint lies 0.12–0.60 m by walking distance from its
nearest trajectory waypoint (`--gap-min`, `--gap-max`). It must be on level
floor, meaning the navmesh rises or falls less than 10 cm within 30 cm, which
keeps endpoints off stairs and ramps. On a room tour it must also lie inside an
included room. Its heading is within 30° of the waypoint's heading, the same
rule as `resample_benchmark.py`. A pair is accepted when the shortest
navigable path from start to goal is at least `--d-min` (default 3 m). By
default the start anchor precedes the goal anchor, because the graph methods
replay a directed chain; `--undirected` drops that requirement. Each scan's
random stream depends only on `--seed` and the scan ID, so adding scans leaves
the other scans' episodes unchanged. A scan is skipped and replaced by the
next candidate if it has no reachable floor or fewer than
`--episodes-per-scan` valid pairs.

Poses are `[world_x, -world_z, yaw_radians, world_y]`. The fourth value
selects the floor in multi-storey scans; `HabitatRoom.reset` accepts both
pose forms.

Without `--data-dir`, the collector uses the one public example scan. For
more scans, first follow [More Matterport3D scans](#more-matterport3d-scans)
or [HM3D scans](#hm3d-scans). `--data-dir` names the folder that directly
holds the scan folders. MP3D scans are `<scan>/<scan>.glb`, and HM3D scans are
`00800-TEEsavR23oF/TEEsavR23oF.basis.glb`; the folder name is the scan ID.
`--num-scans` sets how many scans to collect and defaults to every scan found.
Each trajectory is capped at `--max-steps` actions (default 10,000). Run
`bash run_wsl.sh collect_trajectories.py --help` for every option.

```bash
# Example scan only: one trajectory and 50 episodes.
bash run_wsl.sh collect_trajectories.py --output outputs/tours_example

# All 10 HM3D minival scans, then the rendered check.
bash run_wsl.sh collect_trajectories.py --data-dir data/scene_datasets/hm3d/minival \
  --output configs/hm3d_minival_tours
bash run_wsl.sh collect_trajectories.py --data-dir data/scene_datasets/hm3d/minival \
  --check configs/hm3d_minival_tours

# The first 20 scans in sorted order, 100 episodes each, at least 5 m apart.
bash run_wsl.sh collect_trajectories.py --data-dir data/scene_datasets/mp3d \
  --num-scans 20 --episodes-per-scan 100 --d-min 5 --output configs/mp3d_tours

# Explicit candidate scans; --num-scans would cap how many succeed.
bash run_wsl.sh collect_trajectories.py --data-dir data/scene_datasets/mp3d \
  --scans 2azQ1b91cZZ 8194nk5LbLH --output configs/mp3d_tours_subset

# Replay each tape with rendering and re-verify every episode.
bash run_wsl.sh collect_trajectories.py --data-dir data/scene_datasets/mp3d --check configs/mp3d_tours
```

The output folder holds `manifest.json`, with settings, collected and skipped
scans, and coverage. It also holds one `<scan>.json` per scan, with the
trajectory, a room table (room tours) or stop table (area tours), and the
episodes. On the MP3D example scan, the tour covers all 10 rooms in 544 actions
(32.0 m). On the 10 HM3D minival scans, every stop was reached and the stops
cover 100% of each scan's level floor. Tours range from 351 to 2,896 actions
(19–188 m), and at least five of them climb stairs between floors. In the
tested WSL setup, collecting all 10 took under a minute and the rendered check
took about 5 minutes. That dataset is included as `configs/hm3d_minival_tours/`.
To use it, extract the HM3D minival scans as described under
[HM3D scans](#hm3d-scans).

## Evaluating on trajectory datasets

[`evaluate_trajectories.py`](evaluate_trajectories.py) runs the navigation
methods on a dataset written by `collect_trajectories.py`. For each scan, it
replays the trajectory with rendering and builds the DINO graph once: one node
per view and one directed edge per recorded action. The course methods then run
each episode through `benchmark.run_trial`, with the course benchmark's
retrieval, routing, local MPC, and success test (STOP within 0.30 m and 15°).
The final method, `graph_mpc_pose`, keeps that retrieval, routing, and success
test (see below).

The routes are long. On HM3D minival, replaying from the start anchor to the
goal anchor takes a median of 470 recorded actions. The course benchmark's
single 250-action cap would fail two thirds of the episodes by construction,
so here each trial gets the graph route plus `--local-budget` local actions
(default 250). Besides the course metrics, each result reports SPL and, for
scoring only, how far the retrieved start and goal nodes are from the true
poses.

### Final method: `graph_mpc_pose`

`graph_mpc_pose` uses the same inputs as `graph_mpc`: the current RGB-D view
and the DINO features stored in the graph. It changes what the MPC searches
over. Instead of three-action sequences, it scores holonomic candidate poses
around the robot (±1.5 m, ±45°) by their predicted-view loss. That reaches
targets beside and behind the robot, which no short forward/turn sequence does.
A separate controller ([`relative_pose.py`](relative_pose.py)) drives to the
best pose with forward and turn actions: it turns toward the target, drives,
and turns to the target's heading, re-estimating after every action. An
estimate counts only if its loss is at most 0.35 and lower than that of any
pose 0.5 m away. Otherwise the controller coasts on its own motion.

1. **Start.** Search the top 5 retrieved start nodes and keep the best match,
   turning in place to look if none is in view. Drive onto that node.
2. **Route.** Replay the recorded actions. Every 10 of them, estimate the node
   the robot should have reached, and drive back onto it if the robot is more
   than 0.15 m or 10° off.
3. **Goal.** Drive to the goal photo's pose, turning in place to look for it if
   it is out of view, then STOP. If the goal is never found, the feature MPC
   takes over as in `graph_mpc`.

It keeps `graph_mpc`'s total budget and success test, and is the evaluator's
default method.

### Experimental variants

Two variants of `graph_mpc` can run alongside it. Both keep `graph_mpc`'s
retrieval, final MPC, total budget, and success test:

- **`graph_closed_mpc`** follows the route closed-loop. At each step it
  relocalizes among the next 10 route nodes by CLS similarity and runs the
  feature MPC toward the node 3 steps ahead. When the MPC cannot improve on the
  current view, it takes the recorded action instead.
- **`graph_align_mpc`** first runs the feature MPC toward the start node's view,
  for up to 50 actions, then replays the route as `graph_mpc` does. Alignment
  omits the planner's coverage penalty by default
  (`--align-coverage-weight 0`).

### Classical baseline: `map_planner`

The course guideline suggests comparing goal-image navigation with a map-based
planner running on a SLAM map. `map_planner` ([`map_planner.py`](map_planner.py))
is that baseline. It uses the same data as the graph methods and no DINO
features:

- **Map.** It replays the same tour and places each frame's depth in a metric
  map. Poses come from odometry along the recorded actions. The height change of
  each forward step comes from lining up the surfaces that consecutive depth
  frames see, so floors and the stairs between them stay apart. The tour's start
  pose only fixes the map's coordinate frame. Each frame also keeps its SIFT
  features with their 3D map points.
- **Localization.** A bag of SIFT words learned from the tour retrieves
  candidate map frames. SIFT matching and PnP then place the goal photo and the
  robot's start view in the map. While driving, the robot tracks its pose by
  odometry and relocalizes every 3 actions.
- **Planning.** Dijkstra runs over the walkable cells, with obstacles inflated by
  the robot radius. The robot follows the path with forward and turn actions,
  drives to the goal pose, and stops. When a relocalization shows that its
  forward motion was blocked, it cuts the cells ahead and replans.

It gets the same action budget per episode and the same success test.
`map_planner_oracle` runs the same planner with the true goal and robot poses.

```bash
# The final method on all 500 HM3D minival episodes.
bash run_wsl.sh evaluate_trajectories.py --dataset configs/hm3d_minival_tours \
  --data-dir data/scene_datasets/hm3d/minival --output outputs/hm3d_minival_eval

# Compare the variants on the first 5 episodes of each scan.
bash run_wsl.sh evaluate_trajectories.py --dataset configs/hm3d_minival_tours \
  --data-dir data/scene_datasets/hm3d/minival --episodes-per-scan 5 \
  --methods graph_mpc graph_closed_mpc graph_align_mpc --output outputs/hm3d_variants

# The final method and graph_mpc on the next 5 episodes of each scan, which were not used for tuning.
bash run_wsl.sh evaluate_trajectories.py --dataset configs/hm3d_minival_tours \
  --data-dir data/scene_datasets/hm3d/minival --skip-episodes 5 --episodes-per-scan 5 \
  --methods graph_mpc graph_mpc_pose --output outputs/hm3d_heldout

# The classical baseline on the same held-out episodes.
bash run_wsl.sh evaluate_trajectories.py --dataset configs/hm3d_minival_tours \
  --data-dir data/scene_datasets/hm3d/minival --skip-episodes 5 --episodes-per-scan 5 \
  --methods map_planner --output outputs/hm3d_heldout_map
```

Each episode writes one JSON file, so rerunning the same command resumes an
interrupted run. `summary.json` gives success, SPL, final errors, terminations,
retrieval accuracy, and planning latency for each method, overall and per scan.

Add `--perturbations` to rerun every episode under each condition in
[`configs/perturbation.json`](configs/perturbation.json): RGB blur, depth noise
at depth edges, actuation noise, and their combinations. The noise is seeded
per episode. Every method runs under it, the final method included, while the
graph and goal photo stay clean. Each scan folder then also gets one
`perturbation-<name>.json` report. [`BENCHMARK_WORKFLOW.md`](BENCHMARK_WORKFLOW.md)
covers the condition settings and
[`visualize_results.py`](visualize_results.py), which builds result tables and
replays saved episodes as videos.

On the GPU setup above, `graph_mpc` takes about 5 s per episode and
`graph_mpc_pose` 4–60 s, because each pose estimate scores a few thousand
candidate views. That search runs in torch on the GPU, or on the CPU without
one. Most of the remaining time is Habitat rendering, which uses Mesa's CPU
renderer in WSL. Building a scan's graph renders and encodes every tour view,
which takes 15 s to 2 minutes per scan here.

Results on HM3D minival, 5 episodes per scan (success = STOP within 0.30 m and 15°):

| Method | Tuning episodes (first 5) | | Held-out episodes (next 5) | |
|---|---:|---:|---:|---:|
| | Success | SPL | Success | SPL |
| `graph_mpc` | 3/50 | 0.034 | 2/50 | 0.025 |
| `graph_closed_mpc` | 4/50 | 0.037 | – | – |
| `graph_mpc_pose` | 35/50 | 0.327 | 38/50 | 0.371 |
| `map_planner` (classical baseline) | – | – | 40/50 | 0.623 |

All `graph_mpc_pose` settings were tuned on the first 5 episodes per scan, so
the held-out columns are the ones to quote. On the held-out episodes,
`graph_mpc_pose` stops a median 0.16 m from the goal (`graph_mpc`: 3.85 m). Its
12 failures are 5 goal nodes retrieved more than 1 m off, 4 other routes that
ended more than 1.5 m from the goal, and 3 final approaches that stopped short.

On the same held-out episodes, `map_planner` stops a median 0.09 m from the
goal. Both methods succeed on 35 episodes; `graph_mpc_pose` alone succeeds on 3
and `map_planner` alone on 5, so their success rates do not differ
significantly. `map_planner`'s paths are shorter (higher SPL) because it plans
through a metric map, while `graph_mpc_pose` replays the tour's route. Its map
comes from noise-free simulated depth and nearly exact action odometry: pose
errors on the 10 tours stay within 0.39 m horizontally and 0.40 m in height.
Nine of its 10 failures are goal photos that did not localize, so it drove to
the pose of the map frame retrieved for them instead; the tenth ran out of
actions after its path was blocked repeatedly. It needs 6.6 ms per action on
the CPU. Its settings were fixed on the tuning
episodes; one held-out episode exposed a turning oscillation during
development, and that fix is general.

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
`MP_TOS.pdf` for dataset usage terms. The demo and the course benchmark need
only this public example. Collecting trajectories across many scans needs the
full dataset; see [More Matterport3D scans](#more-matterport3d-scans).

To extract a previously downloaded archive or use another local destination:

```bash
bash run_wsl.sh download_real_scene.py \
  --archive /path/to/mp3d_example_v1.1.zip --output /path/to/mp3d_example
```

For a custom destination, pass `--data-dir /path/to/mp3d_example` to the runner.

### More Matterport3D scans

The other 89 Matterport3D scans are not public, and no script in this
repository can download them. Getting them takes five steps.

1. **Request access.** Sign the Matterport3D Terms of Use
   ([form](http://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf); a copy is at
   `data/mp3d_example/MP_TOS.pdf`) using your institutional email address.
   Send it to `matterport3d@googlegroups.com`. The Matterport3D team then
   grants download access, which comes with the official `download_mp.py`
   script. Keep that script out of version control, for example in `data/`,
   which Git ignores.
2. **Download only the Habitat archive.** You do not need the raw dataset.
   The script requires Python 2.7, which the DINO-Nav environment does not
   include, so run it with a separate Python 2.7 interpreter:

   ```bash
   python download_mp.py --task habitat -o data/mp3d_download/
   ```

   The archive is about 15 GB.
3. **Extract the archive** into `data/scene_datasets/mp3d/`. Each scan must end
   up in a folder named after its scan ID, with files of the same name:

   ```text
   data/scene_datasets/mp3d/
     mp3d.scene_dataset_config.json   added in step 4
     <scan>/
       <scan>.glb                     textured mesh that Habitat renders
       <scan>.navmesh                 walkable surface for motion and geodesic distances
       <scan>.house                   room outlines and labels
       <scan>_semantic.ply            semantic mesh named by the dataset config
     ...
   ```

4. **Add the scene dataset config** to that folder. Habitat publishes it at
   [`mp3d.scene_dataset_config.json`](http://dl.fbaipublicfiles.com/habitat/mp3d/config_v1/mp3d.scene_dataset_config.json).
   The copy in the example archive is identical:

   ```bash
   cp data/mp3d_example/mp3d.scene_dataset_config.json data/scene_datasets/mp3d/
   ```

5. **Check the layout and collect from one scan.** The loop prints any scan
   that is missing a file that the trajectory collector reads.

   ```bash
   ls data/scene_datasets/mp3d/*/*.glb | wc -l
   for dir in data/scene_datasets/mp3d/*/; do
     scan=$(basename "$dir")
     for ext in .glb .navmesh .house; do
       [ -f "$dir$scan$ext" ] || echo "missing $dir$scan$ext"
     done
   done
   bash run_wsl.sh collect_trajectories.py --data-dir data/scene_datasets/mp3d \
     --num-scans 1 --episodes-per-scan 5 --output outputs/tours_smoke
   ```

`data/` is ignored by Git, so the scans stay local. Leave the example in
`data/mp3d_example/`, where the demo and benchmark expect it. The scan
`17DRP5sb8fy` therefore appears in both folders.

### HM3D scans

HM3D (Habitat-Matterport 3D) contains 1,000 scans from the same Matterport
capture system. Access is self-service. Sign in to a free Matterport account
and accept the academic-use agreement. You are then sent to the
[HM3D download page](https://github.com/matterport/habitat-matterport-3dresearch).
Its links work only in a browser signed in to that account. The example
archives stored in that repository are the only part that downloads without
an account.

For the trajectory collector, you need the **habitat** format of a split:
compressed `.basis.glb` meshes with their navmeshes. You can skip the `glb`
archives, which hold the same meshes with uncompressed textures for other
tools, and the semantic archives, which this repository does not use.

| Split | Habitat archive | Size |
|---|---|---:|
| minival (10 scenes) | `hm3d-minival-habitat-v0.2.tar` | 390 MB |
| val | `hm3d-val-habitat-v0.2.tar` | 3.3 GB |
| train | `hm3d-train-habitat-v0.2.tar` | 27 GB |

The archive can be anywhere, whether you downloaded it yourself or received
a copy. From the repository root, extract it into a folder named after its
split. Under WSL, a file on the Windows desktop is at
`/mnt/c/Users/<name>/Desktop/`.

```bash
mkdir -p data/scene_datasets/hm3d/minival
tar -xf /path/to/hm3d-minival-habitat-v0.2.tar -C data/scene_datasets/hm3d/minival
```

The archive's top level holds one folder per scan, so this produces the
layout the collector expects:

```text
data/scene_datasets/hm3d/minival/
  00800-TEEsavR23oF/
    TEEsavR23oF.basis.glb
    TEEsavR23oF.basis.navmesh
  ...
```

Git ignores `data/` and `*.tar`, so neither the archive nor the extracted
scans can be committed by accident. The trajectories and episodes refer to
scans by folder name and replay against these exact navmeshes. Use the v0.2
habitat archive with Habitat-Sim 0.3.3, and run `--check` to confirm that a
shared trajectory dataset reproduces on your copy. Matterport's academic-use
terms govern the scans. Check them before passing an archive on; each person
can also download it with their own free account.

To download from the command line instead, create a Matterport API token at
`my.matterport.com/settings/account/devtools`. Habitat's downloader takes the
token ID and secret as the username and password. It fetches the habitat
archive, the dataset config, and the semantic files, and places them under
`data/scene_datasets/hm3d/`:

```bash
bash run_wsl.sh -m habitat_sim.utils.datasets_download \
  --username <token-id> --password <token-secret> \
  --uids hm3d_minival_v0.2 --data-path data/
```

Point `--data-dir` at the split folder. HM3D meshes are already y-up, and
Habitat finds each navmesh next to its mesh, so no dataset config is needed.
Habitat logs an `SSD Load Failure` error for each scene because the semantic
descriptor is not in the habitat archive. This is harmless here.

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

# The map_planner baseline's camera model, localization, planner, and odometry.
bash run_wsl.sh -m unittest -v test_map_planner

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
- Room-covering trajectories have been collected on the public MP3D example
  and the 10 HM3D minival scans only. Area tours follow whatever the navmesh
  connects, including long stairwells. One minival scan spans 23 m vertically
  through a switchback stairwell. Its flat half-landings pass the level-floor
  test, so they receive stops and endpoints.
- On these long trajectories, the local feature MPC rarely closes the remaining
  gap. Starts and goals lie 0.12–0.60 m off the trajectory, so the matching node
  is usually beside or behind the robot. Forward-only 15 cm steps and 15° turns
  with a 3-step horizon cannot reach such a target. Open-loop replay from an
  offset start also scrapes walls and drifts metres over hundreds of actions.
  The final method, `graph_mpc_pose`, addresses both. It estimates the target
  pose directly and corrects drift along the route.
- The predicted-view loss resolves offsets of about 0.15 m at best, and it is
  least accurate for targets 0.6 m or more behind the robot. There, moving
  along the view direction only changes scale. In 11 of `graph_mpc_pose`'s 15
  failures on the tuning episodes, the route ended more than 1.5 m from the goal.
  6 of those had started from a node more than 1 m from the true start (the
  start check accepted 5 of them). The other 5 started well and drifted off
  routes of 650–1,130 recorded actions.
- The graph in this demo is a directed chain. Traversal replays actions open-loop,
  then invokes local MPC. It does not yet test branching routes, online graph
  relocalization, or physical mobile-robot dynamics. Sensor and actuation noise
  are available through `--perturbations`, but the results above are nominal
  (noise-free). Under actuation noise, headings leave the 15° grid that
  `graph_mpc_pose`'s drift checks rely on.
- Local features are rebuilt from the current observation. Multi-view fusion
  and reliable handling of unseen space are not implemented.
- Local MPC can stop far from the goal. A low DINO loss is not a pose-success
  guarantee; use the independent pose metrics and visual comparisons.

## Source layout and Git policy

```text
configs/course_benchmark.json  Frozen validation and test episodes
benchmark.py            Matched evaluation and dataset verification
collect_trajectories.py Room- and area-covering trajectories and episode sampling across MP3D/HM3D scans
evaluate_trajectories.py Navigation methods on trajectory datasets: graph_mpc_pose (final), the closed-loop and alignment variants, and the map_planner baseline
relative_pose.py        Drive-to-pose controller used by graph_mpc_pose
map_planner.py          Classical baseline: map-based planner on a SLAM map built from the tour
configs/hm3d_minival_tours/ HM3D minival trajectories and episodes
configs/perturbation.json Sensor and actuation noise conditions for --perturbations
configs/long_route.json  Reproducible pilot episode
navigation.py           Frozen encoder, directed graph, feature renderer, MPC, Habitat backend
run_pipeline.py         Collection and matched navigation trials
visualize.py            Panels, videos, PCA, and media checks
visualize_results.py    Result tables and episode replay videos for evaluator runs
BENCHMARK_WORKFLOW.md   Collection, evaluation, perturbation, and visualization commands
verify_run.py           Recorded-action and held-out-image checks
download_real_scene.py  Official scene downloader with archive checksum
download_checkpoints.py Official DINO checkpoint prefetch and shape check
setup_wsl.sh            Portable environment setup
run_wsl.sh              Python wrapper for the isolated environment
environment.yml         Habitat/Python base dependencies
requirements.txt        Pinned Python dependencies
test_core.py            Lightweight correctness checks
test_map_planner.py     Checks for map_planner
```

`.gitignore` excludes `data/`, checkpoints/weights, `.cache/`, `.tools/`,
environments, `outputs/`, media, logs, and `local_notes/`. Local paper drafts
and previous results may be kept in `local_notes/`; they are not needed to run
the pipeline. Commit source, config, tests, and documentation only. Downloads
remain governed by their upstream licenses and dataset terms.

## Upstream sources

- [Matterport3D dataset and Terms of Use](https://github.com/niessner/Matterport)
- [HM3D download page](https://github.com/matterport/habitat-matterport-3dresearch)
- [Habitat-Sim Matterport3D download notes](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md)
- [DINOv2 source and pretrained models](https://github.com/facebookresearch/dinov2)
- [Habitat-Sim v0.3.3 installation instructions](https://github.com/facebookresearch/habitat-sim/tree/v0.3.3)
- [Habitat official example dataset registry](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/src_python/habitat_sim/utils/datasets_download.py)
- [PyTorch 2.7.1 installation matrix](https://pytorch.org/get-started/previous-versions/#v271)
