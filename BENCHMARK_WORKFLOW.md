# DINO-Nav benchmark workflow

Run commands from the repository root with `bash run_wsl.sh`. The scene assets
and frozen DINOv2 weights must be available to run trials or render clips.

## Collect trajectories

`collect_trajectories.py` supports both MP3D and HM3D. It records a clean
action tape and samples start/goal pairs for each scan. The output folder
contains a dataset index (`manifest.json`) and one JSON file per scan.
`evaluate_trajectories.py` takes that output and evaluates the collected
tours from either dataset.

```bash
hm3d=data/hm3d-minival-habitat-v0.2
mp3d=data/mp3d_example

# Collect a tour from one HM3D mini-val scan.
bash run_wsl.sh collect_trajectories.py --data-dir "$hm3d" \
  --scans 00806-tQ5s4ShP627 --output outputs/new_hm3d_tours

# Collect a tour from the bundled MP3D scan.
bash run_wsl.sh collect_trajectories.py --data-dir "$mp3d" \
  --dataset-config "$mp3d/mp3d.scene_dataset_config.json" \
  --scans 17DRP5sb8fy --output outputs/new_mp3d_tours
```

Use a fresh output directory for each collection. Omit `--scans` to collect
all scans under the selected data directory. The checked-in HM3D mini-val
tours in `configs/hm3d_minival_tours` are also ready to evaluate.

## Evaluate collected tours

```bash
tours=configs/hm3d_minival_tours

# Run paired nominal and perturbed trials. Drop --scans to include all scans.
bash run_wsl.sh evaluate_trajectories.py --dataset "$tours" --data-dir "$hm3d" \
  --scans 00806-tQ5s4ShP627 --perturbations --output outputs/hm3d_perturbed \
  --methods graph_mpc local_mpc graph_replay graph_rgb_mpc graph_closed_mpc graph_align_mpc \
  graph_mpc_pose

# Run only nominal trials. Omitting --perturbations also selects nominal mode.
bash run_wsl.sh evaluate_trajectories.py --dataset "$tours" --data-dir "$hm3d" \
  --nominal-only --output outputs/hm3d_nominal

```

For MP3D tours, point `--dataset` at the collected MP3D tour folder, set
`--data-dir "$mp3d"`, and use the MP3D scan ID if filtering by scan. Pass the
same `--dataset-config` used for collection if it is outside the data directory.

The evaluator builds one directed graph per scan. It reuses the clean
graph and goal image across controllers and conditions. Its default method is
`graph_mpc_pose`, the final method; use `--methods` to choose others and `--episodes-per-scan` for a
smoke run. The action budget is the recorded route length plus
`--local-budget` (250 by default). The evaluator writes one nominal JSON per
episode and one `perturbation-<name>.json`
per condition in each scan directory. Resume with the same settings and
output directory. Use a fresh output directory when changing settings.

## Perturbations

Add a named object to `configs/perturbation.json` or use `--perturbations FILE`
to select another suite. The settings can be combined in one object.

- RGB blur uses `rgb_model: "blur"`, `rgb_patch_radius_px` for patch size,
  `rgb_patch_mean` for the expected random patch count, and `rgb_noise_max`
  for blur strength. Gaussian sigma is strength divided by 10 in pixels.
- Depth noise uses `depth_edge_noise_m` for the maximum signed offset near
  depth discontinuities. Actuation bounds are `longitudinal_noise_m`,
  `lateral_noise_m`, and `turn_noise_deg`.
- Set `seed` for repeatability. Leave a modality's enabling parameter at zero
  to disable it. Reports predating `rgb_model` replay with the old color-offset
  model. New executions default to blur.

## Visualize results

```bash
# Generate tables, then open the local report to render selected videos.
bash run_wsl.sh visualize_results.py --run-dir outputs/hm3d_perturbed \
  --data-dir "$hm3d" --serve

# Generate static tables without opening Habitat or DINO.
bash run_wsl.sh visualize_results.py --run-dir outputs/hm3d_perturbed --no-videos
```

Open the localhost URL printed by `--serve`. A replay uses its saved commands,
poses, perturbation settings, and seed. Clips are saved beneath
`report/videos/`. Tour videos load the saved scan and draw its projected
navmesh. For MP3D results, pass the MP3D asset directory as `--data-dir`.

## Add a planner method

1. Give the method a stable ID and register it in the evaluator's method
   choices and dispatch. Retain DINO patch features in
   `build_graph()` if the new method uses graph-node feature maps.
2. Use the shared `run_trial()` or have the custom loop use
   `TrialObservations` for the initial view and every motion.
   Pass the condition's `Perturbation` through the dispatch. Keep survey and
   goal rendering clean. Use `clean_rgb` for final-image scoring and log every
   executed command in `action_trace`. Handle STOP as termination before
   stepping so replay advances the random streams in the same order.
3. Register the ID and display name in `visualize_results.METHODS` for tables,
   video labels, and the on-demand command. If the new method introduces a
   new action, implement execution, noisy execution, prediction (if needed),
   and replay for that action. Check one nominal and one perturbed episode,
   including the visualizer's final-pose check.
