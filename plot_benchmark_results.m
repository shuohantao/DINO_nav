%% Load Data
if ~exist('mat_file', 'var')
    [file, folder] = uigetfile('*.mat', 'Select benchmark results');
    if isequal(file, 0), return; end
    mat_file = fullfile(folder, file);
end
d = load(mat_file);

%% Plotting Configs
% Column 1 matches an ID or label. Column 2 overrides the displayed label.
% Leave column 2 blank to use the default label.

methods_to_plot = [
    "graph_closed_mpc"                      "Graph Closed MPC"        ;
    "Graph + pose-estimate following"       "Pose-Estimate Following" ;
    "Graph + pose-space MPC"                "Pose Space MPC"          ;
    "SLAM map + grid planner"               "SLaM"  
];

perturbations_to_plot = [
    "nominal"           "No Perturbations"     ;
    "actuation_only"    "Actuators Perturbed"  ;
    "sensors_combined"  "Camera Perturbed"     ;
    "all_combined"      "Both Perturbed"
];

metrics_to_plot = [
    "success"            "Success Rate (%)"     ;
    "final_position_m"   "Position Error (m)"   ;
    "final_heading_deg"  "Heading Error (deg)"  ;
    "travel_m"           "Total Distance (m)"   ;
    "local_plan_ms"      "Planning Time (ms)"   
];

% Use metric keys or display labels from results.mat. Replace with a subset as needed.
episode_error_metric = "final_position_m";  % Also: final_heading_deg
episode_number = 10;
action_bin_seconds = 1;
replay_actions_per_second = 6;
episode_line_width = 2.5;

[found_metrics, metric_idx] = ismember(metrics_to_plot(:,1), string(d.metric_keys));
[found_labels, label_idx] = ismember(metrics_to_plot(:,1), string(d.metric_labels));
metric_idx(~found_metrics) = label_idx(~found_metrics);
if any(~(found_metrics | found_labels))
    error('A configured plot metric was not found in this results file.');
end
[found_error, error_idx] = ismember(episode_error_metric, string(d.metric_keys));
if ~found_error || ~ismember(episode_error_metric, ["final_position_m", "final_heading_deg"])
    error('Select final_position_m or final_heading_deg for the episode error trace.');
end
metric_labels = plot_labels(metrics_to_plot(:, 2), d.metric_labels(metric_idx));
error_label = regexprep(d.metric_labels{error_idx}, '^Median ', '', 'ignorecase');
configured_error = find(metric_idx == error_idx & strlength(metrics_to_plot(:, 2)) > 0, 1);
if ~isempty(configured_error)
    error_label = metric_labels{configured_error};
end
validateattributes(action_bin_seconds, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
validateattributes(replay_actions_per_second, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
validateattributes(episode_number, {'numeric'}, {'scalar', 'integer', 'positive'});

[found_methods, method_idx] = ismember(methods_to_plot(:,1), string(d.method_labels));
[found_ids, id_idx] = ismember(methods_to_plot(:,1), string(d.method_ids));
method_idx(~found_methods) = id_idx(~found_methods);
found_methods = found_methods | found_ids;
[found_configs, config_idx] = ismember(perturbations_to_plot(:, 1), string(d.configurations));
method_idx = method_idx(found_methods);
config_idx = config_idx(found_configs);
if isempty(method_idx) || isempty(config_idx)
    error('No configured methods or perturbations match this results file.');
end
method_labels = plot_labels(methods_to_plot(found_methods, 2), d.method_labels(method_idx));
method_ids = d.method_ids(method_idx);
colors = .7 * d.method_colors(method_idx, :);
condition_ids = d.configurations(config_idx);
configs = plot_labels(perturbations_to_plot(found_configs, 2), strrep(condition_ids, '_', ' '));
n = numel(configs);

%% Load per-trial results
trials = cell(n, 1);
episode_ids = strings(0, 1);
for k = 1:numel(d.source_json)
    record = jsondecode(d.source_json{k});
    if isfield(record, 'combination') && isfield(record, 'episodes')
        i = find(strcmp(condition_ids, record.combination), 1);
        if ~isempty(i)
            for j = 1:numel(record.episodes)
                row = record.episodes(j);
                trials{i} = [trials{i}; {row.episode, row.methods}];
            end
        end
    elseif isfield(record, 'episode') && isfield(record, 'methods')
        episode_ids(end + 1, 1) = string(record.episode);
        i = find(strcmp(condition_ids, 'nominal'), 1);
        if ~isempty(i)
            trials{i} = [trials{i}; {record.episode, record.methods}];
        end
    end
end

%% General Graphs
figure('Name', 'Benchmark results - all scenes', 'Color', 'white', ...
    'Position', [100 100 1250 950]);
combined = tiledlayout(3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for metric = 1:numel(metric_idx)
    k = metric_idx(metric);
    label = metric_labels{metric};
    fig = figure('Name', [label ' - all scenes'], 'Color', 'white');
    if strcmp(d.metric_keys{k}, 'success')
        values = reshape(d.metric_values(k, config_idx, method_idx), n, m);
    else
        values = successful_medians(trials, method_ids, d.metric_keys{k});
    end
    success_metric = strcmp(d.metric_keys{k}, 'success');
    draw_summary(axes('Parent', fig), values, label, configs, method_labels, colors, success_metric);
    if metric <= 5
        draw_summary(nexttile(combined, metric), values, label, configs, method_labels, colors, success_metric);
    end
end
combined_episode_ax = nexttile(combined, 6);
title(combined_episode_ax, 'Both Perturbed');
both_idx = find(strcmp(condition_ids, 'all_combined'), 1);
if isempty(both_idx)
    title(combined_episode_ax, 'Both Perturbed (configuration unavailable)');
end

%% Binned action rate and error for a single episode
episode_ids = unique(episode_ids);
if numel(episode_ids) < episode_number
    warning('Episode %d is unavailable. The export contains %d nominal episodes.', ...
        episode_number, numel(episode_ids));
    return;
end
episode_id = episode_ids(episode_number);
trace_field = 'position_error_trace_m';
if episode_error_metric == "final_heading_deg"
    trace_field = 'heading_error_trace_deg';
end
have_trace = isfield(d, trace_field) && isfield(d, 'error_episode_id') ...
    && string(d.error_episode_id) == episode_id;
if ~have_trace
    warning('No error trace for %s. Re-export with --episode-errors %d and the scene data directory.', ...
        episode_id, episode_number);
end
plot_title = sprintf('Episode %d (%s) - action rate and error', episode_number, episode_id);
figure('Name', plot_title, 'Color', 'white');
cols = min(2, n);
tiles = tiledlayout(ceil(n/cols), cols);
for i = 1:n
    traces = {};
    if have_trace
        traces = d.(trace_field)(config_idx(i), method_idx);
    end
    draw_episode(nexttile(tiles), trials{i}, episode_id, configs{i}, method_ids, method_labels, ...
        colors, traces, error_label, action_bin_seconds, replay_actions_per_second, episode_line_width);
    if isequal(i, both_idx)
        draw_episode(combined_episode_ax, trials{i}, episode_id, configs{i}, method_ids, method_labels, ...
            colors, traces, error_label, action_bin_seconds, replay_actions_per_second, episode_line_width);
        xlabel(combined_episode_ax, 'Replay time (s)');
    end
end
title(tiles, plot_title, 'Interpreter', 'none');
xlabel(tiles, sprintf('Replay time (s) at %g actions/s', replay_actions_per_second));

function draw_summary(ax, values, label, configs, methods, colors, success_metric)
    n = numel(configs);
    if n == 1 && numel(methods) > 1
        values(2, :) = NaN;  % Keep one bar series per controller.
    end
    bars = bar(ax, 1:size(values, 1), values, 'grouped');
    for j = 1:numel(methods)
        bars(j).FaceColor = colors(j, :);
    end
    xlim(ax, [0.5 n+0.5]);
    xticks(ax, 1:n);
    xticklabels(ax, configs);
    set(ax, 'TickLabelInterpreter', 'none');
    xlabel(ax, 'Configuration');
    ylabel(ax, label);
    title(ax, [label ' - all scenes'], 'Interpreter', 'none');
    grid(ax, 'on');
    legend(ax, bars, methods, 'Location', 'northoutside', 'Interpreter', 'none');
    if success_metric
        ylim(ax, [0 105]);
        yticks(ax, 0:20:100);
    else
        limits = ylim(ax);
        ylim(ax, [-0.01 max(limits(2), eps)]);
    end
end

function draw_episode(ax, trials, episode_id, label, method_ids, method_labels, colors, ...
        traces, error_label, action_bin_seconds, replay_actions_per_second, episode_line_width)
    title(ax, label, 'Interpreter', 'none');
    if isempty(trials), return; end
    row = find(strcmp(trials(:, 1), episode_id), 1);
    if isempty(row), return; end
    results = trials{row, 2};
    plotted = false;
    for j = 1:numel(method_ids)
        if ~isfield(results, method_ids{j}), continue; end
        result = results.(method_ids{j});
        if ~is_success(result), continue; end
        plotted = true;
        duration = result.actions / replay_actions_per_second;
        edges = (0:max(1, ceil(duration / action_bin_seconds))) * action_bin_seconds;
        times = (0:result.actions - 1) / replay_actions_per_second;
        rates = histcounts(times, edges) / action_bin_seconds;
        yyaxis(ax, 'left');
        hold(ax, 'on');
        stairs(ax, edges, [rates rates(end)], 'Color', colors(j, :), ...
            'LineWidth', episode_line_width, ...
            'DisplayName', [method_labels{j} ' action rate']);
        if ~isempty(traces)
            errors = traces{j};
            if isempty(errors), continue; end
            yyaxis(ax, 'right');
            hold(ax, 'on');
            error_times = (0:numel(errors) - 1) / replay_actions_per_second;
            plot(ax, error_times, errors, '--', 'Color', colors(j, :), ...
                'LineWidth', episode_line_width, 'DisplayName', [method_labels{j} ' error']);
        end
    end
    yyaxis(ax, 'right');
    ylabel(ax, error_label);
    yyaxis(ax, 'left');
    ylabel(ax, 'Actions per second');
    grid(ax, 'on');
    if plotted
        legend(ax, 'Location', 'best', 'Interpreter', 'none');
    else
        title(ax, [label ' (no successful runs)'], 'Interpreter', 'none');
    end
end

function labels = plot_labels(overrides, defaults)
    labels = string(defaults(:));
    custom = strlength(overrides) > 0;
    labels(custom) = overrides(custom);
    labels = cellstr(labels);
end

function values = successful_medians(trials, methods, field)
    values = NaN(numel(trials), numel(methods));
    for i = 1:numel(trials)
        for j = 1:numel(methods)
            samples = {};
            for k = 1:size(trials{i}, 1)
                results = trials{i}{k, 2};
                if ~isfield(results, methods{j}), continue; end
                result = results.(methods{j});
                if is_success(result) && isfield(result, field)
                    measured = result.(field);
                    measured = measured(isfinite(measured));
                    if ~isempty(measured)
                        samples{end + 1, 1} = measured(:);
                    end
                end
            end
            if ~isempty(samples)
                values(i, j) = median(vertcat(samples{:}));
            end
        end
    end
end

function ok = is_success(result)
    ok = isfield(result, 'success') && isequal(result.success, true);
end
