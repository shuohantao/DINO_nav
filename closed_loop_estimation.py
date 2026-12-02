"""Closed-loop route following, the fifth benchmark method.

Run with:  benchmark.py --methods closed_loop   or   evaluate_trajectories.py --methods closed_loop
Afterwards: closed_loop_report.py <output folder> scores its pose estimates against the true poses.

The robot starts off the survey, so replaying the recorded actions carries its start error along the
whole route. This method works out where the robot is relative to the survey from every view, and
steers back onto the route. It is built in four pieces:

  Piece 1  geometry     poses and how they combine
  Piece 2  measurement  how well a guessed robot pose explains what it sees
  Piece 3  estimator    combine the evidence from several views
  Piece 4  controller   steer toward a point ahead on the route

Checks for the pieces: bash run_wsl.sh -m unittest -v test_closed_loop

ClosedLoopFollower at the bottom puts the pieces together. The route's recorded actions are no longer
replayed. They are only used to work out where the route's nodes are. At the end of the route the
feature MPC of graph_mpc takes over on the goal image and decides when to stop.

benchmark.py calls act() once per step with the current view's DINO patches (16 x 16 x 384), its CLS
descriptor (384) and metric depth (224 x 224). act() returns one of 'forward', 'left', 'right', 'stop'
plus an info dict. Like every method in the benchmark it never sees a pose, the navmesh or the
simulator. Keep info JSON-safe (str, int, float, bool, lists, dicts): benchmark.py saves it.

Numbers marked "real images" were measured on the ten validation episodes of the course benchmark, on
views saved by dump_views.py. They are not from the toy room of the tests.
"""
import numpy as np

from navigation import STEP, TURN, LocalMap, Planner, feature_loss

# ===== Piece 1: geometry ==============================================================================
# A pose is [x, z, yaw]: x metres to the right, z metres forward, yaw in radians, positive when turned
# to the right. This is the convention of navigation.motion and of LocalMap.render.
# A pose is always measured from somewhere. "Pose b in the frame of pose a" means: stand at a, facing
# the way a faces, and measure b from there.
#
# Standing at a pose with yaw t, the two directions written in (x, z) are
#     forward = ( sin t, cos t)        right = (cos t, -sin t)
# The minus sign is there because yaw is positive to the RIGHT: turning right swings the right hand
# toward the back of the map.

ACTION_STEP = {'forward': np.array([0., STEP, 0.]),   # each action as a pose in the robot's own frame
               'left': np.array([0., 0., -TURN]),
               'right': np.array([0., 0., TURN])}
ACTION_UNDO = {'forward': np.array([0., -STEP, 0.]),  # the pose that takes each action back
               'left': np.array([0., 0., TURN]),
               'right': np.array([0., 0., -TURN])}


def compose(a, b):
    """Pose b is given in the frame of pose a. Return b on the map that a is given in.

    "I am at a. From here, the thing is at b. Where is it on the map?"
    Example: a = [1, 2, 90 deg], b = [0, 0.15, 0] (one forward step) gives [1.15, 2, 90 deg].
    """
    c, s = np.cos(a[2]), np.sin(a[2])
    x = a[0] + b[0] * c + b[1] * s      # start at a, go b[0] to its right and b[1] ahead
    z = a[1] - b[0] * s + b[1] * c
    return np.array([x, z, a[2] + b[2]])


def inverse(a):
    """Seen from pose a: where is the origin that a was measured from, and which way does it face?

    It is the pose that undoes a: compose(a, inverse(a)) is [0, 0, 0].
    Example: a = [1, 2, 90 deg] gives [2, -1, -90 deg]: the origin is 2 m to the right and 1 m behind.
    """
    c, s = np.cos(a[2]), np.sin(a[2])
    x = -(a[0] * c - a[1] * s)          # how far to the robot's right the origin is
    z = -(a[0] * s + a[1] * c)          # how far ahead of the robot the origin is
    return np.array([x, z, -a[2]])


def relative(a, b):
    """Poses a and b are on the same map. Return b as seen from a.

    Example: a = [1, 2, 90 deg] and b = [1.5, 1.7, 90 deg] give [0.3, 0.5, 0]: b is 0.3 m to the
    right of a and 0.5 m ahead of it, facing the same way.
    """
    return compose(inverse(a), b)       # stand at a, then place b from there


def dead_reckon(actions, start=(0., 0., 0.)):
    """Poses after each action, beginning at start: an array of shape (len(actions) + 1, 3).

    Applied to a survey's action tape, this gives every node's pose on the survey map. Node 0 is the
    map's origin and node k is the pose after k actions.
    """
    poses = [np.array(start, dtype=float)]
    for action in actions:
        poses.append(compose(poses[-1], ACTION_STEP[action]))
    return np.array(poses)


# ===== Piece 2: measurement ===========================================================================
# The robot's current view is a LocalMap: its 16 x 16 patch features lifted to 3D points with the depth.
# LocalMap.render(pose) predicts the patch grid a camera at `pose` (in the robot's own frame) would get,
# plus a mask of the patches that received any information. feature_loss compares that prediction with
# a stored grid:
#     cost = average of (1 - cosine similarity) over the covered patches
#     cost = 10 if less than 35% of the picture is covered: the two views cannot be compared
# Nothing here is probability yet. It is geometry and one number that says how well a guess fits.
#
# The planner calls feature_loss with a coverage weight of 0.4, which adds 0.4 x (share of the picture
# not covered). The estimator sets that weight to 0. The extra term rewards guesses that make the two
# views overlap more, which pulls the estimated position toward the node. Real images: in 52 single
# looks taken facing within 15 degrees of a node, the best guess had the right heading 51 times without
# that term and 48 times with it.

CANNOT_COMPARE = 10.0       # what feature_loss returns when less than 35% of the picture is covered


def alignment_cost(local, target, xi):
    """The cost of one guess, "the target view was taken from pose xi". Lower is better.

    local: the robot's current view, a LocalMap.
    target: the stored patch grid we want to explain, shape (16, 16, D).
    xi: the guessed pose of the target's camera, [x, z, yaw] in the robot's own frame.
    """
    predicted, mask = local.render(np.asarray(xi, dtype=float))
    return feature_loss(predicted, target, mask, coverage_weight=0.0)


def expected_view_pose(robot_guess, node_pose):
    """Both poses are on the survey map. If the robot really is at robot_guess, this is where the
    node's camera sits as seen from the robot: the pose to hand to the renderer.

    Example: robot_guess = [0.3, 0.1, 0] and node_pose = [0, 0.6, 0] give [-0.3, 0.5, 0]: the node is
    0.5 m ahead of the robot and 0.3 m to its left.
    """
    return relative(robot_guess, node_pose)


def guess_cost(view, robot_guess, node_pose, node_patches):
    """How badly does "the robot is at robot_guess" explain what the robot sees? Lower is better.

    view: the robot's current view, a LocalMap.
    robot_guess: a guess for the robot's pose on the survey map.
    node_pose: one node's pose on the survey map.  node_patches: the patch grid stored at that node.
    """
    xi = expected_view_pose(robot_guess, node_pose)
    return alignment_cost(view, node_patches, xi)


def candidate_grid(center, sideways, forward, turns):
    """Every combination of the offsets, each one applied to center: an array of shape (N, 3).

    center: a pose on the map, the middle of the search (for example the retrieved node's pose).
    sideways, forward: offsets in metres, measured from center's own point of view.
    turns: offsets in radians.
    The count is len(sideways) * len(forward) * len(turns), so it grows fast: 13 * 13 * 9 = 1521.
    """
    return np.array([compose(center, [dx, dz, dyaw]) for dx in sideways for dz in forward for dyaw in turns])


def search(view, node_pose, node_patches, candidates):
    """Score every candidate guess. Return (the best guess, the costs in the order of the candidates)."""
    candidates = np.asarray(candidates, dtype=float)
    costs = np.array([guess_cost(view, guess, node_pose, node_patches) for guess in candidates])
    return candidates[int(np.argmin(costs))], costs


# ===== Piece 3: estimator =============================================================================
# The robot does not know where it started, so it keeps a belief: one number for every guessed start pose.
# Each look gives every guess a cost (Piece 2), and Bayes' rule turns the costs into the belief:
#     probability of a guess  is proportional to  exp(-(evidence of look 1 + evidence of look 2 + ...) / tau)
# tau is the temperature: how much one unit of cost lowers the belief. The belief is stored as logs, so
# that each new look is one subtraction.
#
# What one look can tell, on real images: 8,882 pairs of a robot view and a survey node with both true
# poses known, from the ten validation episodes. Medians of the cost:
#
#                                           at the      and how much it rises for a guess that is off by
#   node, as seen from the robot           true pose    15 degrees    0.2 m sideways    0.2 m along
#   same heading, within 0.15 m               0.22        +0.26           +0.12            +0.06
#   same heading, 0.35 to 0.65 m ahead        0.29        +0.21           +0.06            +0.02
#   same heading, 1.05 to 1.6 m ahead         0.39        +0.17           +0.03            +0.00
#   same heading, 0.35 to 0.65 m BEHIND       0.34        +0.13           +0.03            -0.01
#   turned 30 degrees, within 0.5 m           0.36        +0.13           +0.05            +0.01
#   turned 45 degrees, within 0.5 m           0.40        +0.12           +0.04            +0.01
#
# So a look is sharp when the node is close, faces the way the robot faces, and is not behind it. With a
# node far ahead the cost does not change along the route (+0.00), so the look cannot say how far along
# the robot is. With a node behind, the cost keeps falling as the guess moves back (-0.01), and the best
# guess ends up 0.15 m behind the truth on average. Three rules follow.
#
#   1. Every guess is compared with its own node: the one near it that faces the way the guess faces.
#   2. A look counts only if some guess fits well. In 90 single looks, the lowest cost was at most 0.34
#      in 56. In 55 of those the best guess had exactly the right heading, and in the other one it was
#      15 degrees off. In the 34 looks above 0.34 the heading was right 10 times. Such a look says
#      nothing, and is left out.
#   3. No guess can do worse than "nothing to compare" (0.40). A guess with no node to be compared with
#      gets that cost too, so a look only says how much better than nothing each guess fits.

def to_probabilities(costs, tau):
    """Turn an array of costs into probabilities that add up to 1 (a softmax of -cost / tau)."""
    costs = np.asarray(costs, dtype=float)
    weights = np.exp(-(costs - costs.min()) / tau)    # the best guess gets weight 1, so the sum is never 0
    return weights / np.sum(weights)


def update_log_belief(log_belief, costs, tau):
    """Update the belief with one more view. Returns a new array, one log per guess."""
    # log(p x exp(-cost / tau)) = log(p) - cost / tau, so the product becomes a subtraction.
    return log_belief - costs / tau


def belief_probabilities(log_belief):
    """Turn a log_belief into probabilities that add up to 1."""
    # to_probabilities expects costs (low is good) and divides by tau. A log_belief has the opposite
    # sign (high is good) and already has tau inside it, so hand over -log_belief and tau = 1.
    return to_probabilities(-log_belief, 1.0)


def turn_between(a, b):
    """The smallest turn that takes heading a to heading b, in radians, between -pi and pi."""
    return (b - a + np.pi) % (2 * np.pi) - np.pi


def arclength(poses):
    """How far along the route each node is, in metres. Turning on the spot adds nothing."""
    poses = np.asarray(poses, dtype=float)
    steps = np.hypot(np.diff(poses[:, 0]), np.diff(poses[:, 1]))
    return np.concatenate([[0.0], np.cumsum(steps)])


def progress(poses, along, pose, previous=0, window=0.6):
    """The route node the robot has reached: the nearest one, searched from node `previous` up to `window` metres further along."""
    poses = np.asarray(poses, dtype=float)
    reachable = np.flatnonzero((np.arange(len(along)) >= previous) & (along <= along[previous] + window + 1e-9))
    gaps = np.hypot(poses[reachable, 0] - pose[0], poses[reachable, 1] - pose[1])
    return int(reachable[np.argmin(gaps)])


def comparison_nodes(guesses, poses, reach=1.0, behind=0.5, max_turn=np.radians(37.5), ahead=0.3):
    """For every guessed robot pose, the node its view is compared with: an index into poses, or -1 for none.

    guesses: robot poses on the map, shape (G, 3).  poses: node poses on the same map, shape (N, 3).
    A node can be used if, seen from the guess, it is within `reach` metres, at most `behind` metres behind,
    and faces within max_turn of the way the guess faces. Of those, take the node that faces most nearly the
    same way. Among equals, take the one closest to the point `ahead` metres in front of the guess, counting
    a node behind as further away than it is.
    """
    guesses, poses = np.asarray(guesses, dtype=float)[:, None, :], np.asarray(poses, dtype=float)[None, :, :]
    dx, dz = poses[..., 0] - guesses[..., 0], poses[..., 1] - guesses[..., 1]
    c, s = np.cos(guesses[..., 2]), np.sin(guesses[..., 2])
    to_right, in_front = dx * c - dz * s, dx * s + dz * c                 # each node as seen from each guess
    turn = np.abs(turn_between(guesses[..., 2], poses[..., 2]))
    usable = (turn <= max_turn + 1e-9) & (np.hypot(to_right, in_front) <= reach) & (in_front >= -behind)
    gap = np.hypot(to_right, in_front - ahead) + 0.5 * np.maximum(-in_front, 0)
    score = np.where(usable, 10 * np.round(turn / TURN) + gap, np.inf)   # the heading first, then the place
    best = np.argmin(score, axis=1)
    return np.where(np.isfinite(score[np.arange(len(best)), best]), best, -1)


class Belief:
    """What the robot believes about where it started, and what that says about where it is now.

    candidates  the guessed start poses, in the map. They never change.
    log_belief  one number per guess: the log of its probability, up to a constant shared by all.
    moved       the robot's pose now, measured from where it started (dead reckoning of its own actions).
    nothing     the cost of "nothing to compare". No guess is counted as worse than this.
    useful      a look counts only if its best cost is at most this.
    memory      at every look the old log_belief is multiplied by this (1 = never forget). The looks are
                not independent: from one spot they share the same errors, and a step that slides along
                a wall is shorter than the belief assumes. Letting old looks fade keeps a mistake from
                being held for good. While nothing fits, the belief flattens, so more guesses are tried.
    keep        guesses whose log_belief is more than this below the best are not scored (saves time).

    Call move(action) after every action and see(view, poses, patches) after every look.
    The motion is taken as exact: every action is assumed to have done what it says.
    """

    def __init__(self, candidates, tau, nothing=0.40, useful=0.34, memory=1.0, keep=np.inf):
        self.candidates = np.asarray(candidates, dtype=float)
        self.tau, self.nothing, self.useful, self.memory, self.keep = tau, nothing, useful, memory, keep
        self.log_belief = np.zeros(len(self.candidates))          # before any look, every guess is equally likely
        self.moved = np.zeros(3)
        self.looks = 0                                            # how many looks have counted so far
        self.best_cost = None                                     # the lowest cost of the last look
        self.confirmed = False                                    # did the last look count?
        self.nodes = np.full(len(self.candidates), -1)            # the node each guess was compared with, last look

    def move(self, action):
        """The robot has just done `action` ('forward', 'left' or 'right')."""
        # One pass of the loop inside dead_reckon: the pose so far, then the step of this action.
        self.moved = compose(self.moved, ACTION_STEP[action])

    def poses_now(self, which=slice(None)):
        """Where each start guess puts the robot NOW: an array with one pose per guess."""
        start = self.candidates[which]                            # compose(guess, moved) for all guesses at once
        c, s = np.cos(start[:, 2]), np.sin(start[:, 2])
        return np.stack([start[:, 0] + self.moved[0] * c + self.moved[1] * s,
                         start[:, 1] - self.moved[0] * s + self.moved[1] * c,
                         start[:, 2] + self.moved[2]], axis=1)

    def see(self, view, poses, patches, among=None):
        """The robot looks (view is a LocalMap). Every guess is compared with its own node. Returns the costs.

        poses: the nodes' poses on the map.  patches: patches[n] is node n's patch grid.
        among: the node indices that may be used (default: all of them).
        The costs have one entry per guess: nan for a guess that was not scored, `nothing` for one with no
        node to be compared with, CANNOT_COMPARE for one whose view does not overlap its node's.
        """
        poses = np.asarray(poses, dtype=float)
        among = np.arange(len(poses)) if among is None else np.asarray(among)
        scored = np.flatnonzero(self.log_belief >= self.log_belief.max() - self.keep)
        now = self.poses_now(scored)
        chosen = comparison_nodes(now, poses[among])
        costs = np.full(len(self.candidates), np.nan)
        self.nodes = np.full(len(self.candidates), -1)
        for i, guess, n in zip(scored, now, chosen):
            if n < 0:
                costs[i] = self.nothing
            else:
                node = int(among[n])
                costs[i] = guess_cost(view, guess, poses[node], patches[node])
                self.nodes[i] = node
        worth = np.minimum(costs[scored], self.nothing)           # no guess does worse than "nothing to compare"
        self.best_cost = float(worth.min())
        self.confirmed = self.best_cost <= self.useful
        self.log_belief = self.memory * self.log_belief           # older looks fade a little at every look
        if self.confirmed:                                        # otherwise nothing fits: the look says nothing
            self.log_belief[scored] = update_log_belief(self.log_belief[scored], worth - self.best_cost, self.tau)
            self.looks += 1
        return costs

    def probabilities(self):
        return belief_probabilities(self.log_belief)

    def start_estimate(self):
        """The most likely start pose."""
        return self.candidates[int(np.argmax(self.log_belief))]

    def pose_estimate(self):
        """The most likely pose of the robot NOW, in the map: the most likely start, then what it did since."""
        return compose(self.start_estimate(), self.moved)

    def reference(self):
        """The node the most likely guess was compared with in the last look, or -1."""
        return int(self.nodes[int(np.argmax(self.log_belief))])


# ===== Piece 4: controller ============================================================================
# The estimator says where the robot is. The controller turns that into an action. It aims at a point a
# fixed distance further along the route (the lookahead) and asks one question: how far would the robot
# have to turn to face that point? That angle is the bearing. One turn changes it by 15 degrees, so a
# turn helps exactly when the bearing is more than 7.5 degrees off. Otherwise the robot steps forward.
#
# On a straight stretch this brings the robot within  lookahead x tan(7.5 degrees)  of the route, plus the
# error of the estimate: 8 cm for a lookahead of 0.6 m. Outside that band the robot points at least
# 15 degrees toward the route, so every forward step brings it at least 0.15 x sin(15 degrees) = 3.9 cm closer.

def final_direction(poses, along):
    """The direction of the last move on the route, as (x, z). None if the route never moves."""
    moves = np.flatnonzero(np.diff(along) > 1e-9)
    if len(moves) == 0:
        return None
    step = poses[moves[-1] + 1, :2] - poses[moves[-1], :2]
    return step / np.hypot(step[0], step[1])


def lookahead_point(poses, along, at, lookahead):
    """The point `lookahead` metres further along the route than node `at`, as (x, z).

    Past the last node the route is continued straight on, so the robot arrives travelling along the route.
    """
    wanted = along[at] + lookahead
    if wanted <= along[-1] + 1e-9:
        return poses[int(np.searchsorted(along, wanted - 1e-9)), :2]
    return poses[-1, :2] + (wanted - along[-1]) * final_direction(poses, along)


def bearing(pose, point):
    """How far the robot would have to turn to face `point`: radians, positive to the right."""
    seen = relative(pose, [point[0], point[1], 0.0])          # the point as seen from the robot
    return float(np.arctan2(seen[0], seen[1]))                 # seen[0] metres to its right, seen[1] metres ahead


def steer(bearing_error, last_turn=None):
    """Turn if a turn brings the robot closer to facing its target. Otherwise step forward.

    A turn that would undo the last turn needs twice the error (15 degrees, not 7.5). Without this,
    an estimate that wobbles by a few centimetres makes the robot turn left and right on the spot.
    """
    right = TURN if last_turn == 'left' else TURN / 2
    left = TURN if last_turn == 'right' else TURN / 2
    if bearing_error > right + 1e-9:
        return 'right'
    if bearing_error < -left - 1e-9:
        return 'left'
    return 'forward'


def reached_the_end(poses, along, pose, at, lookahead, radius=0.15):
    """Has the robot arrived at the last node? Only asked once its lookahead point is past the end of the route."""
    if along[at] + lookahead <= along[-1] + 1e-9:
        return False
    gap = np.asarray(pose[:2], dtype=float) - poses[-1, :2]
    # Arrived when it is within `radius` of the last node, or level with it along the route's last move.
    return bool(np.hypot(gap[0], gap[1]) <= radius or gap @ final_direction(poses, along) >= 0)


# ===== The method as benchmark.py runs it =============================================================

def edge_actions(graph, a, b):
    """Recorded actions on the survey edge a -> b (one action per edge on a survey chain)."""
    for node, actions in graph.edges[a]:
        if node == b:
            return list(actions)
    raise ValueError(f'No survey edge {a} -> {b}')


def survey_around(graph, route_nodes, first_pose, last_pose, before=10, after=6):
    """The survey nodes just before the route's first node and just after its last, with their poses on the route's map.

    The route begins at the node retrieval picked, but the survey also passed through here before that node,
    often facing other ways. Those views are worth comparing with: the robot may face the way one of them does.
    Returns (ids before, nearest first; their poses; ids after, nearest first; their poses).
    """
    came_from = {b: (a, list(actions)) for a, edges in graph.edges.items() for b, actions in edges}
    ids_before, poses_before, node, pose = [], [], route_nodes[0], np.asarray(first_pose, dtype=float)
    while len(ids_before) < before and node in came_from and came_from[node][0] not in route_nodes:
        node, actions = came_from[node]
        for action in reversed(actions):                   # walk the survey backward: undo its actions, last one first
            pose = compose(pose, ACTION_UNDO[action])
        ids_before.append(node)
        poses_before.append(pose)
    ids_after, poses_after, node, pose = [], [], route_nodes[-1], np.asarray(last_pose, dtype=float)
    while len(ids_after) < after and graph.edges[node] and graph.edges[node][0][0] not in route_nodes:
        node, actions = graph.edges[node][0]
        for action in actions:
            pose = compose(pose, ACTION_STEP[action])
        ids_after.append(node)
        poses_after.append(pose)
    return ids_before, poses_before, ids_after, poses_after


class NodeViews:
    """The patch grids stored at the survey nodes, as float32. A grid is converted when it is first needed."""

    def __init__(self, graph, nodes):
        self.graph, self.nodes, self.ready = graph, nodes, {}

    def __getitem__(self, index):
        if index not in self.ready:
            if len(self.ready) >= 256:
                self.ready.clear()                         # long tours: do not hold every grid at once
            self.ready[index] = np.asarray(self.graph.nodes[self.nodes[index]][0], dtype=np.float32)
        return self.ready[index]


class ClosedLoopFollower:
    """Estimate where the robot is (Piece 3), steer it along the route (Piece 4), then finish on the goal image.

    look    at the start: turn on the spot until a look fits well, so that the pose is known before the first step
    follow  every step: look, update the belief, aim at the lookahead point
    align   at the end of the route: turn to face the way the last node faces
    goal    the feature MPC of graph_mpc takes over and decides when to stop
    """
    TAU = 0.02                                         # temperature of the belief. Real images: with 0.02 the 80% most
    #                                                    likely guesses of one look held the true start in 96% of the
    #                                                    looks that counted.
    NOTHING = 0.40                                     # the cost of "nothing to compare" (real images)
    USEFUL = 0.34                                      # a look counts only if its best cost is at most this (real images)
    MEMORY = 0.8                                       # older looks fade by this factor with every new look
    KEEP = 12.0                                        # guesses this far behind the best are not scored
    LOOKAHEAD = 0.6                                    # the controller aims this far along the route, in metres
    PATIENCE = 20                                      # stop following after this many actions without progress
    LOOK_AROUND = 12                                   # at the start, turn at most this often before going on regardless
    NEARBY = 2.5                                       # nodes within this many metres along the route may be compared with
    RECORD = 6                                         # the trace keeps every guess's cost for this many looks
    OFFSETS = np.round(np.arange(-0.9, 0.901, 0.15), 2)  # the start guesses: this far around the route's first node
    TURNS = np.radians([-60, -45, -30, -15, 0, 15, 30, 45, 60])   # and turned by this much

    def __init__(self, graph, route_nodes, goal_features, horizon):
        self.route_nodes = list(route_nodes)           # retrieved start node, ..., retrieved goal node
        segments = [edge_actions(graph, a, b) for a, b in zip(self.route_nodes, self.route_nodes[1:])]
        # The route's own map: its first node is the origin, and the recorded actions give every other node's pose.
        steps = dead_reckon([action for segment in segments for action in segment])
        self.poses = steps[np.cumsum([0] + [len(segment) for segment in segments], dtype=int)]
        self.along = arclength(self.poses)
        # The nodes a view may be compared with: the route's, and the survey's nodes just before and after it.
        ids_before, poses_before, ids_after, poses_after = survey_around(graph, self.route_nodes, self.poses[0], self.poses[-1])
        self.first = len(ids_before)                   # where the route's first node sits in the lists below
        self.map_poses = np.array(poses_before[::-1] + list(self.poses) + poses_after)
        self.map_along = arclength(self.map_poses) - arclength(self.map_poses)[self.first]
        self.views = NodeViews(graph, ids_before[::-1] + self.route_nodes + ids_after)
        self.goal_features = goal_features
        self.planner = Planner(horizon)
        self.belief = Belief(candidate_grid(self.poses[0], self.OFFSETS, self.OFFSETS, self.TURNS),
                             self.TAU, self.NOTHING, self.USEFUL, self.MEMORY, self.KEEP)
        self.at = 0                                    # the route node the robot has reached
        self.stalled = 0                               # actions since it last made progress along the route
        self.last_turn = None                          # 'left' or 'right': the last turn the controller made
        self.mode = 'follow' if self.along[-1] > 0 else 'goal'   # a route that never moves has nothing to follow
        self.localised = False                         # has a look fitted well yet?
        self.plan = None                               # the turns still to make while looking around
        self.turned = 0                                # turns made while looking around
        self.seen = set()                              # where it has already looked from
        self.recorded = 0
        self.trace = []

    def act(self, patches, descriptor, depth):
        view = LocalMap(depth, patches)
        action, info = (None, {}) if self.mode == 'goal' else self._follow(view)
        if action is None:                             # the feature MPC on the goal image, as in graph_mpc
            action, plan = self.planner.plan(view, self.goal_features)
            info = dict(info, **plan, mode='goal_mpc')
        self.trace.append(info)
        return action, info

    def record(self):
        """The trace in a compact, JSON-safe form for the benchmark's reports.

        steps  one line per decision until the goal MPC takes over: what it was doing, the route node it had reached,
               the node its best guess was compared with (counted from the route's first node, so a node before the
               route is negative; - for none), how many guesses it scored, its estimated pose on the route's map
               (metres to the right of the first node, metres ahead of it, heading in degrees), and the lowest cost of
               the look (- if it did not look)
        costs  for the first RECORD looks, every start guess's cost in the order of the grid (- = not scored)
        """
        steps, costs = [], []
        for info in self.trace:
            if 'pose' not in info:
                break                                  # the goal MPC is in charge from here on
            x, z, yaw = info['pose']
            flags = ''.join(' ' + flag for flag in ('confirmed', 'blocked', 'gave_up') if info.get(flag))
            steps.append(f"{info['mode']} {info['at']} {'-' if info['node'] is None else info['node']} "
                         f"{info['scored']} {x:.3f} {z:.3f} {np.degrees(yaw):.1f} "
                         f"{'-' if info['best'] is None else format(info['best'], '.3f')}{flags}")
            if 'costs' in info:
                costs.append(' '.join('-' if cost is None else f'{cost:.4f}' for cost in info['costs']))
        columns = 'mode at node scored x_m z_m heading_deg best_cost [confirmed] [blocked] [gave_up]'
        return {'columns': columns, 'steps': steps, 'costs': costs}

    def _look(self, view):
        """Compare the view with the survey, unless the robot has already looked from exactly here. Returns the costs."""
        moved = self.belief.moved
        here = (round(float(moved[0]), 3), round(float(moved[1]), 3), int(round(float(np.degrees(moved[2])))) % 360)
        if here in self.seen:
            return None                                # the same view again would be counted as new evidence
        self.seen.add(here)
        nearby = np.flatnonzero(np.abs(self.map_along - self.along[self.at]) <= self.NEARBY)
        return self.belief.see(view, self.map_poses, self.views, among=nearby)

    def _look_around(self, pose):
        """The next turn while no look has fitted yet: one turn to one side, three to the other, five back, and so on."""
        if self.plan is None:
            wanted = steer(bearing(pose, lookahead_point(self.poses, self.along, self.at, self.LOOKAHEAD)))
            side = wanted if wanted != 'forward' else 'right'      # begin on the side the route seems to be
            self.plan, count = [], 1
            while len(self.plan) < self.LOOK_AROUND:               # 12 turns: up to 45 degrees one way, 30 the other, and back
                self.plan += [side] * count
                side, count = ('left' if side == 'right' else 'right'), count + 2
        return self.plan.pop(0)

    def _follow(self, view):
        """One step of following the route. Returns (None, info) when the goal MPC should take over."""
        belief, poses, along = self.belief, self.poses, self.along
        # ESTIMATE. Until a look has counted, the robot assumes it started on the route's first node.
        costs = self._look(view)
        confirmed = costs is not None and belief.confirmed
        pose = belief.pose_estimate() if belief.looks else compose(poses[0], belief.moved)
        before = self.at
        self.at = progress(poses, along, pose, self.at)
        self.stalled = 0 if self.at > before else self.stalled + 1
        node = belief.reference() if confirmed else -1
        info = {'mode': self.mode, 'at': self.at, 'node': node - self.first if node >= 0 else None,
                'scored': 0 if costs is None else int(np.sum(np.isfinite(costs))),
                'pose': [round(float(value), 3) for value in pose],
                'best': None if costs is None else round(belief.best_cost, 3)}
        if confirmed:
            info['confirmed'] = True
        if costs is not None and self.recorded < self.RECORD:
            # The first looks in full, one cost per start guess in the order of the grid (None = not scored),
            # so that the measurement can be checked against the true pose afterwards.
            self.recorded += 1
            info['costs'] = [round(float(cost), 4) if np.isfinite(cost) else None for cost in costs]
        # LOOK AROUND. No step forward before some look has fitted well.
        if not self.localised:
            if confirmed or self.turned >= self.LOOK_AROUND:
                self.localised = True
            else:
                action = self._look_around(pose)
                self.turned += 1
                self.stalled = 0                       # looking around is not being stuck
                belief.move(action)
                return action, dict(info, mode='look')
        # STEER.
        if self.mode == 'follow' and reached_the_end(poses, along, pose, self.at, self.LOOKAHEAD):
            self.mode = info['mode'] = 'align'
        if self.mode == 'follow' and self.stalled >= self.PATIENCE:
            self.mode = 'goal'                         # stuck: let the goal MPC try from here
            return None, dict(info, gave_up=True)
        if self.mode == 'follow':
            error = bearing(pose, lookahead_point(poses, along, self.at, self.LOOKAHEAD))
            action = steer(error, self.last_turn)
            if action == 'forward' and view.collision(ACTION_STEP['forward']):
                # The depth says something is within 0.25 m of the next position. The step is taken anyway, and the
                # flag is only kept for the report. Real images: it fired before 74 of the 438 forward steps of the
                # validation surveys, and at one start it fired for every heading the route could be followed in.
                info['blocked'] = True
            if action != 'forward':
                self.last_turn = action
        else:                                          # align: face the way the last node faces
            error = float(turn_between(pose[2], poses[-1][2]))
            action = steer(error)
            if action == 'forward':                    # aligned
                self.mode = 'goal'
                return None, info
        info['bearing_deg'] = round(float(np.degrees(error)), 1)
        belief.move(action)                            # PREDICT: the robot is about to do this action
        return action, info
