"""Closed-loop route following, the fifth benchmark method. Run with: benchmark.py --methods closed_loop

The robot starts off the survey, so replaying the recorded actions carries its start error along the
whole route. This method works out where the robot is relative to the survey from every view, and
steers back onto the route. It is built in four pieces:

  Piece 1  geometry     poses and how they combine                          (done, below)
  Piece 2  measurement  how well a guessed robot pose explains what it sees (done, below)
  Piece 3  estimator    combine the evidence from several views             (next)
  Piece 4  controller   steer toward a point ahead on the route

Checks for the finished pieces: bash run_wsl.sh -m unittest -v test_closed_loop

Until Pieces 3 and 4 are wired into ClosedLoopFollower.act, act() reproduces graph_mpc exactly: replay
the route's recorded actions, then run the feature MPC on the goal image.

benchmark.py calls act() once per step with the current view's DINO patches (16 x 16 x 384), its CLS
descriptor (384) and metric depth (224 x 224). act() returns one of 'forward', 'left', 'right', 'stop'
plus an info dict. Like every method in the benchmark it never sees a pose, the navmesh or the
simulator. Keep info JSON-safe (str, int, float, bool, lists, dicts): benchmark.py saves it.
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
# plus a mask of the patches that received any information. feature_loss compares a prediction with a
# stored grid:
#     loss = average of (1 - cosine similarity) over the covered patches + 0.4 * (share not covered)
#     loss = 10 if less than 35% of the picture is covered
# Nothing here is probability yet. It is geometry and one number that says how well a guess fits.


def alignment_cost(local, target, xi):
    """The cost of one guess, "the target view was taken from pose xi". Lower is better.

    local: the robot's current view, a LocalMap.
    target: the stored patch grid we want to explain, shape (16, 16, D).
    xi: the guessed pose of the target's camera, [x, z, yaw] in the robot's own frame.
    """
    predicted, mask = local.render(np.asarray(xi, dtype=float))
    return feature_loss(predicted, target, mask)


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
    The count is len(sideways) * len(forward) * len(turns), so it grows fast: 13 * 13 * 5 = 845.
    """
    return np.array([compose(center, [dx, dz, dyaw]) for dx in sideways for dz in forward for dyaw in turns])


def search(view, node_pose, node_patches, candidates):
    """Score every candidate guess. Return (the best guess, the costs in the order of the candidates)."""
    candidates = np.asarray(candidates, dtype=float)
    costs = np.array([guess_cost(view, guess, node_pose, node_patches) for guess in candidates])
    return candidates[int(np.argmin(costs))], costs


# ===== Piece 3: estimator (next) ======================================================================

# ===== Piece 4: controller (after Piece 3) ============================================================

# ===== The method as benchmark.py runs it =============================================================

def edge_actions(graph, a, b):
    """Recorded actions on the survey edge a -> b (one action per edge on a survey chain)."""
    for node, actions in graph.edges[a]:
        if node == b:
            return list(actions)
    raise ValueError(f'No survey edge {a} -> {b}')


class ClosedLoopFollower:
    def __init__(self, graph, route_nodes, goal_features, horizon):
        self.graph = graph                     # graph.nodes[n] = (patches 16x16x384, CLS descriptor 384)
        self.route_nodes = list(route_nodes)   # retrieved start node, ..., retrieved goal node
        # segments[k]: recorded actions from route_nodes[k] to route_nodes[k + 1]
        self.segments = [edge_actions(graph, a, b) for a, b in zip(self.route_nodes, self.route_nodes[1:])]
        self.goal_features = goal_features
        self.planner = Planner(horizon)
        self.trace = []
        self._replay = [action for segment in self.segments for action in segment]  # PLACEHOLDER only

    def act(self, patches, descriptor, depth):
        # PLACEHOLDER until Pieces 3 and 4 are wired in: behave exactly like graph_mpc.
        if self._replay:                       # open-loop replay of the route
            action, info = self._replay.pop(0), {'mode': 'replay'}
        else:                                  # feature MPC on the goal image
            action, info = self.planner.plan(LocalMap(depth, patches), self.goal_features)
            info = dict(info, mode='goal_mpc')
        self.trace.append(info)
        return action, info