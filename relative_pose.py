"""Drive to an estimated target pose with forward and turn actions.

graph_mpc_pose's MPC scores candidate poses around the robot, including poses beside and behind it that
no short forward/turn sequence reaches. goto() then drives to the estimated pose: it turns toward the
target, drives, and turns to its heading. It re-estimates at every step and falls back on the robot's
commanded motion when an estimate is missing or disagrees with the prediction.

Frames: camera x right, y down, z forward. A planar pose is (x, z, yaw) with positive yaw turning right.
A point p in a child frame maps to its parent frame as M(yaw) @ p + position, M = [[c, s], [-s, c]].
"""
import math

import numpy as np

from navigation import TURN, motion

YAW_TOL = TURN / 2
GATE_M, GATE_YAW = .3, math.radians(20)           # updates must agree with the motion-predicted target


def mat(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s], [-s, c]])


def after(target, action):
    """Target pose in the robot frame after the robot's nominal motion for one action."""
    rx, rz, ryaw = motion(np.zeros(3), action)
    p = mat(ryaw).T @ (np.array(target[:2]) - [rx, rz])
    return float(p[0]), float(p[1]), math.remainder(target[2] - ryaw, 2 * math.pi)


def agree(a, b):
    """Whether two pose estimates are within the update gate of each other."""
    return (math.hypot(a[0] - b[0], a[1] - b[1]) <= GATE_M
            and abs(math.remainder(a[2] - b[2], 2 * math.pi)) <= GATE_YAW)


def fuse(target, estimate):
    """Combine the motion-predicted target with a new estimate; reject estimates that disagree with it.
    Returns the target and whether the estimate was 'accepted', 'rejected', or absent ('none')."""
    if estimate is None:
        return target, 'none'
    if target is None:
        return estimate, 'accepted'
    if not agree(estimate, target):
        return target, 'rejected'
    yaw = target[2] + math.remainder(estimate[2] - target[2], 2 * math.pi) / 2
    return ((target[0] + estimate[0]) / 2, (target[1] + estimate[1]) / 2,
            math.remainder(yaw, 2 * math.pi)), 'accepted'


def decide(target, pos_tol, near, hold=2.0):
    """Next action toward the target, or None on arrival. Within pos_tol the robot turns to the target
    heading, and it only drives again if the target drifts beyond hold times that (hysteresis against noise)."""
    x, z, yaw = target
    near = math.hypot(x, z) <= (hold * pos_tol if near else pos_tol)
    if not near:
        bearing = math.atan2(x, z)
        if abs(bearing) > YAW_TOL:
            return ('right' if bearing > 0 else 'left'), near
        return 'forward', near
    if abs(yaw) > YAW_TOL:
        return ('right' if yaw > 0 else 'left'), near
    return None, near


def goto(rgb, depth, estimate, step, max_actions, pos_tol, reacquire=False, look=0, hold=2.0):
    """Drive to the pose that estimate(rgb, depth, prior) returns (or None if not found), in the robot frame.

    step(action) executes one action and returns the new (rgb, depth), or None when out of budget.
    With reacquire, two rejected estimates in a row that agree with each other (after the robot's motion)
    replace the target: a wrong first estimate is then corrected, while one-off outliers are still
    rejected. Until the target is first estimated, the robot turns in place to look for it, at most look
    turns. hold is decide()'s hysteresis.
    Returns (rgb, depth, target, actions taken). target is the final estimate in the robot frame, or None
    if the target was never estimated.
    """
    target, near, taken, looked, doubt = None, False, 0, 0, None
    while taken < max_actions:
        latest = estimate(rgb, depth, target)
        target, status = fuse(target, latest)
        if status == 'accepted':
            doubt = None
        elif status == 'rejected' and reacquire:
            # Missing estimates in between are fine: the target may be out of view meanwhile.
            if doubt is not None and agree(latest, doubt):
                target, doubt = latest, None
            else:
                doubt = latest
        if target is None:
            if looked >= look:
                break
            action, looked = 'right', looked + 1
        else:
            action, near = decide(target, pos_tol, near, hold)
            if action is None:
                break
        observation = step(action)
        if observation is None:
            break
        rgb, depth = observation
        taken += 1
        if target is not None:
            target = after(target, action)
        if doubt is not None:
            doubt = after(doubt, action)
    return rgb, depth, target, taken
