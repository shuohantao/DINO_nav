"""Planar relative pose from DINO patch matches, and a controller that drives to an estimated pose.

The local feature MPC scores poses at most three actions ahead, so it cannot reach a target beside or
behind the robot. Here the target pose is estimated metrically instead:

* register_3d: an RGB-D view against a stored RGB-D view (such as a graph node). DINO patches are matched,
  lifted to 3D with depth, and a planar rigid transform is fitted with RANSAC.
* register_2d3d: an RGB-only image (such as the goal photo) against an RGB-D view, by planar PnP.

goto() turns toward the target, drives, and turns to its heading. It re-estimates at every step and falls
back on the robot's commanded motion when an estimate is missing or disagrees with the prediction.

Frames: camera x right, y down, z forward. A planar pose is (x, z, yaw) with positive yaw turning right.
A point p in a child frame maps to its parent frame as M(yaw) @ p + position, M = [[c, s], [-s, c]].
Assumes the 224 x 224, 90 degree RGB-D camera and the 16 x 16 DINOv2 ViT-S/14 patch grid.
"""
import math
import warnings

import numpy as np

from navigation import TURN, motion

F = 112.0      # focal length in pixels: half the 224-pixel width for a 90 degree field of view
PATCH = 14     # pixels per DINO patch at 224 x 224
CENTERS = (np.mgrid[0:16, 0:16] + 0.5) * PATCH  # (row v, column u) of each patch center
YAW_TOL = TURN / 2
MIN_FIRST, MIN_UPDATE, STRONG = 8, 12, 40         # matches for a first estimate, an update, an override
GATE_M, GATE_YAW = .3, math.radians(20)           # updates must agree with the motion-predicted target


def mat(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s], [-s, c]])


def patch_points(depth):
    """Camera-frame 3D point at each patch center from the patch's median depth, and a reliability mask."""
    d = depth.reshape(16, PATCH, 16, PATCH).transpose(0, 2, 1, 3).reshape(16, 16, -1)
    valid = np.isfinite(d) & (d > .05) & (d < 10)
    masked = np.where(valid, d, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # patches with no valid depth
        med = np.nanmedian(masked, -1)
        lo, hi = np.nanpercentile(masked, 10, -1), np.nanpercentile(masked, 90, -1)
        # Patches straddling a depth edge have no single 3D position.
        ok = (valid.mean(-1) > .6) & np.isfinite(med) & ((hi - lo) < .15 * med)
    v, u = CENTERS
    return np.stack([(u - F) * med / F, (v - F) * med / F, med], -1), ok


def mutual_matches(fa, fb, min_similarity=.5):
    """Mutual nearest neighbours between two 16 x 16 grids of unit-length patch features."""
    a, b = fa.reshape(256, -1).astype(np.float32), fb.reshape(256, -1).astype(np.float32)
    s = a @ b.T
    ab, ba = s.argmax(1), s.argmax(0)
    i = np.arange(256)
    keep = (ba[ab] == i) & (s[i, ab] >= min_similarity)
    return i[keep], ab[keep], s[i[keep], ab[keep]]


def kabsch2d(a, b, w):
    """Weighted planar rigid fit b ~ M(yaw) a + t."""
    w = w / w.sum()
    ca, cb = w @ a, w @ b
    h = ((a - ca) * w[:, None]).T @ (b - cb)
    yaw = math.atan2(h[1, 0] - h[0, 1], h[0, 0] + h[1, 1])  # maximizes trace(M h)
    return yaw, cb - mat(yaw) @ ca


def register_3d(points_a, ok_a, feats_a, points_b, ok_b, feats_b, rng, iters=300, tol=.2):
    """Pose of view a in the frame of view b from their patch points. Returns ((x, z, yaw) or None, inliers)."""
    ia, ib, sim = mutual_matches(feats_a, feats_b)
    keep = ok_a.reshape(-1)[ia] & ok_b.reshape(-1)[ib]
    ia, ib, sim = ia[keep], ib[keep], sim[keep]
    if len(ia) < 6:
        return None, len(ia)
    pa, pb = points_a.reshape(-1, 3)[ia].astype(float), points_b.reshape(-1, 3)[ib].astype(float)
    a2, b2 = pa[:, [0, 2]], pb[:, [0, 2]]

    def inliers_of(yaw, t):
        residual = np.linalg.norm(a2 @ mat(yaw).T + t - b2, axis=1)
        return (residual < tol) & (np.abs(pa[:, 1] - pb[:, 1]) < tol)

    best = None
    for _ in range(iters):
        j = rng.choice(len(ia), 2, replace=False)
        if np.linalg.norm(a2[j[0]] - a2[j[1]]) < .3:  # nearly coincident pairs fix no rotation
            continue
        inliers = inliers_of(*kabsch2d(a2[j], b2[j], np.ones(2)))
        if best is None or inliers.sum() > best.sum():
            best = inliers
    for _ in range(3):  # refit on the inliers, then re-select them
        if best is None or best.sum() < 5:
            return None, 0 if best is None else int(best.sum())
        best = inliers_of(*kabsch2d(a2[best], b2[best], sim[best]))
    if best.sum() < 5:
        return None, int(best.sum())
    yaw, t = kabsch2d(a2[best], b2[best], sim[best])
    return (float(t[0]), float(t[1]), yaw), int(best.sum())


def project(points, pose):
    """Pixel coordinates and depth of frame-0 points seen by a camera at pose (x, z, yaw) in frame 0."""
    x, z, yaw = pose
    local = (points[:, [0, 2]] - [x, z]) @ mat(yaw)
    depth = local[:, 1]
    with np.errstate(all='ignore'):
        return F + F * local[:, 0] / depth, F + F * points[:, 1] / depth, depth


def register_2d3d(points, ok, feats, image_feats, prior=None, tol=PATCH):
    """Pose of an RGB-only image's camera in the frame of an RGB-D view, by planar PnP.

    A grid search over (x, z, yaw), near prior when given, maximizes the matches that reproject within tol
    pixels; a few Gauss-Newton steps on the inliers refine it. Returns ((x, z, yaw) or None, inliers).
    """
    ia, ib, _ = mutual_matches(feats, image_feats)
    keep = ok.reshape(-1)[ia]
    ia, ib = ia[keep], ib[keep]
    if len(ia) < 6:
        return None, len(ia)
    pts = points.reshape(-1, 3)[ia].astype(float)
    v_obs, u_obs = CENTERS[0].reshape(-1)[ib], CENTERS[1].reshape(-1)[ib]
    if prior is None:
        xs = zs = np.arange(-2, 2.01, .1)
        yaws = np.radians(np.arange(-60, 61, 5))
    else:
        xs, zs = prior[0] + np.arange(-.4, .41, .05), prior[1] + np.arange(-.4, .41, .05)
        yaws = prior[2] + np.radians(np.arange(-20, 21, 5))
    grid = np.stack(np.meshgrid(xs, zs, indexing='ij'), -1).reshape(-1, 2)
    best, best_count = None, -1
    for yaw in yaws:
        local = (pts[None, :, [0, 2]] - grid[:, None, :]) @ mat(yaw)
        depth = local[..., 1]
        with np.errstate(all='ignore'):
            err = np.hypot(F + F * local[..., 0] / depth - u_obs, F + F * pts[None, :, 1] / depth - v_obs)
        counts = ((err < tol) & (depth > .1)).sum(1)
        k = int(counts.argmax())
        if counts[k] > best_count:
            best, best_count = (grid[k, 0], grid[k, 1], yaw), int(counts[k])

    def errors(pose):
        u, v, depth = project(pts, pose)
        err = np.hypot(u - u_obs, v - v_obs)
        err[~(depth > .1)] = np.inf
        return err

    pose = np.array(best, float)
    for _ in range(10):
        inl = errors(pose) < 1.5 * tol
        if inl.sum() < 5:
            break

        def residual(p):
            u, v, _ = project(pts[inl], p)
            return np.concatenate([u - u_obs[inl], v - v_obs[inl]])

        r = residual(pose)
        jac = np.stack([(residual(pose + d) - r) / 1e-4 for d in np.eye(3) * 1e-4], 1)
        step = np.linalg.lstsq(jac, -r, rcond=None)[0]
        if not np.isfinite(step).all():
            break
        pose = pose + step
        if np.abs(step).max() < 1e-4:
            break
    return (float(pose[0]), float(pose[1]), float(pose[2])), int((errors(pose) < tol).sum())


def invert(pose):
    """Given the pose of frame a in frame b, return the pose of frame b in frame a."""
    x, z, yaw = pose
    p = -mat(yaw).T @ np.array([x, z])
    return float(p[0]), float(p[1]), -yaw


def after(target, action):
    """Target pose in the robot frame after the robot's nominal motion for one action."""
    rx, rz, ryaw = motion(np.zeros(3), action)
    p = mat(ryaw).T @ (np.array(target[:2]) - [rx, rz])
    return float(p[0]), float(p[1]), math.remainder(target[2] - ryaw, 2 * math.pi)


def agree(a, b):
    """Whether two pose estimates are within the update gate of each other."""
    return (math.hypot(a[0] - b[0], a[1] - b[1]) <= GATE_M
            and abs(math.remainder(a[2] - b[2], 2 * math.pi)) <= GATE_YAW)


def fuse(target, estimate, inliers):
    """Combine the motion-predicted target with a new estimate; reject estimates that disagree with it.
    Returns the target and whether the estimate was 'accepted', 'rejected', or absent ('none')."""
    if estimate is None:
        return target, 'none'
    if target is None:
        return (estimate, 'accepted') if inliers >= MIN_FIRST else (None, 'rejected')
    if inliers >= STRONG:
        return estimate, 'accepted'
    if inliers < MIN_UPDATE or not agree(estimate, target):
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
    """Drive to the pose that estimate(rgb, depth, prior) returns, in the robot frame.

    step(action) executes one action and returns the new (rgb, depth), or None when out of budget.
    With reacquire, two rejected estimates in a row that agree with each other (after the robot's motion)
    replace the target, for estimators without a match count that could override the gate: a wrong
    first estimate is then corrected, while one-off outliers are still rejected. Until the target is
    first estimated, the robot turns in place to look for it, at most look turns. hold is decide()'s
    hysteresis.
    Returns (rgb, depth, target, actions taken). target is the final estimate in the robot frame, or None
    if the target was never estimated.
    """
    target, near, taken, looked, doubt = None, False, 0, 0, None
    while taken < max_actions:
        latest, confidence = estimate(rgb, depth, target)
        target, status = fuse(target, latest, confidence)
        if status == 'accepted':
            doubt = None
        elif status == 'rejected' and reacquire and target is not None:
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
