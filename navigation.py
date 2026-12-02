"""Training-free DINO point-splat MPC. Habitat is confined to the sensor backend.

Coordinates: camera x right, y down, z forward. Planar pose is (x,z,yaw),
positive yaw turns right. Metric depth is an explicit RGB-D sensor assumption.
"""
from __future__ import annotations
import functools
import heapq
import itertools
import math
import os
from pathlib import Path
import numpy as np
from PIL import Image

ACTIONS = ('forward', 'left', 'right')
STEP = 0.15
TURN = math.radians(15)

def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

def motion(pose, action):
    x, z, yaw = pose
    if action == 'forward':
        x += STEP * math.sin(yaw)
        z += STEP * math.cos(yaw)
    elif action == 'left':
        yaw -= TURN
    elif action == 'right':
        yaw += TURN
    elif action != 'stop':
        raise ValueError(action)
    return np.array([x, z, yaw])

def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

@functools.lru_cache(maxsize=None)
def torch_device():
    """torch, imported on first use, and the device for the batched pose search."""
    import torch
    return torch, 'cuda' if torch.cuda.is_available() else 'cpu'

class Dino:
    def __init__(self):
        import torch
        os.environ.setdefault('TORCH_HOME', str(Path(__file__).resolve().parent / '.cache' / 'torch'))
        self.torch = torch
        torch.set_num_threads(4)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = torch.hub.load('facebookresearch/dinov2:e1277af2ba9496fbadf7aec6eba56e8d882d1e35', 'dinov2_vits14',
                                    trust_repo=True, skip_validation=True).eval().to(self.device)

    def __call__(self, rgb):
        t = self.torch
        a = np.asarray(Image.fromarray(rgb).resize((224,224)), dtype=np.float32) / 255
        x = t.from_numpy(a).permute(2,0,1)[None].to(self.device)
        mean = t.tensor([.485,.456,.406], device=self.device)[None,:,None,None]
        std = t.tensor([.229,.224,.225], device=self.device)[None,:,None,None]
        with t.inference_mode(), t.autocast(self.device, enabled=self.device=='cuda'):
            out = self.model.forward_features((x-mean)/std)
        patch = normalize(out['x_norm_patchtokens'][0].float().cpu().numpy().reshape(16,16,-1))
        descriptor = normalize(out['x_norm_clstoken'][0].float().cpu().numpy())
        return patch, descriptor

class LocalMap:
    """Unoptimized feature surfels from ONLY the current executed RGB-D view."""
    def __init__(self, depth, features):
        # A 4 x 4 grid of depth samples per feature patch preserves depth discontinuities.
        h, w = depth.shape
        v, u = np.mgrid[0:64,0:64]
        px, py = (u+.5)*w/64, (v+.5)*h/64
        d = depth[np.minimum(py.astype(int),h-1), np.minimum(px.astype(int),w-1)]
        valid = np.isfinite(d) & (d>.05) & (d<15)
        xyz = np.stack([(px-w/2)*d/(w/2), (py-h/2)*d/(w/2), d],-1)
        self.points = xyz[valid]
        self.features = features[v//4,u//4][valid]
        self.patch = (v//4*16 + u//4)[valid]   # source patch of each point, for render_many
        self.grid = features.reshape(256, -1)
        self._tensors = self._similarity = None   # caches for the batched pose search

    def similarity(self, goal):
        """Cosine similarity of each patch of this view (rows) with each cell of goal (columns). A search
        scores many pose grids against one goal, so the last goal's matrix is kept."""
        if self._similarity is None or self._similarity[0] is not goal:
            self._similarity = goal, (normalize(self.grid.astype(np.float64))
                                      @ normalize(goal.reshape(256, -1).astype(np.float64)).T)
        return self._similarity[1]

    def visible_patches(self, pose):
        """Return the common score mask and the source point nearest each visible patch."""
        x, z, yaw = pose
        points = (self.points - [x, 0, z]) @ rotation(yaw)
        source = np.flatnonzero(points[:, 2] > .05)
        points = points[source]
        u = np.floor(8 * points[:, 0] / points[:, 2] + 8).astype(int)
        v = np.floor(8 * points[:, 1] / points[:, 2] + 8).astype(int)
        inside = (u >= 0) & (u < 16) & (v >= 0) & (v < 16)
        order = np.argsort(points[inside, 2], kind='stable')
        pixel_ids = (v[inside] * 16 + u[inside])[order]
        visible, first = np.unique(pixel_ids, return_index=True)
        mask = np.zeros(256, bool)
        mask[visible] = True
        return mask.reshape(16, 16), source[inside][order[first]]

    def render(self, pose):
        mask, source = self.visible_patches(pose)
        output = np.zeros((16, 16, self.features.shape[-1]), np.float32)
        output[mask] = self.features[source]
        return output, mask

    def collision(self, pose):
        # Camera height 1.2 m. Exclude floor/ceiling; conservative swept path sampling
        # is done by the planner at each 15 cm step (radius exceeds step length).
        x,z,_ = pose
        p = self.points
        body = (p[:,1]>-.25)&(p[:,1]<1.05)
        return bool(np.any(body & ((p[:,0]-x)**2+(p[:,2]-z)**2 < .25**2)))

    def render_many(self, poses, chunk=512):
        """Vectorized visible_patches for many poses: the source patch of the nearest point in each of the
        256 cells, or -1 where nothing projects. Same projection and nearest-surface rule as render().

        Runs in float64 torch, on the GPU when there is one. Each step is a separate IEEE operation, so the
        result matches the numpy projection exactly.
        """
        torch, device = torch_device()
        poses = np.asarray(poses, float)
        out = np.full((len(poses), 256), -1, np.int64)
        count = len(self.points)
        if not count:
            return out
        points, patch, _ = self.tensors()
        px, py, pz = points[:, 0], points[:, 1], points[:, 2]
        index = torch.arange(count, device=device)
        spare = index % 256
        for start in range(0, len(poses), chunk):
            block = poses[start:start + chunk]
            n = len(block)
            columns = np.stack([np.cos(block[:, 2]), np.sin(block[:, 2]), block[:, 0], block[:, 1]])
            c, s, bx, bz = torch.from_numpy(columns[:, :, None]).to(device)
            dx, dz = px[None] - bx, pz[None] - bz
            x, z = c * dx - s * dz, s * dx + c * dz   # (points - [x, 0, z]) @ rotation(yaw)
            u = torch.floor(8 * x / z + 8)
            v = torch.floor(8 * py[None] / z + 8)
            keep = (z > .05) & (u >= 0) & (u < 16) & (v >= 0) & (v < 16)
            # Each pose has its own 256 cells. Points that project nowhere are spread over them at infinite
            # depth, which never wins; one shared overflow cell would serialize the GPU's atomic updates.
            rows = 256 * torch.arange(n, device=device)[:, None]
            cell = (torch.where(keep, (v * 16 + u).clamp(0, 255).long(), spare) + rows).ravel()
            nearest = torch.full((256 * n,), math.inf, dtype=z.dtype, device=device)
            nearest.scatter_reduce_(0, cell, torch.where(keep, z, math.inf).ravel(), 'amin')
            # The nearest surface in each cell; on equal depth, the earlier point.
            hit = keep & (z == nearest[cell].view(n, count))
            first = torch.full((256 * n,), count, device=device)
            first.scatter_reduce_(0, cell, torch.where(hit, index, count).ravel(), 'amin')
            first = first.view(n, 256)
            out[start:start + n] = torch.where(first < count, patch[first.clamp(max=count - 1)], -1).cpu().numpy()
        return out

    def tensors(self):
        """The points, their source patches, and the (x, z) of points at body height, on the search device."""
        if self._tensors is None:
            torch, device = torch_device()
            p = self.points
            body = p[(p[:, 1] > -.25) & (p[:, 1] < 1.05)][:, [0, 2]]
            self._tensors = tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device)
                                  for a in (p, self.patch, body))
        return self._tensors

    def collides_many(self, positions):
        """Vectorized collision() for an array of (x, z) positions."""
        torch, device = torch_device()
        body = self.tensors()[2]
        if not len(body):
            return np.zeros(len(positions), bool)
        positions = torch.from_numpy(np.asarray(positions, float)).to(device)
        d2 = ((positions[:, None, :] - body[None]) ** 2).sum(-1)
        return (d2 < .25 ** 2).any(1).cpu().numpy()

def feature_loss(pred, target, mask, coverage_weight=.4):
    coverage = float(mask.mean())
    if coverage < .35:
        return 10.0
    cosine = 1 - np.sum(normalize(pred[mask])*normalize(target[mask]),-1)
    return float(cosine.mean() + coverage_weight*(1-coverage))

def render_rgb_check(rgb,depth,pose):
    """Pixel-resolution RGB splat used by the projection check and RGB baseline."""
    h,w=depth.shape
    v,u=np.mgrid[:h,:w]
    valid=np.isfinite(depth)&(depth>.05)&(depth<15)
    d=depth[valid]
    p=np.stack([(u[valid]+.5-w/2)*d/(w/2),(v[valid]+.5-h/2)*d/(w/2),d],-1)
    p=(p-[pose[0],0,pose[1]]) @ rotation(pose[2])
    colors=rgb[valid]
    valid=p[:,2]>.05
    p,colors=p[valid],colors[valid]
    x=np.floor(w/2*p[:,0]/p[:,2]+w/2).astype(int)
    y=np.floor(w/2*p[:,1]/p[:,2]+h/2).astype(int)
    valid=(x>=0)&(x<w)&(y>=0)&(y<h)
    x,y,p,colors=x[valid],y[valid],p[valid],colors[valid]
    order=np.argsort(p[:,2],kind='stable')
    ids,first=np.unique(y[order]*w+x[order],return_index=True)
    rendered=np.zeros((h*w,3),np.uint8); mask=np.zeros(h*w,bool)
    rendered[ids]=colors[order[first]]; mask[ids]=True
    return rendered.reshape(h,w,3),mask.reshape(h,w)

class Planner:
    """Deliberately receives no simulator, target pose, navmesh, or ground-truth map.

    coverage_weight penalizes predicted views that the current observation only partly fills.
    Every motion leaves some of its view unseen while the current view is complete, so the penalty
    also biases the planner toward STOP; 0 compares views only on the patches they show.
    """
    def __init__(self, horizon=3, coverage_weight=.4):
        self.horizon = horizon
        self.coverage_weight = coverage_weight

    def plan(self, local, goal):
        current,current_mask=local.render(np.zeros(3))
        current_loss = feature_loss(current,goal,current_mask,self.coverage_weight)
        candidates = [(1.15*current_loss,('stop',))]
        # Multiple action sequences visit the same predicted pose. Predictions
        # are valid only for this observation and target.
        losses = {(0.,0.,0.): current_loss}
        sequences=itertools.chain.from_iterable(itertools.product(ACTIONS,repeat=h) for h in range(1,self.horizon+1))
        for seq in sequences:
            pose = np.zeros(3)
            costs = []
            for action in seq:
                pose = motion(pose, action)
                if local.collision(pose):
                    break
                key = tuple(pose)
                if key not in losses:
                    pred, mask = local.render(pose)
                    losses[key] = feature_loss(pred,goal,mask,self.coverage_weight)
                costs.append(losses[key])
            if len(costs)==len(seq):
                cost = costs[-1]+.15*np.mean(costs)+.001*sum(a!='forward' for a in seq)
                candidates.append((float(cost),seq))
        if not candidates:
            return 'left', {'fallback':'no feasible rollout'}
        candidates.sort()
        return candidates[0][1][0], {'cost':candidates[0][0], 'sequence':candidates[0][1]}

    def pose_losses(self, local, poses, goal):
        """feature_loss of the predicted view at each pose, vectorized over poses."""
        patches = local.render_many(poses)
        mask = patches >= 0
        # similarity[patch, cell] for each pose's 256 cells, indexing the flattened matrix.
        cosine = np.where(mask, 1 - np.take(local.similarity(goal), np.maximum(patches, 0) * 256 + np.arange(256)), 0.)
        visible = mask.sum(1)
        coverage = visible / 256
        loss = cosine.sum(1) / np.maximum(visible, 1) + self.coverage_weight * (1 - coverage)
        loss[coverage < .35] = 10.0
        return loss

    def pose_contrast(self, local, goal, best, best_loss, radius=.5):
        """How distinct the search's minimum is: the lowest loss on a coarse grid (+/-1.5 m, +/-45 degrees)
        among poses farther than radius from the best pose, minus the best loss. A target out of view
        leaves the loss flat, so its spurious minimum has little contrast. Poses whose prediction shows
        too little to be scored are left out; without any, the minimum cannot be told apart (0)."""
        poses = np.stack(np.meshgrid(np.arange(-1.5, 1.51, .25), np.arange(-1.5, 1.51, .25),
                                     np.radians(np.arange(-45, 46, 15)), indexing='ij'), -1).reshape(-1, 3)
        poses = poses[np.hypot(poses[:, 0] - best[0], poses[:, 1] - best[1]) > radius]
        losses = self.pose_losses(local, poses[~local.collides_many(poses[:, :2])], goal)
        losses = losses[losses < 10]
        return float(losses.min()) - best_loss if len(losses) else 0.0

    def search_pose(self, local, goal, prior=None):
        """Pose-space MPC: the lowest predicted-loss pose among holonomic candidates around the robot.

        Candidates include poses beside and behind the robot, which no short action sequence reaches; a
        separate controller decides how to drive there. Without a prior the search covers +/-1.5 m and
        +/-45 degrees, otherwise +/-0.4 m and +/-30 degrees around the prior; a finer grid then refines the best
        pose. Staying put is always a candidate. Poses that the depth shows inside an obstacle are skipped.
        Returns the pose (x, z, yaw) in the robot frame and its loss.
        """
        if prior is None:
            xs = np.arange(-1.5, 1.51, .2)
            yaws = np.radians(np.arange(-45, 46, 15))
            center = np.zeros(3)
        else:
            center = np.asarray(prior, float)
            xs = np.arange(-.4, .41, .1)
            yaws = np.radians(np.arange(-30, 31, 15))
        best = np.zeros(3)
        best_loss = self.pose_losses(local, best[None], goal)[0]
        for spacing, offsets in ((xs, yaws), (np.arange(-.1, .11, .05), np.radians([-7.5, 0, 7.5]))):
            base = center if spacing is xs else best
            gx, gz, gy = np.meshgrid(base[0] + spacing, base[1] + spacing, base[2] + offsets, indexing='ij')
            poses = np.stack([gx.ravel(), gz.ravel(), gy.ravel()], 1)
            poses = poses[~local.collides_many(poses[:, :2])]
            if len(poses):
                losses = self.pose_losses(local, poses, goal)
                k = int(losses.argmin())
                if losses[k] < best_loss:
                    best, best_loss = poses[k], float(losses[k])
        return best, best_loss

class Graph:
    def __init__(self):
        self.nodes=[]
        self.edges={}

    def add(self, features, descriptor, actions=None):
        i=len(self.nodes)
        self.nodes.append((features,descriptor))
        self.edges[i]=[]
        if i and actions:
            self.edges[i-1].append((i,list(actions)))
        return i

    def nearest(self, descriptor):
        return int(np.argmax(np.stack([n[1] for n in self.nodes]) @ descriptor))

    def route(self, start, goal):
        queue=[(0,start,[])]
        seen=set()
        while queue:
            cost,node,path=heapq.heappop(queue)
            if node in seen: continue
            if node==goal: return path
            seen.add(node)
            for nxt,actions in self.edges[node]:
                heapq.heappush(queue,(cost+len(actions),nxt,path+[(nxt,actions)]))
        raise ValueError(f'No collected directed route from {start} to {goal}')

class HabitatRoom:
    def __init__(self, scene, floor_height=0.0, dataset_config=None):
        import habitat_sim as hs
        import magnum as mn
        from habitat_sim.utils.common import quat_from_angle_axis
        self.hs=hs; self.quat=quat_from_angle_axis
        self.floor_height=floor_height
        cfg=hs.SimulatorConfiguration()
        stage=scene.with_suffix('.stage_config.json')
        cfg.scene_id=str((stage if stage.exists() else scene).resolve())
        if dataset_config is not None:
            cfg.scene_dataset_config_file=str(Path(dataset_config).resolve())
        # WSL's EGL device need not have a matching CUDA device. -1 lets EGL
        # select its renderer independently; DINO still uses CUDA explicitly.
        cfg.gpu_device_id=int(os.environ.get('HABITAT_GPU_DEVICE','-1'))
        cfg.enable_physics=False
        cfg.create_renderer=True
        agent=hs.agent.AgentConfiguration()
        specs=[]
        for name,kind in [('rgb',hs.SensorType.COLOR),('depth',hs.SensorType.DEPTH)]:
            sensor=hs.CameraSensorSpec()
            sensor.uuid=name; sensor.sensor_type=kind
            sensor.resolution=[224,224]; sensor.position=mn.Vector3(0.,1.2,0.)
            sensor.hfov=mn.Deg(90.)
            specs.append(sensor)
        agent.sensor_specifications=specs
        agent.action_space={name:hs.agent.ActionSpec(
            {'forward':'move_forward','left':'turn_left','right':'turn_right'}[name],
            hs.agent.ActuationSpec(amount=STEP if name=='forward' else 15)) for name in ACTIONS}
        self.sim=hs.Simulator(hs.Configuration(cfg,[agent]))
        settings=hs.NavMeshSettings(); settings.set_defaults()
        settings.agent_radius=.2; settings.agent_height=1.5
        if not self.sim.pathfinder.is_loaded and not self.sim.recompute_navmesh(self.sim.pathfinder,settings):
            raise RuntimeError('Could not build room navmesh')
        self.agent=self.sim.initialize_agent(0)
        self.calls=0

    def reset(self, pose):
        # Episode setup only. Never used by Planner for lookahead.
        # pose is [x, -z, yaw] on floor_height, or [x, -z, yaw, world_y] in multi-floor scans.
        height=pose[3] if len(pose)>3 else self.floor_height
        state=self.hs.AgentState()
        state.position=self.sim.pathfinder.snap_point(np.array([pose[0],height,-pose[1]]))
        if not np.isfinite(state.position).all():
            raise ValueError('Episode pose is outside the room navmesh')
        state.rotation=self.quat(-pose[2],np.array([0.,1.,0.]))
        self.agent.set_state(state)
        return self.observe()

    def observe(self):
        self.calls+=1
        obs=self.sim.get_sensor_observations()
        return obs['rgb'][...,:3], obs['depth']

    def step(self, action):
        if action=='stop': return self.observe()
        self.calls+=1
        obs=self.sim.step(action)
        return obs['rgb'][...,:3],obs['depth']

    def position(self):
        # Evaluation only; never passed to Planner.
        return self.agent.get_state().position.tolist()

    def heading(self):
        import quaternion
        matrix=quaternion.as_rotation_matrix(self.agent.get_state().rotation)
        forward=matrix @ np.array([0.,0.,-1.])
        return float(math.atan2(forward[0],-forward[2]))

    def close(self):
        self.sim.close()
