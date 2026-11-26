"""Render the current public task and record the loaded robot identity."""
import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--output', default='runtime/current_environment.png')
parser.add_argument('--geometry-only', action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = not args.geometry_only
launcher = AppLauncher(args)
app = launcher.app

import gymnasium as gym
import numpy as np
from PIL import Image
from isaaclab_tasks.utils import parse_env_cfg
import IsaacLab_nonPrehensile.tasks  # noqa: F401


def render_geometry(raw, output):
    """Software projection of loaded USD meshes, without RTX or textures."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection='3d')
    cache = UsdGeom.XformCache()
    robot = raw.scene['robot']
    body_poses = {
        name: (pos, quat) for name, pos, quat in zip(
            robot.body_names, robot.data.body_pos_w[0].cpu().numpy(),
            robot.data.body_quat_w[0].cpu().numpy())
    }
    obj = raw.scene['object']
    body_poses['Object'] = (obj.data.root_pos_w[0].cpu().numpy(),
                            obj.data.root_quat_w[0].cpu().numpy())
    root = raw.sim.stage.GetPrimAtPath('/World/envs/env_0')
    all_points = []
    meshes = 0
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if mesh.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            continue
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        if vertices.size == 0:
            continue
        transform = np.asarray(cache.GetLocalToWorldTransform(prim))
        vertices = (np.c_[vertices, np.ones(len(vertices))] @ transform)[:, :3]
        # Reset states can be newer than USD transforms. Anchor each mesh to
        # the actual rigid-body pose read from the live physics scene.
        ancestor = prim
        while ancestor and ancestor.GetName() not in body_poses:
            ancestor = ancestor.GetParent()
        if ancestor:
            usd_body = np.asarray(cache.GetLocalToWorldTransform(ancestor))
            local = (np.c_[vertices, np.ones(len(vertices))] @ np.linalg.inv(usd_body))[:, :3]
            # Keep authored mesh unit/scale conversion while replacing pose.
            local *= np.linalg.norm(usd_body[:3, :3], axis=1)
            pos, quat = body_poses[ancestor.GetName()]
            vertices = Rotation.from_quat(quat[[1, 2, 3, 0]]).apply(local) + pos
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        faces, offset = [], 0
        for count in counts:
            faces.append(vertices[indices[offset:offset + count]])
            offset += count
        is_object = '/Object/' in str(prim.GetPath())
        color = '#ed9e33' if is_object else '#b9c4d0'
        from matplotlib.colors import to_rgb
        colors = []
        light = np.array([0.3, -0.5, 0.8])
        for face in faces:
            normal = np.cross(face[1] - face[0], face[2] - face[0])
            normal /= max(np.linalg.norm(normal), 1e-12)
            colors.append(np.array(to_rgb(color)) * (0.55 + 0.45 * abs(normal @ light)))
        ax.add_collection3d(Poly3DCollection(faces, facecolors=colors, linewidths=0, alpha=1))
        all_points.append(vertices)
        meshes += 1
    if not all_points:
        raise RuntimeError('No visible scene meshes found')
    points = np.concatenate(all_points)
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    radius = max(high - low) * 0.6
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(min(0, low[2]), max(1.0, high[2] + 0.15))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=45)
    ax.set(xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)')
    ax.set_title('Current public task: Franka Panda\nLoaded USD geometry preview (not an RTX screenshot)')
    fig.text(0.12, 0.03, 'Grey: robot geometry | Orange: target object | Reset state, no policy actions')
    fig.savefig(output, dpi=140)
    plt.close(fig)
    print(f'GEOMETRY_MESH_COUNT {meshes}', flush=True)

env = None
try:
    cfg = parse_env_cfg('Isaac-nonPrehensile-Franka-v0', device=args.device, num_envs=1)
    cfg.seed = 42
    if args.geometry_only:
        cfg.sim.use_fabric = False
    cfg.viewer.eye = (2.4, 2.0, 1.9)
    cfg.viewer.lookat = (0.25, 0.0, 0.45)
    cfg.viewer.resolution = (1280, 960)
    env = gym.make('Isaac-nonPrehensile-Franka-v0', cfg=cfg,
                   render_mode=None if args.geometry_only else 'rgb_array')
    env.reset()
    raw = env.unwrapped
    metadata = {
        'task': 'Isaac-nonPrehensile-Franka-v0',
        'robot_usd': str(cfg.scene.robot.spawn.usd_path),
        'joint_names': raw.scene['robot'].joint_names,
        'action_shape': list(env.action_space.shape),
        'object_position': raw.scene['object'].data.root_pos_w.cpu().tolist(),
        'note': 'Reset-state preview; no policy rollout.',
    }
    print(json.dumps(metadata), flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.geometry_only:
        metadata['preview_type'] = 'loaded USD geometry; software projection, no textures'
        render_geometry(raw, output)
    else:
        frame = None
        for _ in range(40):
            raw.sim.render()
            frame = env.render()
        if frame is None or frame.size == 0 or np.ptp(frame) == 0:
            raise RuntimeError('Renderer returned an empty or constant frame')
        Image.fromarray(frame).save(output)
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print(f'PREVIEW_SAVED {output.resolve()}', flush=True)
finally:
    if env is not None:
        env.close()
    app.close()
