"""Drone swarm in MuJoCo: kinematic vs dynamics comparison.

Python/MuJoCo counterpart of the MATLAB version in ../matlab. It uses the same
behaviour law and the same default parameters, so the two implementations can
be checked against each other.

Behaviour law (desired velocity of agent i, planar, saturated to v_max):

    v_des_i = k_sep * sum_j (r_i - r_j)/d_ij * (r_sep - d_ij)/r_sep   (d_ij < r_sep)
            + k_coh * (c - r_i)
            + k_tgt * (r_tgt - c) + v_tgt

Modes:
  kinematic : the agent's velocity is set equal to v_des and the position is
              written into qpos (no physics).
  dynamics  : each agent is a free rigid body under gravity in MuJoCo. A force
              applied through data.xfrc_applied tracks v_des:
                  a_cmd = sat_{a_max}( k_vel/m * (v_des - v) )        horizontal
                  F_xy  = m * a_cmd
                  F_z   = m * g + m * (kp_z * (z_ref - z) - kd_z * vz)  altitude hold
                  tau   = -k_ang * omega                              angular damping

Usage:
  python swarm_mujoco.py                  # run both modes, save plot + CSV
  python swarm_mujoco.py --viewer         # also watch the dynamics run live
  python swarm_mujoco.py --video          # also record an MP4 (needs OpenGL + imageio)
"""

import argparse
import csv
import os
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np


# ---------------------------------------------------------------------------
# Parameters (same defaults as matlab/swarm_params.m)
# ---------------------------------------------------------------------------
@dataclass
class Params:
    n: int = 4
    pos0: np.ndarray = field(default_factory=lambda: np.array(
        [[-3.0, -2.0], [-2.5, 2.5], [2.0, -3.0], [3.0, 1.5]]))
    k_sep: float = 6.0       # separation gain [1/s]
    r_sep: float = 1.8       # separation radius [m]
    k_coh: float = 0.6       # cohesion gain [1/s]
    k_tgt: float = 0.8       # target-tracking gain [1/s]
    v_max: float = 2.0       # desired-velocity limit [m/s]
    m: float = 1.0           # agent mass [kg]
    k_vel: float = 15.0      # velocity-loop gain [N s/m]
    a_max: float = 6.0       # horizontal acceleration limit [m/s^2]
    z_ref: float = 2.0       # flight altitude [m]
    kp_z: float = 25.0       # altitude-hold gains
    kd_z: float = 10.0
    k_ang: float = 0.05      # angular damping [N m s]
    t_move: float = 5.0      # target starts moving [s]
    v_target: float = 1.0    # target speed along +x [m/s]
    dt: float = 0.002        # time step [s]
    T: float = 25.0          # duration [s]


ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "skydio_x2")


def build_model(p: Params, drone_mesh: bool = True) -> mujoco.MjModel:
    """N agents with free joints. Collisions are disabled so the spacing comes
    only from the swarm law.

    Each agent's mass comes from an invisible sphere of mass p.m. With
    drone_mesh=True the Skydio X2 mesh from MuJoCo Menagerie is added as a
    massless visual geom, so the dynamics are identical with or without it.
    A coloured ring under each drone tells the agents apart."""
    use_mesh = drone_mesh and os.path.isfile(os.path.join(ASSET_DIR, "X2_lowpoly.obj"))
    bodies = []
    colors = ["0.2 0.4 0.9 1", "0.9 0.4 0.2 1", "0.2 0.7 0.3 1", "0.6 0.3 0.8 1"]
    for i in range(p.n):
        x, y = p.pos0[i]
        if use_mesh:
            visual = f"""
          <geom type="mesh" mesh="x2" material="x2" quat="0 0 1 1" mass="0"
                contype="0" conaffinity="0"/>
          <geom type="cylinder" size="0.12 0.004" pos="0 0 -0.03" mass="0" rgba="{colors[i % 4]}"
                contype="0" conaffinity="0"/>"""
            mass_rgba = "0 0 0 0"
        else:
            visual = ""
            mass_rgba = colors[i % 4]
        bodies.append(f"""
        <body name="agent_{i}" pos="{x} {y} {p.z_ref}">
          <freejoint/>
          <geom type="sphere" size="0.25" mass="{p.m}" rgba="{mass_rgba}"
                contype="0" conaffinity="0"/>{visual}
        </body>""")
    mesh_assets = f"""
        <texture name="x2" type="2d" file="{ASSET_DIR}/X2_lowpoly_texture_SpinningProps_1024.png"/>
        <material name="x2" texture="x2"/>
        <mesh name="x2" file="{ASSET_DIR}/X2_lowpoly.obj" scale="0.01 0.01 0.01"/>""" if use_mesh else ""
    xml = f"""
    <mujoco model="swarm">
      <option timestep="{p.dt}" gravity="0 0 -9.81" integrator="implicitfast"/>
      <visual>
        <global offwidth="960" offheight="720"/>
        <headlight ambient="0.3 0.3 0.3" diffuse="0.3 0.3 0.3" specular="0 0 0"/>
      </visual>
      <asset>
        <texture name="grid" type="2d" builtin="checker" rgb1="0.75 0.77 0.80" rgb2="0.62 0.65 0.70"
                 width="512" height="512" mark="edge" markrgb="0.45 0.47 0.52"/>
        <material name="grid" texture="grid" texrepeat="40 40"/>{mesh_assets}
      </asset>
      <worldbody>
        <light pos="0 0 20" dir="0 0 -1" directional="true" diffuse="0.35 0.35 0.35"/>
        <geom type="plane" size="40 40 0.1" material="grid" contype="0" conaffinity="0"/>
        <site name="target" type="sphere" size="0.15" rgba="0 0 0 0.7" pos="0 0 {p.z_ref}"/>
        {''.join(bodies)}
      </worldbody>
    </mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


# ---------------------------------------------------------------------------
# Swarm layer
# ---------------------------------------------------------------------------
def target_state(t: float, p: Params):
    if t < p.t_move:
        return np.zeros(2), np.zeros(2)
    v = np.array([p.v_target, 0.0])
    return v * (t - p.t_move), v


def desired_velocity(pos: np.ndarray, r_tgt: np.ndarray, v_tgt: np.ndarray, p: Params) -> np.ndarray:
    c = pos.mean(axis=0)
    v_des = np.zeros_like(pos)
    for i in range(p.n):
        v_sep = np.zeros(2)
        for j in range(p.n):
            if i == j:
                continue
            d_vec = pos[i] - pos[j]
            d = np.linalg.norm(d_vec)
            if 1e-9 < d < p.r_sep:
                v_sep += d_vec / d * (p.r_sep - d) / p.r_sep
        v = p.k_sep * v_sep + p.k_coh * (c - pos[i]) + p.k_tgt * (r_tgt - c) + v_tgt
        s = np.linalg.norm(v)
        if s > p.v_max:
            v *= p.v_max / s
        v_des[i] = v
    return v_des


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def simulate(p: Params, mode: str, viewer=False, video_path=None, drone_mesh=True):
    model = build_model(p, drone_mesh)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    qadr = [model.jnt_qposadr[model.body_jntadr[model.body(f"agent_{i}").id]] for i in range(p.n)]
    vadr = [model.jnt_dofadr[model.body_jntadr[model.body(f"agent_{i}").id]] for i in range(p.n)]
    bid = [model.body(f"agent_{i}").id for i in range(p.n)]
    sid = model.site("target").id
    g = -model.opt.gravity[2]

    K = int(round(p.T / p.dt))
    log = {k: np.zeros(K) for k in ("t", "min_dist", "mean_speed")}
    log["pos"] = np.zeros((K, p.n, 2))
    log["target"] = np.zeros((K, 2))
    log["max_alt_err"] = 0.0
    sat_steps = 0

    v_kin = np.zeros((p.n, 2))
    view = None
    if viewer:
        from mujoco import viewer as mj_viewer
        view = mj_viewer.launch_passive(model, data)

    renderer, frames, next_frame = None, [], 0.0
    if video_path:
        renderer = mujoco.Renderer(model, 720, 960)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.elevation, cam.distance = -40, 6

    for k in range(K):
        t = data.time
        pos = np.array([data.qpos[a:a + 2] for a in qadr])
        vel = np.array([data.qvel[a:a + 2] for a in vadr])
        r_tgt, v_tgt = target_state(t, p)
        model.site_pos[sid][:2] = r_tgt  # target marker (visual only)
        v_des = desired_velocity(pos, r_tgt, v_tgt, p)

        if mode == "kinematic":
            v_kin = v_des
            for i, a in enumerate(qadr):
                data.qpos[a:a + 2] += v_kin[i] * p.dt
                data.qpos[a + 2] = p.z_ref
                data.qpos[a + 3:a + 7] = [1, 0, 0, 0]
            data.qvel[:] = 0
            data.time += p.dt
            mujoco.mj_forward(model, data)
            speeds = np.linalg.norm(v_kin, axis=1)
        else:
            data.xfrc_applied[:] = 0
            for i in range(p.n):
                a_cmd = p.k_vel / p.m * (v_des[i] - vel[i])
                an = np.linalg.norm(a_cmd)
                if an > p.a_max:
                    a_cmd *= p.a_max / an
                    sat_steps += 1
                z = data.qpos[qadr[i] + 2]
                vz = data.qvel[vadr[i] + 2]
                fz = p.m * g + p.m * (p.kp_z * (p.z_ref - z) - p.kd_z * vz)
                data.xfrc_applied[bid[i], :3] = [p.m * a_cmd[0], p.m * a_cmd[1], fz]
                data.xfrc_applied[bid[i], 3:] = -p.k_ang * data.qvel[vadr[i] + 3:vadr[i] + 6]
            mujoco.mj_step(model, data)
            vel_new = np.array([data.qvel[a:a + 2] for a in vadr])
            speeds = np.linalg.norm(vel_new, axis=1)
            alt_err = max(abs(data.qpos[a + 2] - p.z_ref) for a in qadr)
            log["max_alt_err"] = max(log["max_alt_err"], alt_err)

        pos = np.array([data.qpos[a:a + 2] for a in qadr])
        d = [np.linalg.norm(pos[i] - pos[j]) for i in range(p.n) for j in range(i + 1, p.n)]
        log["t"][k] = k * p.dt
        log["min_dist"][k] = min(d)
        log["mean_speed"][k] = speeds.mean()
        log["pos"][k] = pos
        log["target"][k] = r_tgt

        if view is not None:
            if not view.is_running():
                break
            view.sync()
        if renderer is not None and data.time >= next_frame:
            cam.lookat[:] = [*pos.mean(axis=0), p.z_ref]
            renderer.update_scene(data, cam)
            frames.append(renderer.render())
            next_frame += 1 / 30

    if view is not None:
        view.close()
    if renderer is not None and frames:
        import imageio.v2 as imageio
        imageio.mimsave(video_path, frames, fps=30)

    log["sat_frac"] = sat_steps / (K * p.n)
    log["mode"] = mode
    return log


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def summary(logK, logD, p: Params):
    i01 = int(round(0.1 / p.dt))
    late = logK["t"] > p.T - 5
    rows = [
        ("Minimum inter-agent distance (m)", logK["min_dist"].min(), logD["min_dist"].min()),
        ("Final inter-agent distance (m)", logK["min_dist"][-1], logD["min_dist"][-1]),
        ("Mean speed at t = 0.1 s (m/s)", logK["mean_speed"][i01], logD["mean_speed"][i01]),
        ("Mean speed, last 5 s (m/s)", logK["mean_speed"][late].mean(), logD["mean_speed"][late].mean()),
    ]
    print(f"\n{'':34s} {'kinematic':>12s} {'dynamics':>12s}")
    for name, a, b in rows:
        print(f"{name:34s} {a:12.3f} {b:12.3f}")
    print(f"{'Thrust limit active (agent-steps)':34s} {'-':>12s} {100 * logD['sat_frac']:11.1f}%")
    print(f"{'Max altitude error (m)':34s} {'-':>12s} {logD['max_alt_err']:12.4f}")


def plot(logK, logD, p: Params, path: str):
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    for a, L, title in ((ax[0, 0], logK, "Kinematic"), (ax[0, 1], logD, "Dynamics (MuJoCo)")):
        for i in range(p.n):
            a.plot(L["pos"][:, i, 0], L["pos"][:, i, 1], lw=1.2)
        a.plot(L["target"][:, 0], L["target"][:, 1], "k--", lw=1)
        a.plot(p.pos0[:, 0], p.pos0[:, 1], "ko")
        a.set_aspect("equal")
        a.grid(True)
        a.set(xlabel="x (m)", ylabel="y (m)", title=f"{title} trajectories")
    ax[1, 0].plot(logK["t"], logK["min_dist"], label="kinematic")
    ax[1, 0].plot(logD["t"], logD["min_dist"], label="dynamics")
    ax[1, 0].axhline(p.r_sep, color="k", ls=":", label="r_sep")
    ax[1, 0].set(xlabel="t (s)", ylabel="min distance (m)", title="Minimum inter-agent distance")
    ax[1, 1].plot(logK["t"], logK["mean_speed"], label="kinematic")
    ax[1, 1].plot(logD["t"], logD["mean_speed"], label="dynamics")
    ax[1, 1].set(xlabel="t (s)", ylabel="mean speed (m/s)", title="Mean agent speed")
    for a in ax[1]:
        a.grid(True)
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def save_csv(logK, logD, path: str):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "min_dist_kin", "min_dist_dyn", "mean_speed_kin", "mean_speed_dyn"])
        for k in range(len(logK["t"])):
            w.writerow([f"{logK['t'][k]:.3f}", f"{logK['min_dist'][k]:.4f}", f"{logD['min_dist'][k]:.4f}",
                        f"{logK['mean_speed'][k]:.4f}", f"{logD['mean_speed'][k]:.4f}"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--viewer", action="store_true", help="watch the dynamics run in the MuJoCo viewer")
    ap.add_argument("--video", action="store_true", help="record the dynamics run to MP4")
    ap.add_argument("--spheres", action="store_true", help="draw agents as spheres instead of the Skydio X2 mesh")
    ap.add_argument("--out-dir", default="out")
    args = ap.parse_args()

    p = Params()
    os.makedirs(args.out_dir, exist_ok=True)
    logK = simulate(p, "kinematic")
    logD = simulate(p, "dynamics", viewer=args.viewer,
                    video_path=os.path.join(args.out_dir, "swarm_dynamics.mp4") if args.video else None,
                    drone_mesh=not args.spheres)
    summary(logK, logD, p)
    plot(logK, logD, p, os.path.join(args.out_dir, "results.png"))
    save_csv(logK, logD, os.path.join(args.out_dir, "metrics.csv"))
    print(f"\nSaved results to {args.out_dir}/")


if __name__ == "__main__":
    main()
