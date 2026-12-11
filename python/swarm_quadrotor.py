"""Drone swarm with full quadrotor dynamics in MuJoCo.

Same swarm layer as swarm_mujoco.py (separation + cohesion + target tracking
-> desired velocity per agent), but each agent is now a Skydio X2 rigid body
that can only be moved through its four rotor thrusts. The body has to tilt to
accelerate sideways, so the swarm command passes through a cascade:

    swarm layer      v_des                                   (same law as before)
    velocity loop    a_cmd = sat(k_vel (v_des - v)),  a_z from altitude PD
                     (k_vel = 3 1/s here vs 15 in the point-mass model, see QuadParams)
    thrust vector    F_des = m (a_cmd + g e_z)
                     T     = F_des . b3            (collective thrust)
                     b3_d  = F_des / |F_des|       (desired body z axis, yaw = 0)
    attitude loop    e_R   = 1/2 vee(R_d^T R - R^T R_d)
                     tau   = J (-wn^2 e_R - 2 zeta wn omega) + omega x J omega
    mixer            [T, tau_x, tau_y, tau_z] -> four rotor thrusts, clipped to [0, f_max]

The attitude law is the geometric SO(3) controller of Lee, Leok and McClamroch
(2010). Rotor geometry, masses and the yaw-torque coefficient come from the
MuJoCo Menagerie Skydio X2 model.

Usage:
  python swarm_quadrotor.py               # run, save plot + CSV, compare with the point-mass model
  python swarm_quadrotor.py --viewer      # watch it live
  python swarm_quadrotor.py --video       # record out_quad/swarm_quadrotor.mp4
"""

import argparse
import csv
import os
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from swarm_mujoco import ASSET_DIR, Params, desired_velocity, simulate as simulate_point_mass, target_state

# Skydio X2 rotor layout (body frame, m) and yaw-torque coefficient (N m per N of thrust),
# taken from mujoco_menagerie/skydio_x2/x2.xml
ROTOR_POS = np.array([[-0.14, -0.18, 0.05],
                      [-0.14,  0.18, 0.05],
                      [ 0.14,  0.18, 0.08],
                      [ 0.14, -0.18, 0.08]])
YAW_COEF = np.array([-0.0201, 0.0201, -0.0201, 0.0201])


@dataclass
class QuadParams:
    f_max: float = 13.0      # max thrust per rotor [N] (Menagerie ctrlrange)
    k_vel: float = 3.0       # velocity-loop bandwidth [1/s]. The point-mass model uses 15, but here the
                             # velocity loop sits on top of the attitude loop (20 rad/s) and must be
                             # several times slower than it, or the two loops interact and oscillate.
    wn_att: float = 20.0     # attitude loop natural frequency [rad/s]
    zeta_att: float = 0.9    # attitude loop damping ratio
    wn_yaw: float = 3.0      # yaw is slower: the yaw torque per newton of thrust is small
    max_tilt_deg: float = 35.0


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(p: Params) -> mujoco.MjModel:
    colors = ["0.2 0.4 0.9 1", "0.9 0.4 0.2 1", "0.2 0.7 0.3 1", "0.6 0.3 0.8 1"]
    bodies, actuators = [], []
    for i in range(p.n):
        x, y = p.pos0[i]
        sites = "".join(
            f'<site name="thrust_{i}_{r}" pos="{ROTOR_POS[r, 0]} {ROTOR_POS[r, 1]} {ROTOR_POS[r, 2]}"/>'
            for r in range(4))
        rotors = "".join(
            f'<geom type="ellipsoid" size=".13 .13 .01" pos="{ROTOR_POS[r, 0]} {ROTOR_POS[r, 1]} {ROTOR_POS[r, 2]}" '
            f'mass=".25" rgba="0 0 0 0" contype="0" conaffinity="0"/>'
            for r in range(4))
        bodies.append(f"""
        <body name="agent_{i}" pos="{x} {y} {p.z_ref}">
          <freejoint/>
          <geom type="mesh" mesh="x2" material="x2" quat="0 0 1 1" mass="0" contype="0" conaffinity="0"/>
          <geom type="cylinder" size="0.12 0.004" pos="0 0 -0.03" mass="0" rgba="{colors[i % 4]}"
                contype="0" conaffinity="0"/>
          <geom type="box" size=".06 .027 .02" pos=".04 0 .02" mass="0" rgba="0 0 0 0" contype="0" conaffinity="0"/>
          <geom type="ellipsoid" size=".16 .04 .02" pos="0 0 0.02" mass=".325" rgba="0 0 0 0"
                contype="0" conaffinity="0"/>
          {rotors}
          {sites}
        </body>""")
        for r in range(4):
            actuators.append(
                f'<motor name="rotor_{i}_{r}" site="thrust_{i}_{r}" ctrlrange="0 {QuadParams.f_max}" '
                f'gear="0 0 1 0 0 {YAW_COEF[r]}"/>')

    xml = f"""
    <mujoco model="swarm_quadrotor">
      <compiler autolimits="true"/>
      <option timestep="{p.dt}" gravity="0 0 -9.81" integrator="implicitfast"/>
      <visual>
        <global offwidth="960" offheight="720"/>
        <headlight ambient="0.3 0.3 0.3" diffuse="0.3 0.3 0.3" specular="0 0 0"/>
      </visual>
      <asset>
        <texture name="grid" type="2d" builtin="checker" rgb1="0.75 0.77 0.80" rgb2="0.62 0.65 0.70"
                 width="512" height="512" mark="edge" markrgb="0.45 0.47 0.52"/>
        <material name="grid" texture="grid" texrepeat="40 40"/>
        <texture name="x2" type="2d" file="{ASSET_DIR}/X2_lowpoly_texture_SpinningProps_1024.png"/>
        <material name="x2" texture="x2"/>
        <mesh name="x2" file="{ASSET_DIR}/X2_lowpoly.obj" scale="0.01 0.01 0.01"/>
      </asset>
      <worldbody>
        <light pos="0 0 20" dir="0 0 -1" directional="true" diffuse="0.35 0.35 0.35"/>
        <geom type="plane" size="40 40 0.1" material="grid" contype="0" conaffinity="0"/>
        <site name="target" type="sphere" size="0.15" rgba="0 0 0 0.7" pos="0 0 {p.z_ref}"/>
        {''.join(bodies)}
      </worldbody>
      <actuator>
        {''.join(actuators)}
      </actuator>
    </mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------
def mixer_matrix() -> np.ndarray:
    """Maps the four rotor thrusts to [T, tau_x, tau_y, tau_z] in the body frame."""
    A = np.zeros((4, 4))
    A[0] = 1.0                      # collective thrust
    A[1] = ROTOR_POS[:, 1]          # roll  torque = sum  y_i f_i
    A[2] = -ROTOR_POS[:, 0]         # pitch torque = sum -x_i f_i
    A[3] = YAW_COEF                 # yaw torque from rotor drag
    return A


def mix(A_inv: np.ndarray, T: float, tau: np.ndarray, f_max: float):
    """Rotor thrusts from [T, tau]. Thrust, roll and pitch come first; the yaw
    torque only gets the headroom left on the rotors. Yaw authority is small
    (0.0201 N m per N of thrust), so an unlimited yaw command would saturate
    the rotors and corrupt roll and pitch. Returns (f, saturated_flag)."""
    f = A_inv @ np.array([T, tau[0], tau[1], 0.0])
    saturated = bool(np.any(f < 0) or np.any(f > f_max))
    if saturated:                      # scale roll/pitch down around the collective thrust
        f0 = A_inv @ np.array([T, 0.0, 0.0, 0.0])
        df = f - f0
        s = 1.0
        for i in range(4):
            if df[i] > 1e-12:
                s = min(s, (f_max - f0[i]) / df[i])
            elif df[i] < -1e-12:
                s = min(s, (0.0 - f0[i]) / df[i])
        f = f0 + max(s, 0.0) * df
    dy = A_inv @ np.array([0.0, 0.0, 0.0, tau[2]])
    s = 1.0
    for i in range(4):
        if dy[i] > 1e-12:
            s = min(s, (f_max - f[i]) / dy[i])
        elif dy[i] < -1e-12:
            s = min(s, (0.0 - f[i]) / dy[i])
    f = f + max(min(s, 1.0), 0.0) * dy
    return np.clip(f, 0.0, f_max), saturated


def vee(S: np.ndarray) -> np.ndarray:
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def quat_to_R(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def attitude_setpoint(F_des: np.ndarray, max_tilt: float) -> np.ndarray:
    """Desired rotation with body z along F_des (tilt-limited) and zero yaw."""
    b3 = F_des / np.linalg.norm(F_des)
    tilt = np.arccos(np.clip(b3[2], -1, 1))
    if tilt > max_tilt:                     # keep the horizontal direction, limit the angle
        h = b3[:2] / max(np.linalg.norm(b3[:2]), 1e-9)
        b3 = np.array([h[0] * np.sin(max_tilt), h[1] * np.sin(max_tilt), np.cos(max_tilt)])
    b1c = np.array([1.0, 0.0, 0.0])
    b2 = np.cross(b3, b1c)
    b2 /= np.linalg.norm(b2)
    b1 = np.cross(b2, b3)
    return np.column_stack([b1, b2, b3])


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def simulate(p: Params, q: QuadParams, viewer=False, video_path=None):
    model = build_model(p)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    bid = [model.body(f"agent_{i}").id for i in range(p.n)]
    qadr = [model.jnt_qposadr[model.body_jntadr[b]] for b in bid]
    vadr = [model.jnt_dofadr[model.body_jntadr[b]] for b in bid]
    aid = [[model.actuator(f"rotor_{i}_{r}").id for r in range(4)] for i in range(p.n)]
    sid = model.site("target").id

    g = -model.opt.gravity[2]
    mass = model.body_subtreemass[bid[0]]
    # MuJoCo stores the inertia as principal moments in a rotated frame (body_iquat);
    # rotate it into the body frame: J_body = R_i diag(I) R_i^T
    R_i = quat_to_R(model.body_iquat[bid[0]])
    J = R_i @ np.diag(model.body_inertia[bid[0]]) @ R_i.T
    A_inv = np.linalg.inv(mixer_matrix())
    max_tilt = np.deg2rad(q.max_tilt_deg)
    wn = np.array([q.wn_att, q.wn_att, q.wn_yaw])

    K = int(round(p.T / p.dt))
    log = {k: np.zeros(K) for k in ("t", "min_dist", "mean_speed", "max_tilt_deg", "max_rotor_N")}
    log["pos"] = np.zeros((K, p.n, 2))
    log["target"] = np.zeros((K, 2))
    log.update(mass=mass, J=np.diag(J), rotor_sat=0, max_alt_err=0.0)

    view = None
    if viewer:
        from mujoco import viewer as mj_viewer
        view = mj_viewer.launch_passive(model, data)
    renderer, frames, next_frame = None, [], 0.0
    if video_path:
        renderer = mujoco.Renderer(model, 720, 960)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.elevation, cam.distance = -30, 6

    for k in range(K):
        t = data.time
        pos = np.array([data.qpos[a:a + 2] for a in qadr])
        vel = np.array([data.qvel[a:a + 2] for a in vadr])
        r_tgt, v_tgt = target_state(t, p)
        model.site_pos[sid][:2] = r_tgt
        v_des = desired_velocity(pos, r_tgt, v_tgt, p)

        tilts = []
        for i in range(p.n):
            qa, va = qadr[i], vadr[i]
            z, vz = data.qpos[qa + 2], data.qvel[va + 2]
            R = quat_to_R(data.qpos[qa + 3:qa + 7])
            omega = data.qvel[va + 3:va + 6]        # body-frame angular velocity (free joint)

            # velocity loop (same law as the point-mass model, slower gain) + altitude PD
            a_xy = q.k_vel * (v_des[i] - vel[i])
            an = np.linalg.norm(a_xy)
            if an > p.a_max:
                a_xy *= p.a_max / an
            a_z = p.kp_z * (p.z_ref - z) - p.kd_z * vz
            F_des = mass * np.array([a_xy[0], a_xy[1], a_z + g])

            # thrust and attitude
            R_d = attitude_setpoint(F_des, max_tilt)
            T = max(F_des @ R[:, 2], 0.0)
            e_R = 0.5 * vee(R_d.T @ R - R.T @ R_d)
            tau = J @ (-wn ** 2 * e_R - 2 * q.zeta_att * wn * omega) + np.cross(omega, J @ omega)

            # mixer with yaw de-prioritised
            f, saturated = mix(A_inv, T, tau, q.f_max)
            log["rotor_sat"] += saturated
            data.ctrl[aid[i]] = f
            tilts.append(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))

        mujoco.mj_step(model, data)

        pos = np.array([data.qpos[a:a + 2] for a in qadr])
        vel = np.array([data.qvel[a:a + 2] for a in vadr])
        d = [np.linalg.norm(pos[i] - pos[j]) for i in range(p.n) for j in range(i + 1, p.n)]
        log["t"][k] = k * p.dt
        log["min_dist"][k] = min(d)
        log["mean_speed"][k] = np.linalg.norm(vel, axis=1).mean()
        log["max_tilt_deg"][k] = max(tilts)
        log["max_rotor_N"][k] = data.ctrl.max()
        log["pos"][k] = pos
        log["target"][k] = r_tgt
        log["max_alt_err"] = max(log["max_alt_err"], max(abs(data.qpos[a + 2] - p.z_ref) for a in qadr))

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
    log["rotor_sat_frac"] = log["rotor_sat"] / (K * p.n)
    return log


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out-dir", default="out_quad")
    args = ap.parse_args()

    p, q = Params(), QuadParams()
    os.makedirs(args.out_dir, exist_ok=True)
    logQ = simulate(p, q, viewer=args.viewer,
                    video_path=os.path.join(args.out_dir, "swarm_quadrotor.mp4") if args.video else None)
    logP = simulate_point_mass(p, "dynamics")

    i01 = int(round(0.1 / p.dt))
    late = logQ["t"] > p.T - 5
    print(f"\nQuadrotor mass {logQ['mass']:.3f} kg, principal inertia {np.round(logQ['J'], 4)} kg m^2")
    print(f"Hover thrust per rotor {logQ['mass'] * 9.81 / 4:.2f} N (limit {q.f_max:.0f} N)\n")
    print(f"{'':34s} {'point mass':>12s} {'quadrotor':>12s}")
    for name, a, b in [
        ("Minimum inter-agent distance (m)", logP["min_dist"].min(), logQ["min_dist"].min()),
        ("Final inter-agent distance (m)", logP["min_dist"][-1], logQ["min_dist"][-1]),
        ("Mean speed at t = 0.1 s (m/s)", logP["mean_speed"][i01], logQ["mean_speed"][i01]),
        ("Mean speed, last 5 s (m/s)", logP["mean_speed"][late].mean(), logQ["mean_speed"][late].mean()),
        ("Max altitude error (m)", logP["max_alt_err"], logQ["max_alt_err"]),
    ]:
        print(f"{name:34s} {a:12.3f} {b:12.3f}")
    print(f"{'Max tilt angle (deg)':34s} {'-':>12s} {logQ['max_tilt_deg'].max():12.1f}")
    print(f"{'Max rotor thrust (N)':34s} {'-':>12s} {logQ['max_rotor_N'].max():12.2f}")
    print(f"{'Rotor limits active (agent-steps)':34s} {'-':>12s} {100 * logQ['rotor_sat_frac']:11.1f}%")

    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    for i in range(p.n):
        ax[0, 0].plot(logQ["pos"][:, i, 0], logQ["pos"][:, i, 1], lw=1.2)
    ax[0, 0].plot(logQ["target"][:, 0], logQ["target"][:, 1], "k--", lw=1)
    ax[0, 0].set(xlabel="x (m)", ylabel="y (m)", title="Quadrotor trajectories")
    ax[0, 0].set_aspect("equal")
    ax[0, 1].plot(logQ["t"], logQ["max_tilt_deg"], label="max tilt (deg)")
    ax[0, 1].plot(logQ["t"], logQ["max_rotor_N"], label="max rotor thrust (N)")
    ax[0, 1].axhline(q.f_max, color="k", ls=":", lw=1)
    ax[0, 1].set(xlabel="t (s)", title="Tilt and rotor thrust")
    ax[1, 0].plot(logP["t"], logP["min_dist"], label="point mass")
    ax[1, 0].plot(logQ["t"], logQ["min_dist"], label="quadrotor")
    ax[1, 0].axhline(p.r_sep, color="k", ls=":", label="r_sep")
    ax[1, 0].set(xlabel="t (s)", ylabel="min distance (m)", title="Minimum inter-agent distance")
    ax[1, 1].plot(logP["t"], logP["mean_speed"], label="point mass")
    ax[1, 1].plot(logQ["t"], logQ["mean_speed"], label="quadrotor")
    ax[1, 1].set(xlabel="t (s)", ylabel="mean speed (m/s)", title="Mean agent speed")
    for a in ax.flat:
        a.grid(True)
        if a is not ax[0, 0]:
            a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "results_quadrotor.png"), dpi=110)

    with open(os.path.join(args.out_dir, "metrics_quadrotor.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "min_dist", "mean_speed", "max_tilt_deg", "max_rotor_N"])
        for k in range(len(logQ["t"])):
            w.writerow([f"{logQ['t'][k]:.3f}", f"{logQ['min_dist'][k]:.4f}", f"{logQ['mean_speed'][k]:.4f}",
                        f"{logQ['max_tilt_deg'][k]:.2f}", f"{logQ['max_rotor_N'][k]:.3f}"])
    print(f"\nSaved results to {args.out_dir}/")


if __name__ == "__main__":
    main()
