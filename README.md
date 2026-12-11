# Drone Swarm Simulation: Kinematic vs Dynamics

A small 4-agent swarm that gathers around a target and then follows it when it starts to move. The same behaviour law (separation, cohesion and target tracking) runs in two modes with identical parameters, so the effect of adding inertia and a thrust limit can be seen directly:

- **Kinematic:** each agent's velocity is set to the commanded velocity at every step.
- **Dynamics:** each agent is a point mass driven by a velocity loop with an acceleration limit.

There are two independent implementations of the same model:

- [`matlab/`](matlab): base MATLAB only, no toolboxes.
- [`python/`](python): MuJoCo, where in dynamics mode each agent is a free rigid body under gravity and the commands are applied as forces.

Both give the same results (see [Results](#results)), which serves as a cross-check of each implementation.

<p align="center"><img src="docs/swarm_dynamics.gif" width="480" alt="MuJoCo dynamics run"/></p>

![Results](docs/results.png)

## Model

Agents fly at a fixed altitude, so the motion is planar. For agent *i* with position **r**ᵢ, swarm centroid **c**, target position **r**ₜ and target velocity **v**ₜ, the commanded velocity is

```
v_des,i = k_sep · Σⱼ (rᵢ − rⱼ)/dᵢⱼ · (r_sep − dᵢⱼ)/r_sep     for dᵢⱼ < r_sep     (separation)
        + k_coh · (c − rᵢ)                                                    (cohesion)
        + k_tgt · (rₜ − c) + vₜ                                               (target tracking)
```

saturated to `v_max`. The separation term is zero at `d = r_sep` and grows linearly as two agents get closer. The target term moves the centroid onto the target and feeds forward the target velocity, so in steady state every agent flies at the target speed.

**Dynamics mode.** Each agent follows

```
m · dv/dt = k_vel · (v_des − v),   |dv/dt| ≤ a_max
```

with gravity assumed to be cancelled by vertical thrust. For a constant command the speed error decays as `exp(−t/τ)` with `τ = m/k_vel`. With `m = 1 kg` and `k_vel = 15` this gives `τ ≈ 0.067 s`, so the velocity reaches about 78% of a step command after 0.1 s and 95% after 0.2 s (when the thrust limit is not active).

Integration is semi-implicit Euler with `dt = 2 ms`.

**MuJoCo version.** In dynamics mode the agents are 1 kg free bodies under gravity. The horizontal force is `m · a_cmd` from the law above, the vertical force is `m·g` plus a PD altitude hold, and a small damping torque keeps the bodies from spinning. Forces are applied through `data.xfrc_applied` and integrated by MuJoCo. Collisions are disabled, so the spacing comes only from the swarm law.

The drones are drawn with the Skydio X2 mesh from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/skydio_x2) (Apache-2.0). The mesh is visual only: each agent's 1 kg mass comes from an invisible sphere, so the dynamics are the same with or without it (`--spheres` draws plain spheres instead).

## Results

Default parameters, both implementations:

| | Kinematic (MATLAB) | Kinematic (MuJoCo) | Dynamics (MATLAB) | Dynamics (MuJoCo) |
|---|---|---|---|---|
| Minimum inter-agent distance | 1.651 m | 1.651 m | 1.638 m | 1.638 m |
| Final inter-agent distance | 1.651 m | 1.651 m | 1.651 m | 1.651 m |
| Mean speed at t = 0.1 s | 1.961 m/s | 1.960 m/s | 0.600 m/s | 0.612 m/s |
| Mean speed, last 5 s | 1.000 m/s | 1.000 m/s | 1.000 m/s | 1.000 m/s |
| Thrust limit active | – | – | 1.5% | 1.5% |

The small difference at t = 0.1 s is a one-step offset in how the two scripts log time (`a_max · dt = 6 × 0.002 = 0.012 m/s`). The MuJoCo altitude hold keeps every agent within 0.1 mm of the 2 m flight altitude.

What the comparison shows:

- Both modes avoid collisions and settle at the same spacing, which is set by the balance between separation and cohesion, not by the agent dynamics.
- In kinematic mode the speed jumps to the command instantly. In dynamics mode the first 0.1 s is limited by thrust, not by the velocity loop: the agents start ~2 m/s away from their command, so `k_vel/m · 2 = 30 m/s²` is clipped to `a_max = 6 m/s²`, and the speed after 0.1 s is `6 × 0.1 = 0.6 m/s`, as in the table. The speed also briefly overshoots 1 m/s when the target starts moving at t = 5 s.
- Because of the lag, the dynamic agents get slightly closer during the gathering phase (1.638 m vs 1.651 m). With this tuning the difference is small, but it is the effect that grows when the velocity loop is slow compared with the separation term.

Limitations: point masses instead of a quadrotor model, four agents, one scenario, no sensing delay or noise.

## How to run

**MATLAB**

```matlab
cd matlab
swarm_main            % runs both modes, plots the results and prints the table
```

To watch or save an animation, set the `if false` block at the end of `swarm_main.m` to `true`. Parameters are in `swarm_params.m`.

**Python / MuJoCo**

```bash
cd python
pip install -r requirements.txt
python swarm_mujoco.py              # both modes, saves out/results.png and out/metrics.csv
python swarm_mujoco.py --viewer     # also watch the dynamics run in the MuJoCo viewer
python swarm_mujoco.py --video      # also record out/swarm_dynamics.mp4
python swarm_mujoco.py --spheres    # draw agents as spheres instead of the drone mesh
```

Parameters are in the `Params` dataclass at the top of `swarm_mujoco.py`.

## Files

```text
matlab/
├── swarm_main.m           # entry point: runs both modes, plots, prints summary
├── swarm_params.m         # all parameters
├── swarm_simulate.m       # simulation loop for 'kinematic' and 'dynamics'
├── desired_velocity.m     # separation + cohesion + target-tracking law
├── target_state.m         # target position and velocity over time
├── plot_swarm_results.m   # trajectories, minimum distance, mean speed
└── animate_swarm.m        # optional playback and GIF export
python/
├── swarm_mujoco.py        # MuJoCo model, both modes, plots, CSV, optional viewer/video
├── requirements.txt
└── assets/skydio_x2/      # drone mesh and texture from MuJoCo Menagerie (Apache-2.0)
docs/
├── results.png            # MATLAB result figure (rendered with GNU Octave)
├── results_python.png     # MuJoCo result figure
└── swarm_dynamics.gif     # MuJoCo dynamics run
```

## License

MIT, except `python/assets/skydio_x2/`, which comes from MuJoCo Menagerie under the Apache License 2.0 (see the LICENSE and NOTICE.md in that folder).
