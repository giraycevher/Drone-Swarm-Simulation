# Drone Swarm Simulation: Kinematic vs Dynamics

A small 4-agent swarm that gathers around a target and then follows it when it starts to move. The same behaviour law (separation, cohesion and target tracking) runs in two modes with identical parameters, so the effect of adding inertia and a thrust limit can be seen directly:

- **Kinematic:** each agent's velocity is set to the commanded velocity at every step.
- **Dynamics:** each agent is a point mass driven by a velocity loop with an acceleration limit.

The MATLAB version is in [`matlab/`](matlab). It needs base MATLAB only (no toolboxes). An earlier Python/MuJoCo version of the same idea will be added to `python/`.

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

## Results

Output of `swarm_main.m` with the default parameters in `swarm_params.m`:

| | Kinematic | Dynamics |
|---|---|---|
| Minimum inter-agent distance | 1.651 m | 1.638 m |
| Final inter-agent distance | 1.651 m | 1.651 m |
| Mean speed at t = 0.1 s | 1.961 m/s | 0.600 m/s |
| Mean speed, last 5 s | 1.000 m/s | 1.000 m/s |
| Thrust limit active | – | 1.5% of agent-steps |

What the comparison shows:

- Both modes avoid collisions and settle at the same spacing, which is set by the balance between separation and cohesion, not by the agent dynamics.
- In kinematic mode the speed jumps to the command instantly. In dynamics mode the first 0.1 s is limited by thrust, not by the velocity loop: the agents start ~2 m/s away from their command, so `k_vel/m · 2 = 30 m/s²` is clipped to `a_max = 6 m/s²`, and the speed after 0.1 s is `6 × 0.1 = 0.6 m/s`, as in the table. The speed also briefly overshoots 1 m/s when the target starts moving at t = 5 s.
- Because of the lag, the dynamic agents get slightly closer during the gathering phase (1.638 m vs 1.651 m). With this tuning the difference is small, but it is the effect that grows when the velocity loop is slow compared with the separation term.

Limitations: point masses instead of a quadrotor model, four agents, one scenario, no sensing delay or noise.

## How to run

```matlab
cd matlab
swarm_main            % runs both modes, plots the results and prints the table
```

To watch or save an animation, set the `if false` block at the end of `swarm_main.m` to `true`. Parameters are in `swarm_params.m`.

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
docs/
└── results.png            # result figure (rendered with GNU Octave)
```

## License

MIT
