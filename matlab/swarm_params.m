function p = swarm_params()
%SWARM_PARAMS Default parameters for the 4-agent swarm simulation.
%   All agents are point masses flying at a fixed altitude, so the motion
%   is planar (x-y). Units: m, s, kg.

% Swarm
p.N       = 4;                 % number of agents
p.pos0    = [-3.0 -2.0;        % initial positions [x y] (m), one row per agent
             -2.5  2.5;
              2.0 -3.0;
              3.0  1.5];

% Behaviour gains (desired-velocity law)
p.k_sep   = 6.0;               % separation gain (1/s)
p.r_sep   = 1.8;               % separation radius (m)
p.k_coh   = 0.6;               % cohesion gain (1/s)
p.k_tgt   = 0.8;               % target-tracking gain (1/s)
p.v_max   = 2.0;               % speed limit on the desired velocity (m/s)

% Dynamics mode only
p.m       = 1.0;               % agent mass (kg)
p.k_vel   = 15.0;              % velocity-loop gain (N.s/m)
p.a_max   = 6.0;               % acceleration (thrust) limit (m/s^2)

% Target: holds at the origin, then moves along +x
p.t_move   = 5.0;              % time the target starts moving (s)
p.v_target = 1.0;              % target speed (m/s)

% Integration
p.dt      = 0.002;             % time step (s)
p.T       = 25.0;              % simulation length (s)
end
