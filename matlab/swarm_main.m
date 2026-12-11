%% Drone swarm: kinematic vs dynamics comparison
% Runs the same 4-agent swarm (separation + cohesion + moving-target
% tracking) twice with identical parameters:
%   1) kinematic : velocity follows the command instantly
%   2) dynamics  : point-mass agents with a velocity loop and thrust limit
% and compares minimum inter-agent distance and speed.
%
% Requires base MATLAB only (no toolboxes). Run from the matlab/ folder.

clear; clc; close all;

p = swarm_params();

logK = swarm_simulate(p, 'kinematic');
logD = swarm_simulate(p, 'dynamics');

plot_swarm_results(logK, logD, p);

% Summary
fprintf('\n%-34s %12s %12s\n', '', 'kinematic', 'dynamics');
fprintf('%-34s %12.3f %12.3f\n', 'Minimum inter-agent distance (m)', ...
        min(logK.min_dist), min(logD.min_dist));
fprintf('%-34s %12.3f %12.3f\n', 'Final inter-agent distance (m)', ...
        logK.min_dist(end), logD.min_dist(end));
i01 = round(0.1/p.dt);
fprintf('%-34s %12.3f %12.3f\n', 'Mean speed at t = 0.1 s (m/s)', ...
        logK.mean_speed(i01), logD.mean_speed(i01));
late = logK.t > p.T - 5;
fprintf('%-34s %12.3f %12.3f\n', 'Mean speed, last 5 s (m/s)', ...
        mean(logK.mean_speed(late)), mean(logD.mean_speed(late)));
fprintf('%-34s %12s %11.1f%%\n', 'Thrust limit active (agent-steps)', '-', ...
        100*logD.sat_steps/(p.N*numel(logD.t)));
fprintf('\nVelocity-loop time constant tau = m/k_vel = %.3f s\n', p.m/p.k_vel);

% Optional animation (set to true to watch; second argument saves a GIF)
if false
    animate_swarm(logD, p, 'swarm_dynamics.gif');
end
