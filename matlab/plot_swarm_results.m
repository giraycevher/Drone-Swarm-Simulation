function plot_swarm_results(logK, logD, p)
%PLOT_SWARM_RESULTS Trajectories, minimum distance and speed for both modes.

figure('Name', 'Swarm: kinematic vs dynamics', 'Color', 'w', ...
       'Position', [100 100 1100 750]);

logs   = {logK, logD};
titles = {'Kinematic', 'Dynamics'};
for m = 1:2
    subplot(2, 2, m); hold on; grid on; axis equal
    L = logs{m};
    for i = 1:p.N
        plot(squeeze(L.pos(i,1,:)), squeeze(L.pos(i,2,:)), 'LineWidth', 1.2);
    end
    plot(L.target(:,1), L.target(:,2), 'k--', 'LineWidth', 1);
    plot(p.pos0(:,1), p.pos0(:,2), 'ko', 'MarkerFaceColor', 'k');
    xlabel('x (m)'); ylabel('y (m)');
    title([titles{m} ' trajectories']);
end

subplot(2, 2, 3); hold on; grid on
plot(logK.t, logK.min_dist, 'LineWidth', 1.4);
plot(logD.t, logD.min_dist, 'LineWidth', 1.4);
yline_manual(p.r_sep, p.T);
xlabel('t (s)'); ylabel('min distance (m)');
title('Minimum inter-agent distance');
legend('kinematic', 'dynamics', 'r_{sep}', 'Location', 'best');

subplot(2, 2, 4); hold on; grid on
plot(logK.t, logK.mean_speed, 'LineWidth', 1.4);
plot(logD.t, logD.mean_speed, 'LineWidth', 1.4);
xlabel('t (s)'); ylabel('mean speed (m/s)');
title('Mean agent speed');
legend('kinematic', 'dynamics', 'Location', 'best');
end

function yline_manual(y, T)
% Horizontal reference line without relying on yline (R2018b+).
plot([0 T], [y y], 'k:', 'LineWidth', 1);
end
