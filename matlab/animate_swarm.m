function animate_swarm(log, p, gif_file)
%ANIMATE_SWARM Play back a run; optionally save it as a GIF.
%   animate_swarm(log, p)              % play only
%   animate_swarm(log, p, 'out.gif')   % play and save

if nargin < 3
    gif_file = '';
end

fps   = 20;
step  = max(1, round(1/(fps*p.dt)));
idx   = 1:step:numel(log.t);
allx  = squeeze(log.pos(:,1,:));
ally  = squeeze(log.pos(:,2,:));
lims  = [min(allx(:))-1, max(allx(:))+1, min(ally(:))-1, max(ally(:))+1];

fig = figure('Color', 'w', 'Name', ['Swarm animation (' log.mode ')']);
for n = 1:numel(idx)
    k = idx(n);
    clf; hold on; grid on; axis equal; axis(lims);
    plot(log.target(1:k,1), log.target(1:k,2), 'k--');
    plot(log.target(k,1), log.target(k,2), 'kx', 'MarkerSize', 12, 'LineWidth', 2);
    for i = 1:p.N
        plot(squeeze(log.pos(i,1,1:k)), squeeze(log.pos(i,2,1:k)), '-', 'Color', [0.7 0.7 0.7]);
        plot(log.pos(i,1,k), log.pos(i,2,k), 'o', 'MarkerSize', 9, 'MarkerFaceColor', 'b');
    end
    title(sprintf('%s   t = %.1f s   min dist = %.2f m', log.mode, log.t(k), log.min_dist(k)));
    xlabel('x (m)'); ylabel('y (m)');
    drawnow;

    if ~isempty(gif_file)
        frame = getframe(fig);
        [im, map] = rgb2ind(frame2im(frame), 256);
        if n == 1
            imwrite(im, map, gif_file, 'gif', 'LoopCount', inf, 'DelayTime', 1/fps);
        else
            imwrite(im, map, gif_file, 'gif', 'WriteMode', 'append', 'DelayTime', 1/fps);
        end
    end
end
end
