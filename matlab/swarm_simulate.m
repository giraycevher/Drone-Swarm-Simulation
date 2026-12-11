function log = swarm_simulate(p, mode)
%SWARM_SIMULATE Run the swarm in 'kinematic' or 'dynamics' mode.
%
%   kinematic : each agent's velocity is set equal to its desired velocity
%               at every step (no inertia, instant response).
%   dynamics  : each agent is a point mass driven by a velocity loop,
%                   m * dv/dt = k_vel * (v_des - v),
%               with the acceleration limited to p.a_max (thrust limit).
%               Gravity is assumed to be cancelled by the vertical thrust.
%               For constant v_des the speed error decays as
%               exp(-t/tau), tau = m/k_vel.
%
%   Integration: semi-implicit Euler (velocity first, then position).
%
%   log fields: t, pos (N x 2 x K), vel, min_dist, mean_speed, sat_steps

if ~any(strcmp(mode, {'kinematic', 'dynamics'}))
    error('mode must be ''kinematic'' or ''dynamics''');
end

K   = round(p.T / p.dt);
N   = p.N;
pos = p.pos0;
vel = zeros(N, 2);

log.mode       = mode;
log.t          = (0:K-1) * p.dt;
log.pos        = zeros(N, 2, K);
log.vel        = zeros(N, 2, K);
log.min_dist   = zeros(1, K);
log.mean_speed = zeros(1, K);
log.target     = zeros(K, 2);
log.sat_steps  = 0;            % agent-steps where the thrust limit was active

for k = 1:K
    t = log.t(k);
    [r_tgt, v_tgt] = target_state(t, p);
    v_des = desired_velocity(pos, r_tgt, v_tgt, p);

    if strcmp(mode, 'kinematic')
        vel = v_des;
    else
        a = p.k_vel * (v_des - vel) / p.m;
        for i = 1:N
            an = norm(a(i,:));
            if an > p.a_max
                a(i,:) = a(i,:) * p.a_max/an;
                log.sat_steps = log.sat_steps + 1;
            end
        end
        vel = vel + a * p.dt;
    end
    pos = pos + vel * p.dt;

    % Logging
    log.pos(:,:,k)  = pos;
    log.vel(:,:,k)  = vel;
    log.target(k,:) = r_tgt;
    dmin = inf;
    for i = 1:N-1
        for j = i+1:N
            dmin = min(dmin, norm(pos(i,:) - pos(j,:)));
        end
    end
    log.min_dist(k)   = dmin;
    log.mean_speed(k) = mean(sqrt(sum(vel.^2, 2)));
end
end
