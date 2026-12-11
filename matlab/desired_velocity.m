function v_des = desired_velocity(pos, r_tgt, v_tgt, p)
%DESIRED_VELOCITY Boids-style desired velocity for every agent.
%
%   v_des_i = k_sep * sum_j  (r_i - r_j)/d_ij * (r_sep - d_ij)/r_sep   (d_ij < r_sep)
%           + k_coh * (c - r_i)                                           cohesion
%           + k_tgt * (r_tgt - c) + v_tgt                                 target tracking
%
%   c is the swarm centroid. The separation term grows linearly from zero at
%   d = r_sep to k_sep at d = 0 and points away from the neighbour. The
%   target term moves the centroid onto the target and feeds forward the
%   target velocity, so in steady state every agent flies at v_tgt.
%   The result is saturated to p.v_max.
%
%   pos   : N x 2 agent positions (m)
%   r_tgt : 1 x 2 target position (m)
%   v_tgt : 1 x 2 target velocity (m/s)

N = size(pos, 1);
c = mean(pos, 1);
v_des = zeros(N, 2);

for i = 1:N
    v_sep = [0 0];
    for j = 1:N
        if j == i
            continue
        end
        d_vec = pos(i,:) - pos(j,:);
        d = norm(d_vec);
        if d < p.r_sep && d > 1e-9
            v_sep = v_sep + d_vec/d * (p.r_sep - d)/p.r_sep;
        end
    end

    v = p.k_sep*v_sep + p.k_coh*(c - pos(i,:)) + p.k_tgt*(r_tgt - c) + v_tgt;

    s = norm(v);
    if s > p.v_max
        v = v * p.v_max/s;
    end
    v_des(i,:) = v;
end
end
