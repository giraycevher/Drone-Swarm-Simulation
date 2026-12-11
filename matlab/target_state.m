function [r_tgt, v_tgt] = target_state(t, p)
%TARGET_STATE Position and velocity of the moving target at time t.
%   The target waits at the origin until p.t_move, then moves along +x
%   at constant speed p.v_target.

if t < p.t_move
    r_tgt = [0 0];
    v_tgt = [0 0];
else
    v_tgt = [p.v_target 0];
    r_tgt = v_tgt * (t - p.t_move);
end
end
