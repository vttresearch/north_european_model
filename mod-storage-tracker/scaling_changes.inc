* =============================================================================
* --- mod-storage-tracker: scaling --------------------------------------------------
* =============================================================================
* Read at the top of inc/3e_solve.gms on every solve. Core scales v_state by its
* node's p_scaling_n (3e_solve.gms); a storage's rows and slacks take the same.
* =============================================================================

if(smax(node, p_scaling_n(node)) > 1,
    q_trk_floor.scale(trk_step(grid, node, s, f, t)) $ {p_scaling_n(node) > 1} = p_scaling_n(node);
    q_trk_ceiling.scale(trk_step(grid, node, s, f, t)) $ {p_scaling_n(node) > 1} = p_scaling_n(node);
    v_trk_below.scale(trk_step(grid, node, s, f, t)) $ {p_scaling_n(node) > 1} = p_scaling_n(node);
    v_trk_above.scale(trk_step(grid, node, s, f, t)) $ {p_scaling_n(node) > 1} = p_scaling_n(node);
);
