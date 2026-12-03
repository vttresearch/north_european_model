* =============================================================================
* --- mod-storage-tracker: the band's equations --------------------------------------
* =============================================================================
* Read by inc/2d_constraints.gms. The state of a step is read as core reads it,
* f+df_central_t for a branch that ends on the central one. See README.md.
* =============================================================================

q_trk_floor(trk_step(grid, node, s, f, t)) ..
    + v_state(grid, node, s, f+df_central_t(f, t), t)
    + v_trk_below(grid, node, s, f, t)
    =G=
    + trk_stepMin(grid, node, s, f, t)
;

q_trk_ceiling(trk_step(grid, node, s, f, t)) ..
    + v_state(grid, node, s, f+df_central_t(f, t), t)
    - v_trk_above(grid, node, s, f, t)
    =L=
    + trk_stepMax(grid, node, s, f, t)
;
