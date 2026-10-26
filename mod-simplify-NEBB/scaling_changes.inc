* =============================================================================
* --- mod-simplify-NEBB: scaling ---------------------------------------------------
* =============================================================================
* Read at the top of inc/3e_solve.gms on every solve, before 3e_solve.gms
* applies core's factors. v_act_msn and the equations are cleared before every
* solve, so they take their factors here every time, as v_gen and q_balance
* take theirs below. See README.md.
* =============================================================================

// The two balances take q_balance's factors, under the same conditions, and only on the
// cells where they have rows: q_balanceAgg_msn at block ends.
if(smax(node, p_scaling_n(node)) > 1,
    q_balance_msn.scale(gn_influx(grid, node), sft(s, f, t))
        $ {not gn_state(grid, node)}
        = p_scaling_n(node) * p_stepLength(t);
    q_balance_msn.scale(gn_state(grid, node), sft(s, f, t))
        $ {not msn_gnAgg(grid, node)}
        = p_scaling_n(node);
    q_balanceAgg_msn.scale(msn_gnAgg(grid, node), msn_blockEnd(s, f, t))
        = p_scaling_n(node);
);

// v_act_msn takes the unit's v_gen factor. Left unscaled beside the scaled v_gen of the other
// units, it makes CPLEX markedly slower.
if(smax(unit, p_scaling_u(unit)) > 1,
    v_act_msn.scale(usft(msn_unit(unit), s, f, t))
        $ {p_scaling_u(unit) > 1}
        = p_scaling_u(unit);
);
