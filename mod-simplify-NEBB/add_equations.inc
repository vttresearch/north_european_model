* mod-simplify-NEBB: the equations that replace q_balance, q_minGen and q_genRamp, see add_constraints.inc
    q_balance_msn(grid, node, s, f, t) "q_balance for every node not balanced over 24 h blocks, with v_act_msn for the units on it"
    q_balanceAgg_msn(grid, node, s, f, t) "Balance of a hydro storage over a 24 h block"
    q_minGen_msn(grid, node, unit, s, f, t) "q_minGen, with v_act_msn for the units on it"
    q_genRamp_msn(grid, node, unit, s, f, t) "q_genRamp, with v_act_msn for the units on it"
