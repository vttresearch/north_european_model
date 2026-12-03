* =============================================================================
* --- mod-simplify-NEBB: results ---------------------------------------------------
* =============================================================================
* Read near the end of inc/4a_outputVariant.gms on every solve, after it has
* written the realized results and before it carries values over to the next
* solve. Units on v_act_msn have no v_gen in the problem and q_balance is out of it,
* so their flows and the marginal values are written again here. An aggregated
* storage has a state at block ends only and one spill rate per block, so every
* step of a block reports its block's state, marginal value and spill rate.
* See README.md.
* =============================================================================

// the costs of units on v_act_msn back in gnu_vomCost, for 3c_inputsLoop.gms of the next solve
gnu_vomCost(msn_gnuCost) = yes;

// their flows, for the results below and for p_rolling_gen at the end of 4a_outputVariant.gms
v_gen.l(gnusft(msn_gnu(grid, node, unit), s, f, t))
    = msn_coef(grid, node, unit) * v_act_msn.l(unit, s, f, t);

loop(s_realized(s),
    r_gen_gnuft(msn_gnu(grid, node, unit), f_realization(f), t_startp(t))
        $ { sft_realized(s, f, t) }
        = v_gen.l(grid, node, unit, s, f, t);

    r_balance_marginalValue_gnft(gn_balance(grid, node), f_realization(f), t_startp(t))
        $ { sft_realized(s, f, t) and not msn_gnAgg(grid, node) }
        = q_balance_msn.m(grid, node, s, f, t);
    r_balance_marginalValue_gnft(msn_gnAgg(grid, node), f_realization(f), t_startp(t))
        $ { sft_realized(s, f, t) }
        = q_balanceAgg_msn.m(grid, node, s, f, t + msn_endLag(s, f, t));
    r_state_gnft(msn_gnAgg(grid, node), f_realization(f), t_startp(t))
        $ { sft_realized(s, f, t) }
        = v_state.l(grid, node, s, f, t + msn_endLag(s, f, t));
    r_spill_gnft(msn_gnAgg(grid, node_spill(node)), f_realization(f), t_startp(t))
        $ { sft_realized(s, f, t) }
        = v_spill.l(grid, node, s, f, t + msn_endLag(s, f, t))
          * p_stepLength(t);
); // END loop(s_realized)

r_state_gnsft(msn_gnAgg(grid, node), sft_realized(s, f, t_startp(t)))
    = v_state.l(grid, node, s, f, t + msn_endLag(s, f, t));

// v_act_msn in the next solve's cell before its first step, as p_rolling_gen below holds v_gen
if(solveCount < SolveMaxCount,
    option clear = msn_rolling;
    loop((ms_initial(mSolve, s), ft_start(f, t)),
        msn_rolling(msn_unitRamp(unit))
            = v_act_msn.l(unit, s, f, t + [mSettings(mSolve, 't_jump') + 1 - mInterval(mSolve, 'stepsPerInterval', 'c000')]);
    );
    tmp = mSettings(mSolve, 'discard_looped_gen_below');
    msn_rolling(msn_unitRamp(unit))
        = + msn_rolling(unit) $ {not abs(msn_rolling(unit)) < tmp}
          + Eps $ {abs(msn_rolling(unit)) < tmp};
);
