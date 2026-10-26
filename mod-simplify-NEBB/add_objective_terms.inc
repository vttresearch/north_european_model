* =============================================================================
* --- mod-simplify-NEBB: costs of the units on v_act_msn ----------------------------
* =============================================================================
* Read inside q_obj by inc/2c_objective.gms. changes_loop.inc takes the units on
* v_act_msn out of gnu_vomCost during each solve, and so out of core's first cost
* term; this is that term over msn_gnuCost, with msn_coef * v_act_msn where core has
* v_gen. Ramp costs stay in core: they are on v_genRampUp and v_genRampDown,
* which q_genRamp_msn still defines. See README.md.
*
* The cost term is copied from inc/2c_objective.gms as of Backbone 832282fd
* (2026-10-23).
* =============================================================================

    // unit vomCosts, fuel costs, emission costs of units on v_act_msn (never delayed)
    + sum(msn_gnuCost(grid, node, unit),
        + sum(usft(unit, s, f, t),              // sum over usft to watch for certain special cases where unit is not active in each sft
            + p_sft_probability(s, f, t)        // sft probability
            * p_s_discountFactor(s)             // Discount costs
            * p_t_horizonDiscountFactor(t)      // Discount by distance to solve
            * p_stepLength(t)                   // time step length
            // Unit generation, msn_coef * v_act_msn for v_gen
            * [ - msn_coef(grid, node, unit)${gnu_input(grid, node, unit)} // negative sign for input, because v_gen is negative for input
                + msn_coef(grid, node, unit)${gnu_output(grid, node, unit)}
                ]
            * v_act_msn(unit, s, f, t)
            * [ // Unit vomCosts
                + p_vomCost(grid, node, unit, 'price')$p_vomCost(grid, node, unit, 'useConstant')
                + ts_vomCost_(grid, node, unit, t)$p_vomCost(grid, node, unit, 'useTimeseries')
                + p_vomCostNew(grid, node, unit, f, 'price')$p_vomCostNew(grid, node, unit, f, 'useConstant')
                + ts_vomCostNew_(grid, node, unit, f, t)$p_vomCostNew(grid, node, unit, f, 'useTimeseries')
                // hurdle rate, not a real cost. Kept out of p_vomCost so that it
                // stays out of the cost results, see 4b_outputInvariant.gms.
                + p_gnu(grid, node, unit, 'profitMargin')$gnu_profitMargin(grid, node, unit)
               ]
            ) // END sum(usft)
        ) // END sum(msn_gnuCost)
