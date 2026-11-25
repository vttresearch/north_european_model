* =============================================================================
* --- mod-storage-tracker: the price of being outside the band -------------------------
* =============================================================================
* Read inside q_obj by inc/2c_objective.gms. Weighed as core weighs its fixed state
* dummies: no step length, since v_trk_below and v_trk_above are a state, not a rate.
* In v_obj only: no r_cost_* table counts it.
* =============================================================================

    + sum(trk_step(grid, node, s, f, t),
        + p_sft_probability(s, f, t)
        * p_s_discountFactor(s)
        * p_t_horizonDiscountFactor(t)
        * p_trk_cost
        * [ + v_trk_below(grid, node, s, f, t)
            + v_trk_above(grid, node, s, f, t)
            ]
        )
