* =============================================================================
* --- mod-simplify-NEBB: the equations that replace q_balance, q_minGen, q_genRamp
* =============================================================================
* remove_constraints.inc takes q_balance, q_genRamp and q_minGen out of the
* problem. These put them back word for word, with two changes:
*  - a unit on v_act_msn (msn_unit, changes_loop.inc) enters through msn_coef * v_act_msn
*    where core has its v_gen. Its conversion row and cb row are left out in
*    changes_loop.inc, and its costs come back in add_objective_terms.inc.
*  - a hydro storage balanced over 24 h blocks (msn_gnAgg, changes.inc) has
*    q_balanceAgg_msn in place of q_balance_msn.
* See README.md.
*
* Copied from inc/2d_constraints.gms as of Backbone 832282fd (2026-10-23).
* =============================================================================

* --- q_balance_msn -------------------------------------------------------------
* every node but the aggregated hydro storages

q_balance_msn(gn_balance(grid, node), sft(s, f, t)) // Energy/power balance dynamics solved using implicit Euler discretization
    $ { not msn_gnAgg(grid, node) }
    ..

    // The left side of the equation is the change in the state (will be zero if the node doesn't have a state)
    // Unit conversion between v_state of a particular node and energy variables
    // note: defaults to 1, but can have node based values if e.g. v_state is in Kelvins and each node has a different heat storage capacity
    + p_gn(grid, node, 'energyStoredPerUnitOfState')$gn_state(grid, node)
        * [
            + v_state(grid, node, s, f+df_central_t(f, t), t)                   // The difference between current
            - v_state(grid, node, s, f+df(f, t+dt(t)), t+dt(t))               // ... and previous state of the node
            ]

    =E=

    // The right side of the equation contains all the changes converted to energy terms
    + p_stepLength(t) // Multiply with the length of the timestep to convert power into energy
        * (
            // Self discharge out of the model boundaries
            - p_gn(grid, node, 'selfDischargeLoss')$gn_state(grid, node)
                * v_state(grid, node, s, f+df_central_t(f, t), t) // The current state of the node

            // Energy diffusion from this node to neighbouring nodes
            - sum(gnn_state(grid, node, to_node),
                + p_gnn(grid, node, to_node, 'diffCoeff')
                    * v_state(grid, node, s, f+df_central_t(f, t), t)
                ) // END sum(to_node)

            // Energy diffusion from neighbouring nodes to this node
            + sum(gnn_state(grid, from_node, node),
                + p_gnn(grid, from_node, node, 'diffCoeff')
                    * v_state(grid, from_node, s, f+df_central_t(f, t), t) // Incoming diffusion based on the state of the neighbouring node
                    * (1 - p_gnn(grid, from_node, node, 'diffLosses'))
                ) // END sum(from_node)

            // Controlled energy transfer, applies when the current node is on the left side of the connection
            - sum(gn2nsft_directional(grid, node, node_, s, f, t),
                + v_transfer(grid, node, node_, s, f, t)
                + [
                    + p_gnn(grid, node_, node, 'transferLoss')${not gn2n_timeseries(grid, node_, node, 'transferLoss')}
                    + ts_gnn_(grid, node_, node, 'transferLoss', f+[df_realization(f)$(not gn_forecasts(grid, node, 'ts_gnn'))], t)${gn2n_timeseries(grid, node_, node, 'transferLoss')}
                    ] // Reduce transfer losses if transfer is from another node to this node
                    * v_transferLeftward(grid, node, node_, s, f, t)
                ) // END sum(gn2nsft_directional(node, node_))

            // Controlled energy transfer, applies when the current node is on the right side of the connection
            + sum(gn2nsft_directional(grid, node_, node, s, f, t),
                + v_transfer(grid, node_, node, s, f, t)
                - [
                    + p_gnn(grid, node_, node, 'transferLoss')${not gn2n_timeseries(grid, node_, node, 'transferLoss')}
                    + ts_gnn_(grid, node_, node, 'transferLoss', f+[df_realization(f)$(not gn_forecasts(grid, node, 'ts_gnn'))], t)${gn2n_timeseries(grid, node_, node, 'transferLoss')}
                    ] // Reduce transfer losses if transfer is from another node to this node
                    * v_transferRightward(grid, node_, node, s, f, t)
                ) // END sum(gn2nsft_directional(node_, node))

            // Interactions between the node and its units
            + sum(gnusft(grid, node, unit, s, f, t) $ {not gnu_delay(grid, node, unit) and not msn_unit(unit)},
                + v_gen(grid, node, unit, s, f, t) // Unit energy generation and consumption
                ) // END sum(gnusft)

            // mod-simplify-NEBB: the same for units on v_act_msn
            + sum(gnusft(grid, node, unit, s, f, t) $ msn_gnu(grid, node, unit),
                + msn_coef(grid, node, unit) * v_act_msn(unit, s, f, t)
                ) // END sum(gnusft)

            // Interactions between the node and its units, for units with delays
            + sum(gnusft(gnu_delay(grid, node, unit), s, f, t),
                + v_gen_delay(grid, node, unit, s, f, t) // Unit energy generation and consumption
                ) // END sum(gnu)

            // Spilling energy out of the endogenous grids in the model
            - v_spill(grid, node, s, f, t)$node_spill(node)

            // Power inflow and outflow time series to/from the node. Incoming (positive) and outgoing (negative)
            // constant (MWh/h)
            + p_gn(grid, node, 'influx')$ {gn_influx(grid, node) and not gn_influxTs(grid, node)}
            // times series (MWh/h)
            + ts_influx_(grid, node, f, t)$gn_influxTs(grid, node)

            // Dummy generation variables, for feasibility purposes
            // Note! When stateSlack is permitted, have to take caution with the penalties so that it will be used first
            + [vq_gen('increase', grid, node, s, f, t)${not dropVqGenInc_gnt(grid, node, t)}
                ]${not dropVqGenInc_gn(grid, node)}
            - [vq_gen('decrease', grid, node, s, f, t)${not dropVqGenDec_gnt(grid, node, t)}
                ]${not dropVqGenDec_gn(grid, node)}
    ) // END * p_stepLength

    // Unit start-up consumption
    - [sum(usft(unit, s, f, t)$nu_startup(node, unit),
        + sum(unitStarttype(unit, starttype),
            + p_unStartup(unit, node, starttype) // MWh/start-up
            * [ // Startup type
                + v_startup_LP(starttype, unit, s, f, t)${ usft_onlineLP(unit, s, f, t) }
                + v_startup_MIP(starttype, unit, s, f, t)${ usft_onlineMIP(unit, s, f, t) }
                ]
            ) // END sum(unitStarttype)
        ) // END sum(usft)
       ]$node_startupEnergyCost(node)

    // Unit investment energy cost (MWh). Consumes energy from input/output node by invested unitCount * unitSize * invEnergyCost
    - [sum(usft(unit, s, f, t)$ {p_gnu(grid, node, unit, 'invEnergyCost') and utAvailabilityLimits(unit, t, 'becomeAvailable')},
        + p_gnu(grid, node, unit, 'invEnergyCost')     // MWh/MW
            * p_gnu(grid, node, unit, 'unitSize')      // MW/unit
            * [
                + v_invest_LP(unit)${unit_investLP(unit)}    // number of units, LP
                + v_invest_MIP(unit)${unit_investMIP(unit)}  // number of units, MIP
                ]
        ) // END sum(usft)
       ]$node_invEnergyCost(node)
;

* --- q_balanceAgg_msn ----------------------------------------------------------
* The sum of q_balance over the steps of a 24 h block (changes_loop.inc), written
* at the block's last step. The states inside the block cancel out and only the
* one at its end remains, so the storage limits hold at block ends and not
* between them. modInit.inc refuses a node with any term q_balance has and this
* does not: self-discharge, diffusion, transfers, delayed units, start-up and
* investment energy.
*
* Spill is one variable per block, at the block's last step, at one rate over
* the block. The units, the inflow and the dummies keep every step.

q_balanceAgg_msn(gn_balance(grid, node), sft(s, f, t))
    $ { msn_gnAgg(grid, node) and msn_blockEnd(s, f, t) }
    ..

    // Change in the state from the cell before the block to the block's last step
    + p_gn(grid, node, 'energyStoredPerUnitOfState')
        * [
            + v_state(grid, node, s, f, t)
            - v_state(grid, node, s, f + df(f, t + msn_blockLag(s, f, t)), t + msn_blockLag(s, f, t))
            ]

    =E=

    // Energy in and out over every step of the block
    + sum(msn_blockStep(s, f, t, t_),
        + p_stepLength(t_)
            * (
                // Units drawing from and pumping into the storage
                + sum(gnusft(grid, node, unit, s, f, t_) $ {not msn_unit(unit)},
                    + v_gen(grid, node, unit, s, f, t_)
                    ) // END sum(gnusft)
                + sum(gnusft(grid, node, unit, s, f, t_) $ msn_gnu(grid, node, unit),
                    + msn_coef(grid, node, unit) * v_act_msn(unit, s, f, t_)
                    ) // END sum(gnusft)

                // Inflow, constant or time series (MWh/h)
                + p_gn(grid, node, 'influx')$ {gn_influx(grid, node) and not gn_influxTs(grid, node)}
                + ts_influx_(grid, node, f, t_)$gn_influxTs(grid, node)

                // Dummy generation variables, for feasibility purposes
                + [vq_gen('increase', grid, node, s, f, t_)${not dropVqGenInc_gnt(grid, node, t_)}
                    ]${not dropVqGenInc_gn(grid, node)}
                - [vq_gen('decrease', grid, node, s, f, t_)${not dropVqGenDec_gnt(grid, node, t_)}
                    ]${not dropVqGenDec_gn(grid, node)}
            ) // END * p_stepLength
        ) // END sum(msn_blockStep)

    // Spill over the whole block
    - msn_blockHours(s, f, t)
        * v_spill(grid, node, s, f, t)$node_spill(node)
;

* --- q_minGen_msn --------------------------------------------------------------

// gnusft_minGen is built in 3c_inputsLoop.gms and it is filtered by availability.
// Required minGen is not multiplied by availability or by online status.
q_minGen_msn(gnusft_minGen(grid, node, unit, s, f, t))
    ..

    // Generation of an output, consumption of an input
    + v_gen(grid, node, unit, s, f, t)${gnu_output(grid, node, unit) and not msn_unit(unit)}
    - v_gen(grid, node, unit, s, f, t)${gnu_input(grid, node, unit) and not msn_unit(unit)}

    // mod-simplify-NEBB: the same for units on v_act_msn
    + [msn_coef(grid, node, unit) * v_act_msn(unit, s, f, t)]${gnu_output(grid, node, unit) and msn_unit(unit)}
    - [msn_coef(grid, node, unit) * v_act_msn(unit, s, f, t)]${gnu_input(grid, node, unit) and msn_unit(unit)}

    // Reserves whose activation would reduce that flow: downward from an output, upward from an input
    - [sum(gnusft_resCapable(restype, 'down', grid, node, unit, s, f, t)${gnu_output(grid, node, unit)},
        + v_reserve(restype, 'down', grid, node, unit, s, f+df_reserves(grid, node, restype, f, t), t)
        ) // END sum(gnusft_resCapable)
      + sum(gnusft_resCapable(restype, 'up', grid, node, unit, s, f, t)${gnu_input(grid, node, unit)},
        + v_reserve(restype, 'up', grid, node, unit, s, f+df_reserves(grid, node, restype, f, t), t)
        ) // END sum(gnusft_resCapable)
      ]$unit_resCapable(unit)

    // Feasibility dummy
    + vq_minGen(grid, node, unit, s, f, t)

    =G=

    // minGen, or its time series
    + p_gnu(grid, node, unit, 'minGen')${not gnu_timeseries(grid, node, unit, 'minGen')}
    + ts_gnu_(grid, node, unit, 'minGen', f, t)${gnu_timeseries(grid, node, unit, 'minGen')}
;

* --- q_genRamp_msn -------------------------------------------------------------

// ramps for units with ramp limits or costs
q_genRamp_msn(gnusft_ramp(grid, node, unit, s, f, t))
    ..

    // ramp rate (MW/h)
    + [v_genRampUp(grid, node, unit, s, f, t)
       - v_genRampDown(grid, node, unit, s, f, t)]
    // multiplying ramp rate by step length, the shorter one where step length changes (p_stepLengthRamp in 3b_periodicLoop.gms)
        * p_stepLengthRamp(t)

    =E=

    // Change in generation over the interval: v_gen(t) - v_gen(t-1)
    // Unit generation at t
    + v_gen(grid, node, unit, s, f, t)${not msn_unit(unit)}

    // Unit generation at t-1 (except aggregator units right before the aggregation threshold, see next term)
    - v_gen(grid, node, unit, s, f+df(f, t+dt(t)), t+dt(t))${not usft_aggregator_first(unit, s, f, t) and not msn_unit(unit)}

    // Unit generation at t-1 of aggregated units
    // At the single step where an aggregator unit takes over from its disaggregated
    // children, the ramp is measured against the sum of the children's t-1 generation instead.
    // Can happen in effLevel transition when aggregator unit gets activated.
    + sum(unit_${unitAggregator_unit(unit, unit_)},
        - v_gen(grid, node, unit_, s, f+df(f, t+dt(t)), t+dt(t))
      )${usft_aggregator_first(unit, s, f, t)}

    // mod-simplify-NEBB: the same for units on v_act_msn, which are never aggregators or aggregated
    + msn_coef(grid, node, unit)
        * [ + v_act_msn(unit, s, f, t)
            - v_act_msn(unit, s, f+df(f, t+dt(t)), t+dt(t))
            ]${msn_unit(unit)}
;
