* =============================================================================
* --- mod-simplify-NEBB: v_act_msn, dummies and 24 h blocks -------------------------
* =============================================================================
* Read at the end of inc/3d_setVariableLimits.gms on every solve, after
* 3a_periodicInit.gms has set the efficiencies, costs and dummies, 3b/3c have
* built this solve's sets and 3d its bounds. See README.md.
* =============================================================================

if(solveCount = 1,

* --- checks that need 3a_periodicInit.gms ------------------------------------------

    // features whose equations read v_gen and are not rewritten for v_act_msn
    abort $ card(groupUc1234) "mod-simplify-NEBB: user constraints are not handled";
    abort $ card(restypeDirectionGroup) "mod-simplify-NEBB: reserves are not handled";
    abort $ sum(gn(grid, node), p_gn(grid, node, 'capacityMargin'))
        "mod-simplify-NEBB: capacity margins are not handled";
    abort $ sum((group, emission), p_groupPolicyEmission(group, 'emissionCap', emission))
        "mod-simplify-NEBB: emission caps are not handled";
    abort $ sum(group, p_groupPolicy(group, 'energyMax') + p_groupPolicy(group, 'energyMin')
                       + p_groupPolicy(group, 'energyShareMax') + p_groupPolicy(group, 'energyShareMin')
                       + p_groupPolicy(group, 'instantaneousShareMax') + p_groupPolicy(group, 'ROCOF'))
        "mod-simplify-NEBB: energy limits, share limits and inertia rules are not handled";
    // nonanticipativity sums each storage's unit flows and spill in rows the mod does not rewrite
    abort $ sum(f_active(f), p_forecast(f, 'nonanticipativity'))
        "mod-simplify-NEBB: nonanticipativity is not handled";

    // 24 h blocks
    if(card(msn_gnAgg),
        abort $ sum(msn_gnAgg(grid, node) $ gn_stateUpwardEq(grid, node), 1)
            "mod-simplify-NEBB: an aggregated node's ceiling cannot be an equation (an investment or an upward slack)";
        abort $ sum(f_active(f) $ {p_forecast(f, 'boundForecastEnds') = 1}, 1)
            "mod-simplify-NEBB: 24 h blocks need branches that are not bound to the central one (boundForecastEnds 1)";
    );

* --- balance dummies ----------------------------------------------------------------

    // every balance node outside msn_gnDummy (modInit.inc) loses both balance dummies; those
    // inside keep what 3a_periodicInit.gms gave them. Ramp, minimum generation and
    // starting-state dummies are left alone.
    dropVqGenInc_gn(gn_balance(grid, node)) $ {not msn_gnDummy(grid, node)} = yes;
    dropVqGenDec_gn(gn_balance(grid, node)) $ {not msn_gnDummy(grid, node)} = yes;

* --- the units on v_act_msn --------------------------------------------------------------

    // A unit goes on v_act_msn when its flows are fixed multiples of one another: a directOff
    // unit with one input and one output, or two outputs bound by one equality with no
    // constant (a 'cb' without 'cv'). Units that do not fit stay on v_gen, and so do units
    // with a cost series: 4a_outputVariant.gms builds their cost results from gnu_vomCost
    // before add_outputVariants.inc puts them back in it.
    option clear = msn_unit;
    msn_unit(unit_directOff(unit))
        $ { not unit_flow(unit)
            and not unit_invest(unit)
            and not unit_source(unit)
            and not unit_sink(unit)
            and not unit_aggregator(unit)
            and not sum(unit_ $ unitAggregator_unit(unit_, unit), 1)
            and not unit_resCapable(unit)
            and not unit_section(unit)
            and not sum(param_unit $ unit_timeseries(unit, param_unit), 1)
            and not p_unit(unit, 'useTimeseriesAvailability')
            and sum(gnu_input(grid, node, unit), 1) = 1
            and sum(gnu_output(grid, node, unit), 1) >= 1
            and sum(gnu_output(grid, node, unit), 1) <= 2
            and not sum(gnu(grid, node, unit) $ { gnu_cv(grid, node, unit)
                                                  or gnu_delay(grid, node, unit)
                                                  or p_gnu(grid, node, unit, 'conversionCoeff') <= 0
                                                  or gnu_timeseries(grid, node, unit, 'vomCosts')
                                                  or p_vomCost(grid, node, unit, 'useTimeseries')
                                                  or sum(f, p_vomCostNew(grid, node, unit, f, 'useTimeseries')) }, 1)
            and not sum(constraint $ {unitConstraint(unit, constraint) and not eq_constraint(constraint)}, 1)
          }
        = yes;

    // one output: no unit constraint. Two outputs: one equality with no constant over the two
    // outputs and nothing else, and 'cb' on one of them, the main output.
    msn_unit(unit)
        $ { msn_unit(unit)
            and sum(gnu_output(grid, node, unit), 1) = 1
            and sum(eq_constraint $ unitConstraint(unit, eq_constraint), 1) }
        = no;
    msn_unit(unit)
        $ { msn_unit(unit)
            and sum(gnu_output(grid, node, unit), 1) = 2
            and not [ sum(eq_constraint $ unitConstraint(unit, eq_constraint), 1) = 1
                      and sum(eq_constraint $ unitConstraint(unit, eq_constraint),
                              sum(gnu_output(grid, node, unit) $ gnu_eqConstrained(eq_constraint, grid, node, unit), 1)) = 2
                      and not sum((eq_constraint, gnu_input(grid, node, unit)) $ { unitConstraint(unit, eq_constraint)
                                                                                    and gnu_eqConstrained(eq_constraint, grid, node, unit) }, 1)
                      and not sum(eq_constraint $ { unitConstraint(unit, eq_constraint)
                                                    and [ p_unitConstraintNew(unit, eq_constraint, 'constant')
                                                          or unit_tsConstraint(unit, eq_constraint) ] }, 1)
                      and sum(gnu_output(grid, node, unit) $ gnu_cb(grid, node, unit), 1) = 1 ] }
        = no;

    option clear = msn_gnu, clear = msn_gnuMain, clear = msn_coef, clear = msn_slope, clear = msn_actCap;
    msn_gnu(gnu(grid, node, msn_unit(unit))) = yes;
    msn_gnuMain(gnu_output(grid, node, msn_unit(unit)))
        $ { sum((grid_, node_) $ gnu_output(grid_, node_, unit), 1) = 1 or gnu_cb(grid, node, unit) }
        = yes;

    // core's directOff slope, 1 / the highest efficiency (3a_periodicInit.gms)
    msn_slope(msn_unit(unit))
        = sum(effDirectOff(effSelector), p_effUnit(effSelector, unit, effSelector, 'slope'));
    abort $ sum(msn_unit(unit) $ {msn_slope(unit) <= 0}, 1) "mod-simplify-NEBB: a unit on v_act_msn has no directOff slope";

    // the main output is v_act_msn
    msn_coef(msn_gnuMain) = 1;
    // the other output, from the cb row a_main * v_main + a_other * v_other = 0 (1e_inputs.gms)
    msn_coef(gnu_output(grid, node, msn_unit(unit))) $ {not msn_gnuMain(grid, node, unit)}
        = - sum((eq_constraint, msn_gnuMain(grid_, node_, unit)) $ unitConstraint(unit, eq_constraint),
                p_unitConstraintNode(unit, eq_constraint, node_) / p_unitConstraintNode(unit, eq_constraint, node));
    // the input, from the conversion row - cc_in * v_in = slope * sum(out, cc_out * v_out)
    msn_coef(gnu_input(grid, node, msn_unit(unit)))
        = - msn_slope(unit)
            * sum(gnu_output(grid_, node_, unit), msn_coef(grid_, node_, unit) * p_gnu(grid_, node_, unit, 'conversionCoeff'))
            / p_gnu(grid, node, unit, 'conversionCoeff');
    abort $ sum(msn_gnu(gnu_output(grid, node, unit)) $ {msn_coef(grid, node, unit) <= 0}, 1)
        "mod-simplify-NEBB: an output of a unit on v_act_msn would run backwards";
    abort $ sum(msn_gnu(gnu_input(grid, node, unit)) $ {msn_coef(grid, node, unit) >= 0}, 1)
        "mod-simplify-NEBB: an input of a unit on v_act_msn would run backwards";

    // the tightest of core's v_gen bounds (3d_setVariableLimits.gms), in MW of the main output.
    // A unit with no capacity on any flow has none: smin over nothing is +inf.
    msn_actCap(msn_unit(unit))
        = smin(gnu(grid, node, unit) $ p_gnu(grid, node, unit, 'capacity'),
               p_gnu(grid, node, unit, 'capacity') * p_unit(unit, 'availability') / abs(msn_coef(grid, node, unit)));

    // costs: priced in add_objective_terms.inc, out of core's term during the solve
    option clear = msn_gnuCost;
    msn_gnuCost(gnu_vomCost(grid, node, unit)) $ msn_unit(unit) = yes;
    // the cb row: the multiples above hold it
    unitConstraint(msn_unit(unit), eq_constraint) = no;
    // ramps: q_genRamp_msn reads v_act_msn in the cell before the solve, fixed from the last solve
    option clear = msn_unitRamp;
    msn_unitRamp(msn_unit(unit)) $ sum(gnu_ramp(grid, node, unit), 1) = yes;
    msn_rolling(unit) = 0;

    put log "mod-simplify-NEBB: ", card(msn_unit):0:0, " units on v_act_msn, ",
            sum(unit_conversion(unit) $ {not msn_unit(unit) and sum(gnu(grid, node, unit), 1)}, 1):0:0,
            " units with a conversion row stay on v_gen" /;
    put f_warn;
); // END if(solveCount = 1)

* --- v_act_msn on every solve ------------------------------------------------------------

// the conversion rows of units on v_act_msn: 3b_periodicLoop.gms rebuilds eff_usft on every solve
eff_usft(effSelector, msn_unit(unit), s, f, t) = no;

// their costs: add_objective_terms.inc prices them on v_act_msn. add_outputVariants.inc puts them
// back after the solve, so that 3c_inputsLoop.gms sets their ts_vomCost_ for the next one.
gnu_vomCost(msn_gnuCost) = no;

// bounds: v_act_msn >= 0 as a positive variable; v_gen's capacity bounds through msn_actCap
v_act_msn.up(usft(msn_unit(unit), s, f, t)) = msn_actCap(unit);

// the cell before the solve's first step, as 3d_setVariableLimits.gms fixes v_gen of ramp units
if(solveCount > 1,
    loop((ft_start(f, t), ms_initial(mSolve, s)),
        v_act_msn.fx(msn_unitRamp(unit), s, f, t + (1 - mInterval(mSolve, 'stepsPerInterval', 'c000')))
            = msn_rolling(unit);
    );
);

* --- the 24 h blocks of this solve --------------------------------------------------

// A block is the steps of one branch inside one day of the solve, counted from its start
// cell. With t_jump = 24 the realized day is one block that hands its state over at its end,
// and the branches start, and the short ones end, on a whole day. A weekly step is a block
// of its own. Step lengths only grow along the horizon and each divides the next, so the
// steps of a day come before any weekly step.
option clear = msn_blockEnd, clear = msn_blockStep, clear = msn_window, clear = msn_blockLag,
       clear = msn_endLag, clear = msn_blockHours, clear = msn_stepEnd;

if(card(msn_gnAgg),

    // the hour each modelled step ends at, counted from the solve's start cell
    option msn_t < sft;
    msn_stepEnd(msn_t(t)) = ord(t) - t_solveFirst - 1 + p_stepLength(t);

    // the day of each step no longer than a day, 0 for the others
    msn_window(sft(s, f, t)) $ {mod(24, p_stepLength(t)) = 0} = ceil(msn_stepEnd(t) / 24);

    // a block ends at the last step of its day in this branch, or is a step of its own
    msn_blockEnd(sft(s, f, t))
        $ { not msn_window(s, f, t)
            or not dt_next(t)
            or msn_window(s, f, t + dt_next(t)) <> msn_window(s, f, t) }
        = yes;

    // every step of each block
    msn_blockStep(msn_blockEnd(s, f, t), msn_t(t_))
        $ { sft(s, f, t_)
            and [ sameas(t, t_)
                  or [ msn_window(s, f, t_) and msn_window(s, f, t_) = msn_window(s, f, t) ] ] }
        = yes;

    // the state cell before a block is the one before its first step, as q_balance reads it
    msn_blockLag(msn_blockEnd(s, f, t))
        = smin(msn_blockStep(s, f, t, t_), ord(t_) + dt(t_)) - ord(t);
    msn_blockHours(msn_blockEnd(s, f, t))
        = sum(msn_blockStep(s, f, t, t_), p_stepLength(t_));

    // from each step to the end of its block, read by add_outputVariants.inc
    loop(msn_blockStep(s, f, t, t_),
        msn_endLag(s, f, t_) = ord(t) - ord(t_);
    );
);
