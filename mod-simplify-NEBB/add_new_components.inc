* =============================================================================
* --- mod-simplify-NEBB: declarations -------------------------------------------
* =============================================================================
* Declarations only, read by inc/1e_inputs.gms before the input data.
* changes.inc fills the merge and the aggregated storages, modInit.inc the
* nodes that keep their dummies, and changes_loop.inc the units on v_act_msn and
* the 24 h blocks. See README.md.
* =============================================================================

Sets
    // Poland's hydro (changes.inc)
    msn_gnMerge(grid, node, grid, node) "Merged hydro storage . the storage it joins"
    msn_uMerge(unit, unit) "Merged hydro unit . the unit it joins"
    msn_weighted(param_gnu) "Unit parameters a merge averages by capacity" / maxRampUp, maxRampDown, rampUpCost, rampDownCost, vomCosts /

    // 24 h blocks (changes.inc, changes_loop.inc)
    msn_gnAgg(grid, node) "Hydro storages balanced over 24 h blocks"
    msn_t(t) "Steps modelled in this solve"
    msn_blockEnd(s, f, t) "Steps that close a block, where q_balanceAgg_msn is written"
    msn_blockStep(s, f, t, t) "Block end . every step in its block"

    // balance dummies (modInit.inc)
    msn_gnDummy(grid, node) "Balance nodes that keep their dummies (vq_gen)"

    // v_act_msn (changes_loop.inc)
    msn_unit(unit) "Units on v_act_msn: one variable, and every flow a fixed multiple of it"
    msn_gnu(grid, node, unit) "The flows of the units on v_act_msn"
    msn_gnuMain(grid, node, unit) "The flow v_act_msn measures: the output, or the output with 'cb' of a two-output unit"
    msn_gnuCost(grid, node, unit) "gnu_vomCost of the units on v_act_msn, out of core's cost term during each solve"
    msn_unitRamp(unit) "Units on v_act_msn with a ramp, whose v_act_msn in the cell before the solve is fixed"
;

Parameters
    // Poland's hydro
    msn_mergeCap(unit, input_output) "Capacity of a kept unit and the units merged into it, by side (MW)"
    msn_mergePar(unit, input_output, param_gnu) "Capacity-weighted parameter of a kept unit and the units merged into it"
    msn_mergeAvail(unit) "Capacity-weighted availability of a kept unit and the units merged into it"
    msn_start(grid, node) "Start level of a storage in the merge, before it (MWh)"

    // 24 h blocks
    msn_ceiling(grid, node) "Highest storage ceiling of a hydro storage (MWh)"
    msn_draw(grid, node) "What the units drawing from a hydro storage take out of it in an hour at full capacity (MW)"
    msn_stepEnd(t) "Hour at which a modelled step ends, counted from the solve's start cell (h)"
    msn_window(s, f, t) "Day of the solve a step falls in; 0 for a step longer than a day"
    msn_blockLag(s, f, t) "Displacement from a block end to the state cell before the block"
    msn_endLag(s, f, t) "Displacement from a step to the end of its block"
    msn_blockHours(s, f, t) "Hours in the block that ends at the step (h)"

    // v_act_msn
    msn_slope(unit) "Input per unit of output of a unit on v_act_msn, core's directOff slope"
    msn_coef(grid, node, unit) "v_gen = msn_coef * v_act_msn: 1 for the main output, negative for the input"
    msn_actCap(unit) "Upper bound of v_act_msn, MW of the main output"
    msn_rolling(unit) "v_act_msn in the last realized step, the next solve's cell before its first step"
;

Positive variable
    v_act_msn(unit, s, f, t) "Activity of a unit whose flows are fixed multiples of one another, MW of its main output (mod-simplify-NEBB)"
;
