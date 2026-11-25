* =============================================================================
* --- mod-storage-tracker: switches and declarations -----------------------------
* =============================================================================
* Read by inc/1e_inputs.gms before the input data. Two runs on one input folder:
*   --trk_mode=plan    solves the run in one go, in steps of --trk_step hours, and
*                      writes every storage's level at each --trk_every hours
*                      (post_process.inc) into --trk_out
*   --trk_mode=follow  reads that file (--trk_file) and holds the storages of at
*                      least --trk_minHours at full draw near those levels, at
*                      --trk_cost EUR/MWh outside a band of --trk_band of their range
* No names of grids or nodes: a storage is chosen by its hours at full draw alone.
* See README.md.
* =============================================================================

$if not set trk_mode $abort "mod-storage-tracker: give --trk_mode=plan or --trk_mode=follow"
$setglobal trk_modeKnown 0
$ifi %trk_mode% == plan $setglobal trk_modeKnown 1
$ifi %trk_mode% == follow $setglobal trk_modeKnown 1
$if %trk_modeKnown% == 0 $abort "mod-storage-tracker: --trk_mode is plan or follow, not %trk_mode%"

$if not set trk_step $setglobal trk_step 8
$if not set trk_every $setglobal trk_every 168
$if not set trk_minHours $setglobal trk_minHours 168
$if not set trk_cost $setglobal trk_cost 20
$if not set trk_band $setglobal trk_band 0
$if not set trk_out $setglobal trk_out '%output_dir%/stateTargets.gdx'
$ifi %trk_mode% == follow $if not set trk_file $abort "mod-storage-tracker: --trk_mode=follow needs --trk_file=<the plan run's stateTargets.gdx>"
$ifi %trk_mode% == follow $if not exist '%trk_file%' $abort "mod-storage-tracker: no file %trk_file%"

Sets
    trk_node(grid, node) "Storages the plan wrote a level for: a state and units that draw from it"
    trk_on(grid, node) "Storages held near the plan's levels in this run"
    trk_hours(t) "Hours with a level, at the end of the hour"
    trk_t(t) "Steps of this solve"
    trk_endHour(t, t) "Step of this solve . the level's hour it ends at"
    trk_step(grid, node, s, f, t) "Steps of this solve that end at a level's hour, of a storage held"
;

Parameters
    p_trk_level(grid, node, t) "A storage's level at the end of an hour in the plan (v_state units)"
    p_trk_range(grid, node) "A storage's range, the largest ceiling less the lowest floor (v_state units)"
    p_trk_hours(grid, node) "A storage's range over what the units drawing from it take at full capacity (h)"
    trk_draw(grid, node) "What the units drawing from a storage take at full capacity (MW)"
    trk_stepMin(grid, node, s, f, t) "Lower edge on a step that ends at a level's hour (v_state units)"
    trk_stepMax(grid, node, s, f, t) "Upper edge on a step that ends at a level's hour (v_state units)"
;

Scalars
    p_trk_cost "Price of each unit of state outside the band (EUR per v_state unit)" / %trk_cost% /
    p_trk_band "Half-width of the band, a share of the storage's range" / %trk_band% /
    p_trk_minHours "Least hours at full draw of a storage held" / %trk_minHours% /
    trk_lastHour "Number of the plan's last hour"
    trk_insideCount "Levels of this solve whose hour falls inside a step, left out"
;

Positive variables
    v_trk_below(grid, node, s, f, t) "A storage's state below the band at a level's hour (v_state units, mod-storage-tracker)"
    v_trk_above(grid, node, s, f, t) "A storage's state above the band at a level's hour (v_state units, mod-storage-tracker)"
;
