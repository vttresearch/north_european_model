* =============================================================================
* --- mod-storage-tracker: the plan's levels, in follow mode -----------------------
* =============================================================================
* Read by inc/1e_inputs.gms after the input data, so $loaddc checks the plan's
* grids, nodes and hours against this run's. In plan mode the symbols start empty
* and post_process.inc fills them. See README.md.
* =============================================================================

$ifThenI.trkFollow %trk_mode% == follow

$gdxin '%trk_file%'
$loaddc trk_node trk_hours p_trk_level p_trk_range p_trk_hours
$gdxin

trk_on(trk_node(grid, node)) $ {p_trk_hours(grid, node) >= p_trk_minHours} = yes;

put log "mod-storage-tracker: follow, ", card(trk_on):0:0, " of ", card(trk_node):0:0,
        " storages hold at least ", p_trk_minHours:0:0, " h at full draw; ", card(trk_hours):0:0,
        " hours each, ", p_trk_cost:0:2, " EUR/MWh outside a band of ", p_trk_band:0:3,
        " of the range; from %trk_file%" /;
put f_warn;

$else.trkFollow

// plan mode: nothing is held; post_process.inc fills the levels after the solve
trk_on(grid, node) = no;
trk_node(grid, node) = no;
trk_hours(t) = no;
p_trk_level(grid, node, t) $ trk_node(grid, node) = 0;
p_trk_range(grid, node) $ trk_node(grid, node) = 0;
p_trk_hours(grid, node) $ trk_node(grid, node) = 0;

$endIf.trkFollow
