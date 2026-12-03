* =============================================================================
* --- mod-storage-tracker: the plan's time structure --------------------------------
* =============================================================================
* Read by Backbone.gms after the init file, before the solve loop. In plan mode the
* run is one solve of its whole length, every step --trk_step hours in one block
* (Backbone realizes the first block only), no horizon discount, one efficiency
* level, and the settings the init file derives from the jump follow it. In follow
* mode nothing here changes. See README.md.
* =============================================================================

$ifThenI.trkPlan %trk_mode% == plan

abort $ {not m('schedule')} "mod-storage-tracker: plan mode is for schedule runs";

mSettings('schedule', 't_horizon') = mSettings('schedule', 't_end') - mSettings('schedule', 't_start') + 1;
mSettings('schedule', 't_jump') = mSettings('schedule', 't_horizon');
abort $ {mod(mSettings('schedule', 't_horizon'), %trk_step% * mSettings('schedule', 'stepLengthInHours'))}
    "mod-storage-tracker: --trk_step does not divide the run's length";
abort $ {mod(%trk_every%, %trk_step%)}
    "mod-storage-tracker: --trk_step does not divide --trk_every";

mSettings('schedule', 'horizonDiscountFloor') = 1;
mSettings('schedule', 't_forecastJump') = mSettings('schedule', 't_jump');
mSettings('schedule', 't_improveForecastNew') = mSettings('schedule', 't_jump') + 24*4;

mInterval('schedule', 'stepsPerInterval', counter_large) = 0;
mInterval('schedule', 'lastStepInIntervalBlock', counter_large) = 0;
mInterval('schedule', 'stepsPerInterval', 'c000') = %trk_step%;
mInterval('schedule', 'lastStepInIntervalBlock', 'c000') = mSettings('schedule', 't_horizon');

mSettingsEff('schedule', effLevel) = 0;
mSettingsEff('schedule', 'level1') = mSettings('schedule', 't_horizon');

put log "mod-storage-tracker: plan, one solve of ", mSettings('schedule', 't_horizon'):0:0,
        " hours in steps of %trk_step%" /;
put f_warn;

$endIf.trkPlan
