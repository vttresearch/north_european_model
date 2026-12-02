$ontext
This file is part of Backbone.

Backbone is free software: you can redistribute it and/or modify
it under the terms of the GNU Lesser General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

Backbone is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License
along with Backbone.  If not, see <http://www.gnu.org/licenses/>.
$offtext


* =============================================================================
* --- Model Definition - Schedule ---------------------------------------------
* =============================================================================

if (mType('schedule'),
    m('schedule') = yes; // Definition, that the model exists by its name

* --- Define Key Execution Parameters in Time Indeces -------------------------

    // Define simulation start and end time indeces
    mSettings('schedule', 't_start') = 1;  // First time step to be solved, 1 corresponds to t000001 (t000000 will then be used for initial status of dynamic variables)

    // Define simulation horizon and moving horizon optimization "speed"
    // NOTE: do not edit the lines below in the git version
    // unless updating also _patch_gams_file_content() in build_input_data.py
    // No restrictions for local versions.
    mSettings('schedule', 't_horizon') = 24*7*52;    // How many active time steps the solve contains (aggregation of time steps does not impact this, unless the aggregation does not match)
    mSettings('schedule', 't_jump') = 24;          // How many time steps the model rolls forward between each solve: 24 a day, 168 a week (bb_t_jump in the config)

    // Last time step: the modelled days cut to whole jumps, and at least one jump. Backbone
    // stops a run that is not a whole number of jumps, so at a week a solve --days 365
    // models 364 days, and a run of fewer than seven days models one week.
    mSettings('schedule', 't_end') = mSettings('schedule', 't_start') - 1
        + mSettings('schedule', 't_jump') * max(1, floor(24*%modelledDays% / mSettings('schedule', 't_jump')));

    // Horizon discount: weight 1 for the realized hours (t_jump) and 3 more days, then a
    // linear fall to 0.95 at the horizon end. It orders otherwise equal-cost hours for the
    // solver rather than valuing the far horizon less. See docs/running-the-model.html
    mSettings('schedule', 'horizonDiscountFlat') = 1;
    mSettings('schedule', 'horizonDiscountFlatLength') = 24*3;
    mSettings('schedule', 'horizonDiscountRampLength') = mSettings('schedule', 't_horizon') - mSettings('schedule', 't_jump') - mSettings('schedule', 'horizonDiscountFlatLength');
    mSettings('schedule', 'horizonDiscountFloor') = 0.95;

    // Define length of data for proper circulation
    // NOTE: do not edit the line below in the git version 
    // unless updating also _patch_gams_file_content() in build_input_data.py
    // No restrictions for local versions.
    mSettings('schedule', 'dataLength') =  8760;


* =============================================================================
* --- Model Time Structure ----------------------------------------------------
* =============================================================================

* --- Define Samples ----------------------------------------------------------

    // Number of samples used by the model
    mSettings('schedule', 'samples') = 1;

    // Define Initial and Central samples
    ms_initial('schedule', 's000') = yes;
    ms_central('schedule', 's000') = yes;

    // Define time span of samples
    msStart('schedule', 's000') = mSettings('schedule', 't_start');
    msEnd('schedule', 's000') = mSettings('schedule', 't_start') + mSettings('schedule', 't_end') + mSettings('schedule', 't_horizon');

    // Define the probability (weight) of samples
    p_msAnnuityWeight('schedule', 's000') = 1;
    p_msProbability('schedule', s) = 0;
    p_msProbability('schedule', 's000') = 1;
    p_msWeight('schedule', s) = 0;
    p_msWeight('schedule', 's000') = 1;
    p_s_discountFactor('s000') = 1;

* --- Define Time Step Intervals ----------------------------------------------

    // Define the duration of a single time-step in hours
    mSettings('schedule', 'stepLengthInHours') = 1;

    // Define the time step intervals in time-steps, laid out from t_jump: an hour to three
    // hours past the realized jump, three hours for 27 more, six hours to the first whole
    // week at or after twice t_jump, a day for a week more, then a week to the horizon's
    // end. At a t_jump of 24 the blocks end at 27, 54, 168 and 336; at 168 at 171, 198,
    // 336 and 504, so that every week from a solve's start ends on a step edge.
    // config_reader.schedule_step_blocks() states the same layout for the build's checks.
    mInterval('schedule', 'stepsPerInterval', 'c000') = 1;
    mInterval('schedule', 'lastStepInIntervalBlock', 'c000') = mSettings('schedule', 't_jump') + 3;
    mInterval('schedule', 'stepsPerInterval', 'c001') = 3;
    mInterval('schedule', 'lastStepInIntervalBlock', 'c001') = mSettings('schedule', 't_jump') + 30;
    mInterval('schedule', 'stepsPerInterval', 'c002') = 6;
    mInterval('schedule', 'lastStepInIntervalBlock', 'c002') = 24*7 * ceil(2 * mSettings('schedule', 't_jump') / (24*7));

    mInterval('schedule', 'stepsPerInterval', 'c003') = 24;
    mInterval('schedule', 'lastStepInIntervalBlock', 'c003') = mInterval('schedule', 'lastStepInIntervalBlock', 'c002') + 24*7;
    mInterval('schedule', 'stepsPerInterval', 'c004') = 168;
    mInterval('schedule', 'lastStepInIntervalBlock', 'c004') = mSettings('schedule', 't_horizon');


* =============================================================================
* --- Model Forecast Structure ------------------------------------------------
* =============================================================================

    // Define the number of forecasts used by the model
    mSettings('schedule', 'forecasts') = %forecastNumber%;

    // Define Realized forecast
    mf_realization('schedule', f) = no;
    mf_realization('schedule', 'f00') = yes;

    // Define Central forecast
    mf_central('schedule', f) = no;    
    if(%forecastNumber%>0,
        mf_central('schedule', 'f01') = yes;
    );
    if(%forecastNumber%=0,
        mf_central('schedule', 'f00') = yes;
    );

    // Define forecast probabilities (weights)
    p_mfProbability('schedule', f) = 0;
    p_mfProbability('schedule', 'f00') = 1;
    // NOTE: do not edit the lines below in the git version
    // unless updating also _patch_gams_file_content() in build_input_data.py
    // No restrictions for local versions.
    p_mfProbability('schedule', 'f01') = 0.6;
    p_mfProbability('schedule', 'f02') = 0.2;
    p_mfProbability('schedule', 'f03') = 0.2;


    // Define which nodes and timeseries use forecasts
    Option clear = gn_forecasts;  // Clearing first, because includes everything by default
    Option clear = unit_forecasts;  // Clearing first, because includes everything by default

    // loops flowNodes that have ts_cf data
    option flowNode_tmp < ts_cf;
    loop(flowNode_tmp,
        // if ts_cf has values in f01, use forecasts. 
        if(sum(t, ts_cf(flowNode_tmp, 'f01', t))>0,
            gn_forecasts(flowNode_tmp, 'ts_cf') = yes;            
        );
    );
    // loops gridNodes that have ts_influx data
    option gn_tmp < ts_influx;
    loop(gn_tmp,
        // if ts_influx has values in f01, use forecasts.
        if(sum(t, ts_influx(gn_tmp, 'f01', t)<>0),
            gn_forecasts(gn_tmp, 'ts_influx') = yes;            
        );
    );
    // loops gridNodes that have ts_node data
    option gn_tmp < ts_node;
    loop(gn_tmp,
        // if ts_node has values in f01, use forecasts.
        if(sum(t, ts_node(gn_tmp, 'upwardLimit', 'f01', t)<>0),
            gn_forecasts(gn_tmp, 'ts_node') = yes;            
        );
        if(sum(t, ts_node(gn_tmp, 'downwardLimit', 'f01', t)<>0),
            gn_forecasts(gn_tmp, 'ts_node') = yes;            
        );        
    );


    // Define forecast properties and features
    mSettings('schedule', 't_forecastStart') = 1;                  // At which time step the first forecast is available ( 1 = t000001 )
    mSettings('schedule', 'forecastLength') = min(3576, mSettings('schedule', 't_horizon')); // Length of a forecast branch in time steps, unless p_forecast below gives the branch its own. This does not decrease when the solve moves forward
    mSettings('schedule', 't_forecastLengthDecreasesFrom') = 0; // Length of forecasts in time steps - this decreases when the solve moves forward until the new forecast data is read
    mSettings('schedule', 't_perfectForesight') = 0;               // How many time steps after there is perfect foresight (including t_jump)
    mSettings('schedule', 't_forecastJump') = mSettings('schedule', 't_jump'); // How many time steps before new forecast is available
    mSettings('schedule', 't_improveForecastNew') = mSettings('schedule', 't_jump') + 24*4; // Number of time steps ahead of time that the forecast is improved on each solve, new method. Counted from the solve's start, so it grows with t_jump
    mSettings('schedule', 'boundForecastEnds') = 0;                // How a branch ends unless p_forecast below says otherwise: 0 cut, 1 bound to f01, 2 continued on f01 data

    // Length, end and blend of each branch beside the central f01, from forecast_branches
    // in the config. A length counts to the start of a model time step, and after the daily
    // steps (from hour 337 at a t_jump of 24) the steps are a week long: a length between
    // two of them holds until the later one.
    // NOTE: do not edit the lines below in the git version
    // unless updating also _patch_gams_file_content() in build_input_data.py
    // No restrictions for local versions.
    p_forecast('f02', 'forecastLength') = 3576;
    p_forecast('f03', 'forecastLength') = 3576;

    // Wind and solar are improved over the t_improveForecastNew above in every branch:
    // ts_cf has no setting of its own per branch. Node time series set theirs per forecast
    // branch in p_node_timeseries, for every branch of the run: the realized f00 and the
    // forecasts beside it. A branch shorter than the improvement keeps t_improveForecastNew.
    // Every improvement counts from the solve's start, so each grows with t_jump: at a
    // t_jump of 24 they are 4, 14 and 7 days.

    // storage limits of hydro nodes
    option gn_tmp < ts_node;
    loop(gn_tmp(grid, node) $ {SameAs(grid, 'psOpen') or SameAs(grid, 'reservoir')},
        p_node_timeseries(node, f, 'ts_node', 't_improveForecastNew')
            $ {ord(f) <= 1 + mSettings('schedule', 'forecasts')} = mSettings('schedule', 't_jump') + 24*3;
    );

    // longer improvement for hydro influx, and for demand between it and wind
    option gn_tmp < ts_influx;
    loop(gn_tmp(grid, node),
        if(SameAs(grid, 'psOpen') or SameAs(grid, 'reservoir') or SameAs(grid, 'ror'),
            p_node_timeseries(node, f, 'ts_influx', 't_improveForecastNew')
                $ {ord(f) <= 1 + mSettings('schedule', 'forecasts')
                   and [not p_forecast(f, 'forecastLength')
                        or p_forecast(f, 'forecastLength') >= mSettings('schedule', 't_jump') + 24*13]
                   } = mSettings('schedule', 't_jump') + 24*13;
        else
            p_node_timeseries(node, f, 'ts_influx', 't_improveForecastNew')
                $ {ord(f) <= 1 + mSettings('schedule', 'forecasts')
                   and [not p_forecast(f, 'forecastLength')
                        or p_forecast(f, 'forecastLength') >= mSettings('schedule', 't_jump') + 24*6]
                   } = mSettings('schedule', 't_jump') + 24*6;
        );
    );


* =============================================================================
* --- Model Features ----------------------------------------------------------
* =============================================================================

* --- Define Reserve Properties -----------------------------------------------


* --- Define Unit Approximations ----------------------------------------------

    // Define the last time step for each unit aggregation and efficiency level (3a_periodicInit.gms ensures that there is a effLevel until t_horizon)
    mSettingsEff('schedule', 'level1') = mSettings('schedule', 't_jump');
    mSettingsEff('schedule', 'level2') = mInterval('schedule', 'lastStepInIntervalBlock', 'c003');
    mSettingsEff('schedule', 'level3') = mSettings('schedule', 't_horizon');


* --- Control the solver ------------------------------------------------------

    // Control the use of advanced basis
    mSettings('schedule', 'loadPoint') = 0;  // 0 = no basis, 1 = latest solve, 2 = all solves, 3 = first solve
    mSettings('schedule', 'savePoint') = 0;  // 0 = no basis, 1 = latest solve, 2 = all solves, 3 = first solve


* --- Solver speed improvements -------------------------------
    //available from v3.9 onwards

    // Option to reduce the amount of dummy variables. 0 = off = default. 1 = automatic for unrequired dummies. 
    // Values 2... remove also possibly needed dummies from N first hours (time steps) of the solve.
    // Using value that ar larger than t_horizon drops all dummy variables from the solve. 
    // Impacts vq_gen, vq_reserveDemand, vq_resMissing, vq_unitConstraint, and vq_userconstraint
    // NOTE: Should be used only with well behaving models
    // NOTE: this changes the shape of the problem and there are typically differences in the decimals of the solutions
    // NOTE: It is the best to keep 0 here when editing and updating the model and drop the dummies only when running a stable model.
    mSettings('schedule', 'reducedDummies') = 1;  
                       
    // Scaling the model with a factor of 10^N. 0 = off = default. Accepted values 1-6.                                         
    // This option might improve the model behaviour in case the model has "infeasibilities after unscaling" issue.
    // It also might improve the solve time of well behaving model, but this is model specific and the option might also slow the model.
    mSettings('schedule', 'scalingMethod') = 1; 

    // Automatic rounding of cost parameters, ts_influx, ts_node, ts_cf, ts_gnn, and ts_reserveDemand. 0 = off = default. 1 = on. 
    mSettings('schedule', 'automaticRoundings') = 1; 

    // Automatically drop ts_cf values below the threshold
    mSettings('schedule', 'discard_ts_cf_below') = 0.01; 



); // END if(mType)
