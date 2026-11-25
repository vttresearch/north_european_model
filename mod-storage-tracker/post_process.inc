* =============================================================================
* --- mod-storage-tracker: the plan's levels, written -------------------------------
* =============================================================================
* Read by Backbone.gms after every result is calculated. In plan mode it writes,
* for every storage with units drawing from it, its range, its hours at full draw
* and its level at the end of each --trk_every hours of the run but the last, into
* --trk_out. The follow run chooses among them by hours. See README.md.
* =============================================================================

$ifThenI.trkPlan %trk_mode% == plan

// A storage's range as Backbone takes it for its full cycles (4b_outputInvariant.gms):
// the largest ceiling, a series overriding the constant, the units' and the invested
// storage, less the lowest floor
p_trk_range(gn_state(grid, node))
    = + p_gnStateLimitConstant(grid, node, 'upwardLimit')
      + (smax(ft_realizedNoReset(f, t_startp(t)), ts_node(grid, node, 'upwardLimit', f, t))
         * p_gnBoundaryPropertiesForStates(grid, node, 'upwardLimit', 'multiplier')
         ) $ p_gnBoundaryPropertiesForStates(grid, node, 'upwardLimit', 'useTimeseries')
      + sum(gnu(grid, node, unit),
            p_gnuUpwardLimitPerUnit(grid, node, unit)
            * [p_unit(unit, 'unitCount') + r_invest_unitCount_u(unit)])
      + r_invest_stateCapacity_gn(grid, node)
      - p_gnStateLimitConstant(grid, node, 'downwardLimit')
      - (smin(ft_realizedNoReset(f, t_startp(t)), ts_node(grid, node, 'downwardLimit', f, t))
         * p_gnBoundaryPropertiesForStates(grid, node, 'downwardLimit', 'multiplier')
         ) $ p_gnBoundaryPropertiesForStates(grid, node, 'downwardLimit', 'useTimeseries');

// Hours at full draw: the range in MWh over what the units drawing from it take at full capacity
trk_draw(gn_state(grid, node)) = sum(gnu_input(grid, node, unit), p_gnu(grid, node, unit, 'capacity'));
p_trk_hours(gn_state(grid, node)) $ {trk_draw(grid, node) > 0 and p_trk_range(grid, node) > 0}
    = p_trk_range(grid, node)
      * [p_gn(grid, node, 'energyStoredPerUnitOfState') + 1 $ {not p_gn(grid, node, 'energyStoredPerUnitOfState')}]
      / trk_draw(grid, node);
trk_node(grid, node) $ p_trk_hours(grid, node) = yes;

// The hours of the levels: the last hour of every realized step that ends on a multiple of
// --trk_every, but the run's last, where a following run has its own end. A step labelled t
// ends at the hour numbered ord(t) - 2 + its length, t000000 being hour 0.
trk_lastHour = smax(ft_realizedNoReset(f, t),
                    ord(t) - 2 + p_stepLengthNoReset(t) / mSettings('schedule', 'stepLengthInHours'));
loop(ft_realizedNoReset(f, t) $ {ord(t) > 1 and p_stepLengthNoReset(t)},
    tmp = ord(t) - 2 + p_stepLengthNoReset(t) / mSettings('schedule', 'stepLengthInHours');
    if(tmp > 0 and tmp < trk_lastHour and mod(tmp, %trk_every%) = 0,
        loop(t_ $ {ord(t_) = tmp + 1},
            trk_hours(t_) = yes;
            p_trk_level(trk_node(grid, node), t_) = r_state_gnft(grid, node, f, t);
        );
    );
);

execute_unload '%trk_out%', trk_node, trk_hours, p_trk_level, p_trk_range, p_trk_hours;

put log "mod-storage-tracker: plan wrote ", card(trk_hours):0:0, " hours of levels of ",
        card(trk_node):0:0, " storages to %trk_out%" /;
put f_warn;

$endIf.trkPlan
