* =============================================================================
* --- mod-simplify-NEBB: data changes -------------------------------------------
* =============================================================================
* Read by inc/1e_inputs.gms after the input folder's changes.inc, which has
* loaded the hydro inflow and storage-limit series, and before the node and unit
* preprocessing, which drops every deactivated node and unit with its data.
* See README.md.
* =============================================================================

* --- 1. Poland's hydro as one storage -----------------------------------------

// Poland's reservoir, run-of-river and closed pumped storage join its open pumped storage:
// turbines join its turbine and pumps its pump. Each gives under 4 % of the country's peak
// demand. By name, so that a build without them merges nothing rather than failing.
loop((grid_, node_) $ {sameas(grid_, 'psOpen') and sameas(node_, 'PL00_psOpen') and p_gn(grid_, node_, 'isActive')},
    msn_gnMerge(grid, node, grid_, node_)
        $ { p_gn(grid, node, 'isActive')
            and [ [sameas(grid, 'reservoir') and sameas(node, 'PL00_reservoir')]
                  or [sameas(grid, 'ror') and sameas(node, 'PL00_ror')]
                  or [sameas(grid, 'psClosed') and sameas(node, 'PL00_psClosed')] ] }
        = yes;
);
msn_uMerge(unit, unit_)
    $ { [ sameas(unit_, 'PL00_psOpenTurbine')
          and [sameas(unit, 'PL00_reservoirTurbine') or sameas(unit, 'PL00_rorTurbine') or sameas(unit, 'PL00_psClosedTurbine')] ]
        or [sameas(unit_, 'PL00_psOpenPump') and sameas(unit, 'PL00_psClosedPump')] }
    = yes;
msn_uMerge(unit, unit_) $ {not p_unit(unit, 'isActive') or not p_unit(unit_, 'isActive')} = no;
// and only where the unit draws on or pumps into a merged storage, and the unit it joins
// does the same on the kept one
msn_uMerge(unit, unit_)
    $ { msn_uMerge(unit, unit_)
        and not sum((msn_gnMerge(grid, node, grid_, node_), input_output)
                    $ { p_gnu_io(grid, node, unit, input_output, 'capacity')
                        and p_gnu_io(grid_, node_, unit_, input_output, 'capacity') }, 1) }
    = no;

// Every unit of a merged storage has to merge with it
abort $ sum((msn_gnMerge(grid, node, grid_, node_), unit)
            $ { p_unit(unit, 'isActive')
                and sum(input_output, p_gnu_io(grid, node, unit, input_output, 'capacity'))
                and not sum(unit_, msn_uMerge(unit, unit_)) }, 1)
    "mod-simplify-NEBB: a unit of a merged Polish hydro storage has no unit to join";

// The merge adds up constant storage limits and inflow series. A limit series or a
// constant inflow on either side would need more than that.
option clear = gn_tmp;
gn_tmp(grid, node) $ sum(msn_gnMerge(grid, node, grid_, node_), 1) = yes;
gn_tmp(grid_, node_) $ sum(msn_gnMerge(grid, node, grid_, node_), 1) = yes;
abort $ sum(gn_tmp(grid, node),
            + p_gnBoundaryPropertiesForStates(grid, node, 'upwardLimit', 'useTimeseries')
            + p_gnBoundaryPropertiesForStates(grid, node, 'downwardLimit', 'useTimeseries')
            + abs(p_gn(grid, node, 'influx')))
    "mod-simplify-NEBB: the Polish merge adds constant storage limits and inflow series only";

// A unit parameter set on one side of a merge and not on the other would average
// with zero, which for a ramp limit means no limit
abort $ sum((msn_uMerge(unit, unit_), input_output, msn_weighted)
            $ { [sum((grid, node), abs(p_gnu_io(grid, node, unit, input_output, msn_weighted))) = 0]
                xor [sum((grid, node), abs(p_gnu_io(grid, node, unit_, input_output, msn_weighted))) = 0] }, 1)
    "mod-simplify-NEBB: a merged unit and the unit it joins disagree on which ramp limits and costs are set";

// The kept units keep their own efficiencies, and every storage its floor at zero
abort $ sum(msn_uMerge(unit, unit_) $ {abs(smax(eff, p_unit(unit, eff)) - smax(eff, p_unit(unit_, eff))) > 1e-6}, 1)
    "mod-simplify-NEBB: a merged unit and the unit it joins have different efficiencies";
abort $ sum(gn_tmp(grid, node) $ {abs(p_gnBoundaryPropertiesForStates(grid, node, 'downwardLimit', 'constant')) > 0}, 1)
    "mod-simplify-NEBB: the Polish merge needs storage floors at zero";

// Start: each storage starts from a level (boundStart, reference) or a share of its band
// (boundStartRelative, relative), which with a zero floor is a share of its ceiling
abort $ sum(gn_tmp(grid, node) $ { [not p_gn(grid, node, 'boundStart') and not p_gn(grid, node, 'boundStartRelative')]
                                   or p_gnBoundaryPropertiesForStates(grid, node, 'reference', 'useTimeseries')
                                   or p_gnBoundaryPropertiesForStates(grid, node, 'relative', 'useTimeseries') }, 1)
    "mod-simplify-NEBB: every storage of the Polish merge needs a constant start level or share";
msn_start(gn_tmp(grid, node))
    = + p_gnBoundaryPropertiesForStates(grid, node, 'reference', 'constant') $ p_gn(grid, node, 'boundStart')
      + [ p_gnBoundaryPropertiesForStates(grid, node, 'relative', 'constant')
          * p_gnBoundaryPropertiesForStates(grid, node, 'upwardLimit', 'constant') ] $ p_gn(grid, node, 'boundStartRelative');

// Storage: the kept storage takes the merged ones' ceilings, spill limits and inflow
// on top of its own, and starts from the sum of their start levels, as a level or as a
// share of the summed ceiling, whichever it uses
p_gnBoundaryPropertiesForStates(grid_, node_, 'upwardLimit', 'constant')
    $ sum(msn_gnMerge(grid, node, grid_, node_), 1)
    = p_gnBoundaryPropertiesForStates(grid_, node_, 'upwardLimit', 'constant')
      + sum(msn_gnMerge(grid, node, grid_, node_),
            p_gnBoundaryPropertiesForStates(grid, node, 'upwardLimit', 'constant'));
p_gnBoundaryPropertiesForStates(grid_, node_, 'maxSpill', 'constant')
    $ { sum(msn_gnMerge(grid, node, grid_, node_), 1)
        and p_gnBoundaryPropertiesForStates(grid_, node_, 'maxSpill', 'useConstant') }
    = p_gnBoundaryPropertiesForStates(grid_, node_, 'maxSpill', 'constant')
      + sum(msn_gnMerge(grid, node, grid_, node_),
            p_gnBoundaryPropertiesForStates(grid, node, 'maxSpill', 'constant'));
loop(gn_tmp(grid_, node_) $ sum(msn_gnMerge(grid, node, grid_, node_), 1),
    tmp = msn_start(grid_, node_) + sum(msn_gnMerge(grid, node, grid_, node_), msn_start(grid, node));
    p_gnBoundaryPropertiesForStates(grid_, node_, 'reference', 'constant') $ p_gn(grid_, node_, 'boundStart') = tmp;
    p_gnBoundaryPropertiesForStates(grid_, node_, 'relative', 'constant') $ p_gn(grid_, node_, 'boundStartRelative')
        = tmp / p_gnBoundaryPropertiesForStates(grid_, node_, 'upwardLimit', 'constant');
);
// One merge at a time: over the whole grid, node, f and t domain at once this takes minutes.
// 1e_inputs.gms drops a deactivated node's p_gn, limits and ts_node, but not its inflow.
loop(msn_gnMerge(grid, node, grid_, node_),
    ts_influx(grid_, node_, f, t) $ ts_influx(grid, node, f, t)
        = ts_influx(grid_, node_, f, t) + ts_influx(grid, node, f, t);
    ts_influx(grid, node, f, t) $ ts_influx(grid, node, f, t) = 0;
    p_gn(grid, node, 'isActive') = 0;
);

// Units: capacities add up side by side, and each kept unit takes the capacity-weighted
// ramp limits, ramp costs, variable cost and availability of itself and the units
// merged into it.
msn_mergeCap(unit_, input_output) $ sum(msn_uMerge(unit, unit_), 1)
    = sum((grid, node), p_gnu_io(grid, node, unit_, input_output, 'capacity'))
      + sum((msn_uMerge(unit, unit_), grid, node), p_gnu_io(grid, node, unit, input_output, 'capacity'));
msn_mergePar(unit_, input_output, msn_weighted) $ msn_mergeCap(unit_, input_output)
    = [ + sum((grid, node), p_gnu_io(grid, node, unit_, input_output, 'capacity')
                            * p_gnu_io(grid, node, unit_, input_output, msn_weighted))
        + sum((msn_uMerge(unit, unit_), grid, node), p_gnu_io(grid, node, unit, input_output, 'capacity')
                                                     * p_gnu_io(grid, node, unit, input_output, msn_weighted))
        ] / msn_mergeCap(unit_, input_output);
msn_mergeAvail(unit_) $ sum(input_output, msn_mergeCap(unit_, input_output))
    = [ + p_unit(unit_, 'availability')
            * sum((grid, node, input_output), p_gnu_io(grid, node, unit_, input_output, 'capacity'))
        + sum(msn_uMerge(unit, unit_), p_unit(unit, 'availability')
            * sum((grid, node, input_output), p_gnu_io(grid, node, unit, input_output, 'capacity')))
        ] / sum(input_output, msn_mergeCap(unit_, input_output));

// one kept unit at a time, for the same reason as the inflow above
loop(unit_ $ sum(msn_uMerge(unit, unit_), 1),
    p_gnu_io(grid, node, unit_, input_output, msn_weighted)
        $ p_gnu_io(grid, node, unit_, input_output, 'capacity')
        = msn_mergePar(unit_, input_output, msn_weighted);
    p_unit(unit_, 'availability') = msn_mergeAvail(unit_);

    // Minimum generation adds up and keeps the largest penalty
    p_gnu_io(grid, node, unit_, input_output, 'minGen')
        $ p_gnu_io(grid, node, unit_, input_output, 'capacity')
        = p_gnu_io(grid, node, unit_, input_output, 'minGen')
          + sum((msn_uMerge(unit, unit_), grid_, node_), p_gnu_io(grid_, node_, unit, input_output, 'minGen'));
    p_gnu_io(grid, node, unit_, input_output, 'minGenPenalty')
        $ p_gnu_io(grid, node, unit_, input_output, 'minGen')
        = max(p_gnu_io(grid, node, unit_, input_output, 'minGenPenalty'),
              smax((msn_uMerge(unit, unit_), grid_, node_), p_gnu_io(grid_, node_, unit, input_output, 'minGenPenalty')));

    p_gnu_io(grid, node, unit_, input_output, 'capacity')
        $ p_gnu_io(grid, node, unit_, input_output, 'capacity')
        = msn_mergeCap(unit_, input_output);
);

// 1e_inputs.gms drops a deactivated unit and its gnu
p_unit(unit, 'isActive') $ sum(msn_uMerge(unit, unit_), 1) = 0;


* --- 2. hydro storages balanced over 24 h blocks ------------------------------

// A storage is balanced over 24 h blocks when it holds at least ten days of its turbines'
// full draw, so that a block moves a tenth of it at most: the seasonal storages. Ponds and
// pumped storage that a day could empty or fill keep an hourly balance.
option clear = gn_tmp;
gn_tmp(grid, node)
    $ { [sameas(grid, 'reservoir') or sameas(grid, 'psOpen') or sameas(grid, 'psClosed') or sameas(grid, 'ror')]
        and p_gn(grid, node, 'isActive')
        and p_gn(grid, node, 'energyStoredPerUnitOfState') }
    = yes;
option ff < ts_node, tt < ts_node;
// the series where there is one, as core reads it, and the constant otherwise
msn_ceiling(gn_tmp(grid, node))
    = + p_gnBoundaryPropertiesForStates(grid, node, 'upwardLimit', 'constant')
          $ { p_gnBoundaryPropertiesForStates(grid, node, 'upwardLimit', 'useConstant')
              and not p_gnBoundaryPropertiesForStates(grid, node, 'upwardLimit', 'useTimeseries') }
      + smax((ff, tt), ts_node(grid, node, 'upwardLimit', ff, tt))
          $ p_gnBoundaryPropertiesForStates(grid, node, 'upwardLimit', 'useTimeseries');
msn_draw(gn_tmp(grid, node))
    = sum(unit $ p_unit(unit, 'isActive'), p_gnu_io(grid, node, unit, 'input', 'capacity'));
// A spill limit given as a series would hold at the block's end value for the whole block,
// so such a storage keeps its hourly balance
msn_gnAgg(gn_tmp(grid, node))
    $ { msn_draw(grid, node) and msn_ceiling(grid, node) >= 10 * 24 * msn_draw(grid, node)
        and not p_gnBoundaryPropertiesForStates(grid, node, 'maxSpill', 'useTimeseries')
        and not p_gnBoundaryPropertiesForStates(grid, node, 'minSpill', 'useTimeseries') }
    = yes;

put log "mod-simplify-NEBB: merged ", card(msn_gnMerge):0:0, " Polish hydro storages and ",
        card(msn_uMerge):0:0, " units into others; ", card(msn_gnAgg):0:0,
        " hydro storages balanced over 24 h blocks" /;
// put log made log the current put file; give it back to the warnings file
put f_warn;
