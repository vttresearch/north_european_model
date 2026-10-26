* =============================================================================
* --- mod-simplify-NEBB: checks and dummies --------------------------------------
* =============================================================================
* Read by Backbone.gms after the init file and before inc/3a_periodicInit.gms.
* q_balanceAgg_msn in add_constraints.inc writes an aggregated storage's units,
* inflow, spill and dummies, and nothing else q_balance would. This refuses a
* storage that needs more, and a time structure the blocks are not built for.
* changes_loop.inc checks the two things 3a_periodicInit.gms sets. See README.md.
* =============================================================================

// built and checked for schedule runs only
abort $ sum(m $ {mSettings(m, 't_horizon') and not sameas(m, 'schedule')}, 1)
    "mod-simplify-NEBB: the mod is for schedule runs";

* --- balance dummies ----------------------------------------------------------

// Balance dummies (vq_gen) stay on the hydro storages with inflow, apart from closed pumped
// storage: those are the dummies a dry forecast branch can need. changes_loop.inc drops them
// on every other balance node. --msn_keepDummies=yes keeps them all, for runs on new or
// changed input data, where a node may need its dummies to show what is wrong.
option clear = msn_gnDummy;
$ifthen.msnKeep set msn_keepDummies
$ifi not %msn_keepDummies% == yes $abort mod-simplify-NEBB: --msn_keepDummies takes yes; leave it out to drop the dummies
msn_gnDummy(gn_balance) = yes;
$else.msnKeep
msn_gnDummy(gn_state(grid, node))
    $ { gn_balance(grid, node) and gn_influx(grid, node)
        and [sameas(grid, 'reservoir') or sameas(grid, 'psOpen') or sameas(grid, 'ror')] }
    = yes;
$endif.msnKeep
put log "mod-simplify-NEBB: balance dummies on ", card(msn_gnDummy):0:0, " of ", card(gn_balance):0:0, " balance nodes" /;
put f_warn;

* --- 24 h blocks ------------------------------------------------------------------

if(card(msn_gnAgg),

    // A realized day is one jump, so a block ends on the hour a solve hands its state over,
    // and no block crosses from the realized day into a branch
    loop(m $ mSettings(m, 't_horizon'),
        abort $ {mSettings(m, 't_jump') <> 24}
            "mod-simplify-NEBB: 24 h blocks need t_jump = 24";
        abort $ {mSettings(m, 'stepLengthInHours') <> 1}
            "mod-simplify-NEBB: 24 h blocks need stepLengthInHours = 1";
    );

    abort $ sum(msn_gnAgg(grid, node) $ {not gn_state(grid, node) or not gn_balance(grid, node)}, 1)
        "mod-simplify-NEBB: an aggregated node needs a state and a balance";
    abort $ sum(msn_gnAgg(grid, node), p_gn(grid, node, 'selfDischargeLoss'))
        "mod-simplify-NEBB: an aggregated node cannot have selfDischargeLoss";
    abort $ sum(msn_gnAgg(grid, node),
                sum(node_ $ { gnn_state(grid, node, node_) or gnn_state(grid, node_, node)
                              or gnn_boundState(grid, node, node_) or gnn_boundState(grid, node_, node)
                              or gn2n(grid, node, node_) or gn2n(grid, node_, node) }, 1))
        "mod-simplify-NEBB: an aggregated node cannot have diffusion, a state bound to another node, or a transfer link";
    abort $ sum(msn_gnAgg(grid, node) $ { node_superpos(node)
                                          or node_startupEnergyCost(node)
                                          or node_invEnergyCost(node)
                                          or sum(unit $ gnu_delay(grid, node, unit), 1)
                                          or sum((s, s_) $ gnss_bound(grid, node, s_, s), 1) }, 1)
        "mod-simplify-NEBB: an aggregated node cannot be superposed, bound across samples, or have delayed units or units with start-up or investment energy";
    abort $ sum(msn_gnAgg(grid, node),
                sum((restype, up_down, grid_, node_, unit) $ { gnu(grid, node, unit)
                                                              and gnu_resCapable(restype, up_down, grid_, node_, unit) }, 1))
        "mod-simplify-NEBB: an aggregated node's units cannot provide reserves";
);
