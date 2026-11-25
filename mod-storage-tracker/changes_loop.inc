* =============================================================================
* --- mod-storage-tracker: this solve's levels ---------------------------------------
* =============================================================================
* Read at the end of inc/3d_setVariableLimits.gms on every solve, after 3b has built
* this solve's steps. Empty in plan mode, where trk_on is. See README.md.
* =============================================================================

option clear = trk_t, clear = trk_endHour, clear = trk_step, clear = trk_stepMin, clear = trk_stepMax;
option trk_t < sft;

// A step's state is the level at the step's end. A step labelled t covers its length in
// hours from t, so its last hour t_ has ord(t_) = ord(t) + length - 1.
trk_endHour(trk_t(t), trk_hours(t_))
    $ {ord(t_) = ord(t) - 1 + p_stepLength(t) / mSettings(mSolve, 'stepLengthInHours')}
    = yes;
trk_step(trk_on(grid, node), sft(s, f, t)) $ sum(trk_endHour(t, t_), 1) = yes;
trk_stepMin(trk_step(grid, node, s, f, t))
    = sum(trk_endHour(t, t_), p_trk_level(grid, node, t_)) - p_trk_band * p_trk_range(grid, node);
trk_stepMax(trk_step(grid, node, s, f, t))
    = sum(trk_endHour(t, t_), p_trk_level(grid, node, t_)) + p_trk_band * p_trk_range(grid, node);

// A level whose hour falls inside a step, short of its end, holds nowhere in this solve.
// None should where the steps of every solve end on the levels' hours. Named in the log.
trk_insideCount $ card(trk_on)
    = sum(trk_hours(t_) $ sum(trk_t(t) $ {ord(t_) >= ord(t)
                                          and ord(t_) < ord(t) - 1 + p_stepLength(t) / mSettings(mSolve, 'stepLengthInHours')}, 1),
          1);
if(card(trk_on) and trk_insideCount,
    put log "mod-storage-tracker: solve ", solveCount:0:0, " leaves out ", trk_insideCount:0:0,
            " levels whose hour falls inside a step" /;
    put f_warn;
);
if(solveCount = 1 and card(trk_on),
    put log "mod-storage-tracker: the first solve holds ", card(trk_step):0:0, " levels" /;
    put f_warn;
);
