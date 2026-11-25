* mod-storage-tracker: a storage's state at a level's hour, held in a band at a price, see add_constraints.inc
    q_trk_floor(grid, node, s, f, t) "A storage's state at a level's hour: the band's lower edge, or v_trk_below at a price"
    q_trk_ceiling(grid, node, s, f, t) "A storage's state at a level's hour: the band's upper edge, or v_trk_above at a price"
