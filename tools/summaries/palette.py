"""The colours of the summaries' figures: one per technology, the same in every figure."""

#: The colour of every series a figure can draw: ``(light theme, dark theme,
#: pattern)``. Explicit per label, not a cycle: a technology keeps its colour
#: when another is absent, and from one scenario to the next. Eight hues carry
#: the families -- water, wind, sun, atom, gas, biomass, hydrogen, oil -- and a
#: second member of a family takes a darker step of the hue with a pattern, so
#: it is told apart without colour as well. Coal and the two "other" classes
#: are neutrals, far from every hue in lightness.
SERIES = {
    "nuclear":          ("#6a4ce2", "#9887ef", ""),
    "gas":              ("#f47230", "#e76624", ""),
    "coal & lignite":   ("#2e2b25", "#dcd7cf", ""),
    "hydro":            ("#257de0", "#338ced", ""),
    "bio & waste":      ("#008a17", "#0aac23", ""),
    "oil":              ("#8c2d2c", "#a15651", ""),
    "other thermal":    ("#d2cdc5", "#4a4842", ""),
    "hydrogen":         ("#ee7fac", "#e24d8b", ""),
    "solar":            ("#f2a600", "#d28e05", ""),
    "solar thermal":    ("#a96100", "#955400", "/"),
    "wind onshore":     ("#00b894", "#00a888", ""),
    "wind offshore":    ("#007a5a", "#007457", "/"),
    "electric heat":    ("#77b5ff", "#70b3ff", ""),
    "electrolyser":     ("#a12e65", "#b11662", "/"),
    "import":           ("#c9c4bb", "#cfcac2", "/"),
    "other":            ("#e6e3dc", "#3a3935", ""),
    "battery":          ("#00b894", "#00a888", ""),
    "pumped storage":   ("#257de0", "#338ced", ""),
    "heat storage":     ("#f47230", "#e76624", ""),
    "hydrogen storage": ("#ee7fac", "#e24d8b", ""),
    "demand response":  ("#6a4ce2", "#9887ef", ""),
    # Hydro by type, for the hydro chapter's own figures.
    "reservoir":        ("#257de0", "#338ced", ""),
    "ror":              ("#00b894", "#00a888", ""),
    "psOpen":           ("#f47230", "#e76624", ""),
    "psClosed":         ("#a7a399", "#8a877f", ""),
}

#: The order of a stack of technologies. Not cosmetic: neighbours in a stack
#: are the pairs a colour-blind reader has to tell apart, and this is an order
#: in which every neighbouring pair passes, in both themes, for the sets of
#: technologies the scenarios build.
STACK_ORDER = ("nuclear", "gas", "coal & lignite", "hydro", "bio & waste", "oil", "other thermal",
               "hydrogen", "solar", "solar thermal", "wind onshore", "wind offshore",
               "electric heat", "electrolyser", "import", "other")

#: Colours for series that are roles rather than technologies -- firm, storage,
#: imports; this year's demand, wind and inflow -- taken in this order, never
#: cycled: ``(light, dark)``. The first three stay apart in any arrangement.
SLOTS = (("#257de0", "#338ced"), ("#f47230", "#e76624"), ("#00b894", "#00a888"),
         ("#f2a600", "#d28e05"), ("#ee7fac", "#e24d8b"), ("#008a17", "#0aac23"),
         ("#6a4ce2", "#9887ef"), ("#ec4647", "#eb6263"))

#: How much, in one hue: light to dark on the light theme, and turned round on
#: the dark one, so "little" always fades into the surface.
SEQUENTIAL = {
    "light": ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
    "dark": ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
}

#: Which side of a mean: blue below, red above, a neutral grey at the mean.
DIVERGING = {
    "light": ["#00429f", "#2c6ebb", "#6798d5", "#a1c2ec", "#efefef",
              "#e9aea9", "#cf7a74", "#b04642", "#8d000f"],
    "dark": ["#77c1ff", "#639ce4", "#5079ae", "#3e5879", "#383838",
             "#764945", "#a8605b", "#dc7973", "#ff948c"],
}
