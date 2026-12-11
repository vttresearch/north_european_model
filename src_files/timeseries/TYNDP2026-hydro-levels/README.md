# TYNDP2026-hydro-levels

Written by `TYNDP2026-scenario/extract_hydro.py`, from the sources below; not edited by hand.

## hydro_level_limits.csv

A storage's level limits per week, as shares of its size: `zone`, `grid`, `week` (1 to 52, the
level at the week's beginning), `floor`, `ceiling`, `source`. The processor
`hydro_storage_limits_shares` turns them into MWh with each node's storage size. A storage
without rows has no level limits.

| source | what it is | series |
|---|---|---|
| `TYNDP2026` | TYNDP 2026's hydro constraints of 2030, the package's table hydro_constraints: the lowest and highest level of each week | AT00 psOpen, AT00 reservoir, CH00 reservoir, ES00 psOpen, ES00 reservoir, PT00 psOpen, PT00 reservoir, SE01 reservoir, SE02 reservoir, SE03 reservoir, SE04 reservoir |
| `TYNDP2026-floor-ahead` | as TYNDP2026, each week's floor raised to the next week's where that is higher, never above the ceiling (rules.FLOOR_AHEAD_NODES) | FR00 reservoir |
| `NVE` | NVE's reservoir statistics, biapi.nve.no/magasinstatistikk: the lowest and highest filling of each week, for the zone's reservoir and its open-loop storage alike | NOM1 psOpen, NOM1 reservoir, NON1 reservoir, NOS1 reservoir, NOS2 psOpen, NOS2 reservoir, NOS3 psOpen, NOS3 reservoir |
| `MAF2019` | MAF 2019's weekly reservoir levels, src_files/timeseries/PECD-hydro-weekly-reservoir-levels.csv: the mean over its climate years | FI00 reservoir |

## hydro_start_shares.csv

Where the measured filling typically stands in each week, as a share of that week's band,
(median - lowest) / (highest - lowest), smoothed over five weeks: `zone`, `week`, `share`,
`measured` (before smoothing), `source`. The same processor reads the share of the run's first
day, between two weeks in a straight line, for a reservoir or open loop of these zones under
the start option `typical`; any other hydro storage starts at 0.5 of its band. It holds each
storage's end pin at the start level it gives.

| source | what it is | series |
|---|---|---|
| `NVE` | NVE's reservoir statistics: the median filling of each week within its lowest and highest | NOM1, NON1, NOS1, NOS2, NOS3 |
| `ENTSO-E 16.1.D` | ENTSO-E Transparency Platform, 16.1.D Aggregated Filling Rate of Water Reservoirs, weekly GWh 2015-2025, the zone's areas summed (rules.FILLING_AREAS) | AT00, CH00, ES00, FI00, FR00, ITCN, ITN1, ITS0 (IT_CSUD+IT_SUD+IT_SICI+IT_SARD), PT00, SE01, SE02, SE03, SE04 |

## Licences

TYNDP 2026 Scenarios, ENTSO-E and ENTSOG, CC BY 4.0. NVE's reservoir statistics, NLOD.
ENTSO-E Transparency Platform. MAF 2019, ENTSO-E.
