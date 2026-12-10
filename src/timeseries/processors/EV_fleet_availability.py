import pandas as pd

from src.timeseries.processors.base_EV_fleets import FleetWeekProcessor


class EV_fleet_availability(FleetWeekProcessor):
    """
    The share of a fleet's chargers that have a car connected, as ``ts_unit``
    availability.

    A flexible fleet's charger is sized for every car of the fleet, and a car can
    charge only while it stands at one. The week's table, ``week_profiles.csv``, says
    which share of the charger capacity has a car connected in each hour of a weekday
    and of a weekend day; this processor writes it, on the weekends and holidays of the
    unit's zone, for every unit on a fleet's node,
    ``<zone>_EV_fleet``: the fleet's charger, which feeds the node, and a unit that
    gives back to the grid, which draws from it.

    Each unit written is contributed to unitdata with ``useTimeseriesAvailability =
    1``, since Backbone ignores an availability series without it. A value written in
    a workbook wins over the contribution. docs/ev-fleets.html is the documentation.

    Parameters, beside the family's
    ----------
    df_unitdata : pd.DataFrame
        Merged unitdata: the units and the nodes they feed and draw from.

    Returns
    -------
    main_result : pd.DataFrame
        Long format ['unit', 'param_unit', 'time', 'value'], a share of capacity.
    frames['unitdata'] : pd.DataFrame
        One row per unit written, stating ``usetimeseriesavailability``.
    """

    #: A share of the charger capacity.
    value_range = (0.0, 1.0)
    value_sign = "non_negative"

    #: The units are read from unitdata: a unit is a fleet's by the node it is on.
    requires_source_data = {'unitdata': ('unit', 'country', 'node_output*', 'node_input*')}

    reads_input_files = (FleetWeekProcessor.WEEK_FILE,)

    REQUIRED = ('df_unitdata',)

    def _fleet_units(self) -> dict:
        """Unit -> its zone, for the units of the configured countries that feed or draw
        from a fleet's node. A unit's zone is its ``country``, or the zone its fleet's
        node is named after."""
        frame = self.df_unitdata
        if frame is None or getattr(frame, 'empty', True):
            return {}
        columns = {str(c).lower(): c for c in frame.columns}
        if 'unit' not in columns:
            return {}
        node_columns = [c for name, c in columns.items()
                        if name.startswith('node_output') or name.startswith('node_input')]
        codes = {str(code).strip().upper() for code in self.country_codes}
        units = {}
        for _, row in frame.iterrows():
            if pd.isna(row[columns['unit']]):
                continue
            if 'country' in columns and str(row[columns['country']]).strip().upper() not in codes:
                continue
            fleet_nodes = [row[c] for c in node_columns if self.is_fleet_node(row[c])]
            if fleet_nodes:
                zone = row[columns['country']] if 'country' in columns else str(fleet_nodes[0]).split('_')[0]
                units[str(row[columns['unit']])] = str(zone).strip().upper()
        return dict(sorted(units.items()))

    def process(self) -> pd.DataFrame:
        columns = ['unit', 'param_unit', 'time', 'value']
        empty = pd.DataFrame(columns=columns)

        units = self._fleet_units()
        if not units:
            self.logger.log_status(
                f"No unit of the configured countries is on a fleet's node, "
                f"<zone>_{self.fleet_grid}_{self.fleet_suffix}. Nothing to build.",
                level="info",
            )
            self.nothing_to_build = True
            return empty

        week = self.read_week("No fleet charger gets its share connected, so each is "
                              "available in every hour.")
        if week is None:
            return empty
        if week[['connected_weekday', 'connected_weekend']].to_numpy(float).max() > 1:
            self.logger.log_status(
                f"'{self.week_file}' holds a connected share above one. No fleet charger gets "
                f"its share connected, so each is available in every hour.",
                level="error",
            )
            return empty

        self.tell_unknown_countries(units.values())
        self.frames['unitdata'] = pd.DataFrame(
            {'unit': list(units), 'usetimeseriesavailability': 1},
            columns=['unit', 'usetimeseriesavailability'])
        self.logger.log_status(f"Share of chargers connected: {len(units)} unit(s).", level="info")

        index = self.output_index
        parts = [pd.DataFrame({'unit': unit, 'param_unit': 'availability', 'time': index,
                               'value': self.week_series(week, 'connected', zone)})
                 for unit, zone in units.items()]
        return pd.concat(parts, ignore_index=True)[columns]
