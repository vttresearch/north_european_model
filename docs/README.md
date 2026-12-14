# North European model: documentation

How this project turns a scenario's source workbooks and hourly data into a folder that
Backbone runs, what to write so that it does what you mean, and what a build tells you when it
does not.

The pages are HTML. GitHub shows an `.html` file as its source, so the links below open each
page through [htmlpreview.github.io](https://htmlpreview.github.io), which renders it. In a
clone, open `docs/index.html` in a browser instead: the pages work from disk, offline.

**[Open the documentation](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/index.html)**

## The pages

**Writing the data**
- [Workbook conventions](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/source-workbook-conventions.html): what to write in a sheet, and what the builder makes of it
- [Variants](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/variants.html): several versions of the same data in one workbook
- [Investment and lifetimes](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/investment.html): what an investment run can build, and when a unit exists

**How a build works**
- [Source data phase](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/source-data.html): how the workbooks a config lists become one table per data type
- [Time series](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/timeseries.html): every hourly series a run reads, for each weather year a config names
- [Input Excel](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/input-excel.html): the last phase, what `inputData.xlsx` gets and why

**The sources**
- [Wind and solar](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/vre-timeseries.html) ·
  [Hydro](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/hydro-pecd42.html) ·
  [TYNDP 2026 weather](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/tyndp2026-weather-timeseries.html) ·
  [Electricity demand](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/elec-demand-timeseries.html) ·
  [District heating demand](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/dh-demand-timeseries.html) ·
  [Electric vehicle fleets](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/ev-fleets.html) ·
  [Unit limits by month](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/unit-limits-timeseries.html)

**Running**
- [Running the model](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/running-the-model.html): from a built folder to a Backbone run worth trusting
- [Reading a run](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/results-summary.html): a run's checks, and its energy, prices, storages and fuel by zone, alone or beside other runs
- [A planned year](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/mod-storage-tracker.html) and [Simplifying for speed](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/mod-simplifying-NEBB.html): two Backbone mods

**Scenarios**
- [TYNDP 2026 scenario](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/tyndp2026-scenario.html): what is carried from TYNDP 2026, and every difference

**For maintainers**
- [Identified gaps](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/identified-gaps.html): what the build does not write, does not check, or holds provisionally
- [Page components](https://htmlpreview.github.io/?https://github.com/vttresearch/north_european_model/blob/main/docs/components.html): the markup these pages are made of, for whoever edits one

## Editing a page

Each page is plain HTML, edited by hand: no build step. `assets/docs.css` and `assets/docs.js`
give every page its looks, sidebar, search and theme, and `PAGES` in `assets/docs.js` is the
list of pages the sidebar shows. A page added there should get a line here as well.
