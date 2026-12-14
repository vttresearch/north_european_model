/* results.js - the behaviour of the results summary's report.html: a chapter a carrier, each
   with a map of the zones, the numbers of the zone clicked, and figures drawn by Plotly from
   the days the page carries, or from its hours, which wait packed until they are asked for.
   Beside the carriers' there are chapters of other kinds, in the same form: the water of the
   hydro storages, the vehicles' batteries, and the fuel with its CO2. A chapter's kind chooses
   its figures, the numbers of its map and its words.
   The page holds one run, or two to four side by side: then one run is the run shown, another
   the run it is set against, and lines and bars show them all. One of them may be a reference,
   results from elsewhere: it may give sums over the run with no days, or days of its price only,
   and a figure then draws what there is and says what there is not.
   tools/build_results_summary.py copies this file into every report.html, so the page needs
   nothing beside it. Without it the page still reads: the runs, their checks and tables. */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const root = document.documentElement;
  const main = $('#main');
  const json = id => { const el = document.getElementById(id); return el ? JSON.parse(el.textContent) : null; };
  const DATA = json('report-data');
  if (!DATA || !main || !(DATA.runs || []).length) return;

  const RUNS = DATA.runs, N = RUNS.length, MANY = N > 1;
  const MAP = DATA.map || { zones: {}, around: [], links: {} }, P = DATA.palette;
  const ALL = 'all';
  const CAN_UNPACK = typeof DecompressionStream === 'function';

  /* Each run's own time: its days, and the hours a step where every step is as long as the
     others, which the figures of hours need. */
  const TIME = RUNS.map(r => {
    const t = r.time || {}, step = (t.step_hours || []).length === 1 ? t.step_hours[0] : 0;
    return { days: t.days || 0, hours: t.hours || 0, step, perDay: step ? Math.round(24 / step) : 0,
      first: t.first_day ? Date.parse(t.first_day + 'T00:00:00Z') : null,
      /* The hour of the day the run starts at: its first step is counted from the model's hour 1. */
      offset: ((parseInt(String(t.first || '').replace(/[^0-9]/g, ''), 10) || 1) - 1) % 24 };
  });
  const DAYS = Math.max(...TIME.map(t => t.days));
  /* Days and hours are the runs' own dates where the builds say when the year starts, and
     every run starts on the same day; they are counted otherwise. */
  const FIRST = TIME.every(t => t.first !== null && t.first === TIME[0].first) ? TIME[0].first : null;
  const WITH_HOURS = RUNS.some((r, k) => TIME[k].step > 0 && Object.values(r.carriers).some(c => (c.hourly || []).length));

  /* What the reader has chosen. A chapter keeps its own zone. */
  const state = { res: 'daily', from: 0, span: 14, run: MANY ? 1 : 0, against: 0, less: false, zone: {}, measure: {} };
  const chapters = {};               // carrier -> what its chapter is made of, once drawn

  /* ---------- small things */

  function set(el, attrs) {
    for (const k in attrs || {}) {
      const v = attrs[k];
      if (v == null || v === false) continue;
      if (k === 'text') el.textContent = v;
      else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v);
    }
    return el;
  }
  const kids = list => list.flat().filter(k => k != null && k !== false);
  const h = (tag, attrs, ...list) => { const el = set(document.createElement(tag), attrs); el.append(...kids(list)); return el; };
  const s = (tag, attrs, ...list) => {
    const el = set(document.createElementNS('http://www.w3.org/2000/svg', tag), attrs); el.append(...kids(list)); return el;
  };
  const formats = {};                // a format a number of decimals, made once: figures write thousands of numbers
  const fmt = (v, d = 1) => v == null || !isFinite(v) ? '-'
    : (formats[d] || (formats[d] = new Intl.NumberFormat('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }))).format(v);
  const signed = (v, d = 1) => v == null || !isFinite(v) ? '-' : Math.abs(v) < 0.5 * Math.pow(10, -d) ? fmt(0, d) : (v > 0 ? '+' : '') + fmt(v, d);
  const energy = twh => twh == null ? '-' : Math.abs(twh) >= 0.1 || twh === 0 ? fmt(twh, Math.abs(twh) >= 100 ? 0 : 1) + ' TWh'
    : fmt(twh * 1000, Math.abs(twh) >= 0.01 ? 0 : 1) + ' GWh';
  const power = mw => Math.abs(mw) >= 1000 ? fmt(mw / 1000, 1) + ' GW' : fmt(mw, 0) + ' MW';
  const split = name => { const i = name.indexOf(':'); return i < 0 ? ['', name] : [name.slice(0, i), name.slice(i + 1)]; };
  const mapValues = (o, f) => { const out = {}; for (const k in o) out[k] = f(o[k]); return out; };
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const zeros = n => new Array(n).fill(0);
  const count = (n, word) => n + ' ' + word + (n === 1 ? '' : 's');
  const sumOf = o => Object.values(o || {}).reduce((a, b) => a + b, 0);
  const cap = t => t.charAt(0).toUpperCase() + t.slice(1);
  const lowerFirst = t => t.charAt(0).toLowerCase() + t.slice(1);
  const million = v => fmt(v, Math.abs(v) >= 100 ? 0 : 1) + ' M EUR';
  const tonnes = mt => Math.abs(mt) >= 0.1 || mt === 0 ? fmt(mt, Math.abs(mt) >= 100 ? 0 : Math.abs(mt) >= 10 ? 1 : 2) + ' Mt' : fmt(mt * 1000, Math.abs(mt) >= 0.01 ? 0 : 1) + ' kt';
  const emissionName = e => (DATA.emissions || {})[e] || e;
  const shortZone = z => /00$/.test(z) ? z.slice(0, 2) : z;
  const letter = k => RUNS[k].letter;
  const chip = k => h('span', { class: 'letter l' + k, title: RUNS[k].label, text: letter(k) });
  const pair = () => letter(state.run) + ' less ' + letter(state.against);

  const dayAt = i => FIRST === null ? i + 1 : new Date(FIRST + i * 864e5).toISOString().slice(0, 10);
  const stepAt = (i, step) => FIRST === null ? i * step + 1
    : new Date(FIRST + i * step * 36e5).toISOString().slice(0, 16).replace('T', ' ');
  const dayText = i => FIRST === null ? 'day ' + (i + 1)
    : new Date(FIRST + i * 864e5).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });

  /* ---------- colours, in the page's theme */

  const isDark = () => root.dataset.theme ? root.dataset.theme === 'dark'
    : matchMedia('(prefers-color-scheme: dark)').matches;
  const cssVar = name => getComputedStyle(root).getPropertyValue('--' + name).trim();
  const entry = label => P.series[label] || P.series.other;
  const colourOf = label => entry(label)[isDark() ? 1 : 0];
  const patternOf = label => entry(label)[2] || '';
  const slot = i => P.slots[i % P.slots.length][isDark() ? 1 : 0];
  const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
  const hexOf = c => '#' + c.map(v => Math.round(v).toString(16).padStart(2, '0')).join('');
  function ramp(stops, t) {          // a colour at t in 0..1 along evenly spaced stops
    const p = clamp(t, 0, 1) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(p));
    const a = rgb(stops[i]), b = rgb(stops[i + 1]);
    return hexOf(a.map((v, k) => v + (b[k] - v) * (p - i)));
  }
  function merge(under, over) {      // over wins; objects merge, everything else replaces
    const out = Object.assign({}, under);
    for (const k in over) {
      const a = under[k], b = over[k];
      out[k] = (a && b && typeof a === 'object' && typeof b === 'object' && !Array.isArray(a) && !Array.isArray(b))
        ? merge(a, b) : b;
    }
    return out;
  }

  /* The look every figure shares, as the input summary's figures have it. */
  function baseLayout() {
    const dark = isDark();
    const ink = cssVar('ink'), ink2 = cssVar('ink2'), muted = cssVar('muted');
    const line = cssVar('line'), line2 = cssVar('line2'), surface = cssVar('surface');
    const axis = {
      gridcolor: line, linecolor: line2, zerolinecolor: line2, zerolinewidth: 1, automargin: true,
      tickfont: { color: muted, size: 11.5 }, title: { font: { color: muted, size: 12 }, standoff: 8 }, ticklabelstandoff: 6,
      ticks: '', showline: false,
    };
    return {
      font: { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12, color: ink2 },
      paper_bgcolor: surface, plot_bgcolor: surface,
      margin: { l: 10, r: 12, t: 8, b: 10 },
      colorway: P.slots.map(c => c[dark ? 1 : 0]),
      hoverlabel: { bgcolor: cssVar('raised'), bordercolor: line2, font: { color: ink, size: 12.5 }, align: 'left' },
      legend: { font: { size: 12, color: ink2 }, bgcolor: 'rgba(0,0,0,0)', itemsizing: 'constant', tracegroupgap: 4,
        traceorder: 'normal' },
      modebar: { bgcolor: 'rgba(0,0,0,0)', color: muted, activecolor: ink, orientation: 'h' },
      bargap: 0.34, hovermode: 'closest', dragmode: 'zoom', showlegend: false,
      xaxis: axis, yaxis: axis,
    };
  }
  const config = name => ({
    responsive: true, displaylogo: false, displayModeBar: 'hover',
    modeBarButtonsToRemove: ['select2d', 'lasso2d'],
    toImageButtonOptions: { format: 'png', scale: 2, filename: name },
  });
  const legendAbove = { orientation: 'h', x: 0, xanchor: 'left', y: 1.02, yanchor: 'bottom' };
  /* A dashed line, in lengths of its own. Plotly's "dash" grows with the width of the line and
     a legend draws its lines wide, so that one dash of it filled the sample there. The legend
     of a figure with dashed lines has a sample three dashes long. */
  const DASHED = '9px,5px';
  const legendOfLines = Object.assign({ itemwidth: 37 }, legendAbove);

  /* ---------- the numbers of a zone, or of all zones together, in one run */

  const memo = new Map();
  const once = (key, make) => { if (!memo.has(key)) memo.set(key, make()); return memo.get(key); };
  const zoneOf = c => state.zone[c] || ALL;
  const car = (c, k) => RUNS[k].carriers[c] || null;
  const inRun = (c, zone, k) => !!car(c, k) && (zone === ALL || !!car(c, k).zones[zone]);
  const anyOf = c => RUNS.map((_, k) => car(c, k)).find(Boolean) || {};
  const titleOf = c => anyOf(c).title || c;
  const nameOf = c => lowerFirst(titleOf(c));
  const kindOf = c => anyOf(c).kind || 'carrier';

  /* A chapter's words, by its kind. A carrier's balance is of what met a demand; the water's
     of where it came from and where it went; the vehicles' of charging against driving; the
     fuel's of what was burnt, with what units sold below zero. */
  const WORDS = {
    carrier: { balance: 'What met the demand', price: 'Price', demand: 'demand', storage: 'What the storages held', priceBy: 'all zones, by demand', of: '' },
    water: { balance: 'Where the water came from and went', price: 'Water value', demand: 'demand', storage: 'What the storages held', priceBy: 'all zones, the mean of the zones', of: '' },
    vehicles: { balance: 'What filled the batteries, against the driving', price: 'Price at the vehicles', demand: 'driving', storage: 'What the batteries held', priceBy: 'all zones, by driving', of: '' },
    fuel: { balance: 'Fuel burnt, and what was sold below zero', price: '', demand: 'demand', storage: '', priceBy: '', of: ' of fuel' },
  };
  const wordsOf = c => WORDS[kindOf(c)] || WORDS.carrier;

  function summed(c, k, part) {      // every zone's energy, or capacity, added up
    const out = {};
    for (const z of Object.values(car(c, k).zones))
      for (const name in z[part] || {}) out[name] = (out[name] || 0) + z[part][name];
    return out;
  }
  const partOf = part => (c, zone, k) => !inRun(c, zone, k) ? {}
    : zone === ALL ? once([c, k, part].join('|'), () => summed(c, k, part)) : car(c, k).zones[zone][part] || {};
  const energyOf = partOf('energy'), capacityOf = partOf('capacity');
  const groupTotal = (e, group) => Object.keys(e).reduce((sum, name) => sum + (split(name)[0] === group ? e[name] : 0), 0);

  /* A zone's year in a few numbers, the same few for a zone and for all zones together. */
  function figuresOf(c, zone, k) {
    if (!inRun(c, zone, k)) return null;
    const C = car(c, k), e = energyOf(c, zone, k);
    const out = { demand: e.demand || 0, made: groupTotal(e, 'made'), drawn: groupTotal(e, 'drawn'),
      unserved: e.unserved || 0, curtailed: e.curtailed || 0, loss: e.loss || 0 };
    if (zone === ALL) {
      const zones = Object.values(C.zones);
      let weight = 0, sum = 0, lo = Infinity, hi = -Infinity;
      for (const z of zones) {
        if (!z.price || z.price.mean == null) continue;
        const w = z.energy.demand || 0;
        if (z.price.weighted != null) { sum += z.price.weighted * w; weight += w; }
        lo = Math.min(lo, z.price.mean); hi = Math.max(hi, z.price.mean);
      }
      return Object.assign(out, { crossed: zones.reduce((t, z) => t + (z.energy.export || 0), 0),
        weighted: weight ? sum / weight : null, lowest: lo, highest: hi,
        short: zones.filter(z => z.energy.unserved > 0).length });
    }
    const z = C.zones[zone], p = z.price || {}, peak = z.peak || {};
    return Object.assign(out, { taken: e.import || 0, sent: e.export || 0, net: (e.import || 0) - (e.export || 0),
      peak: peak.demand, mean: p.mean, weighted: p.weighted, lowest: p.lowest, highest: p.highest,
      atPenalty: p.hours_at_penalty, atZero: p.hours_at_zero, shortHours: z.unserved_hours, shortPeak: peak.unserved });
  }

  /* The days of a zone: its series, its price, and its net import from each neighbour. Each
     of the three is there or not: a reference may give none of them, or its price alone. The
     price of all zones together is weighted by each zone's demand of the day, or of the whole
     run where its days are not given. */
  function daysOf(c, zone, k) {
    if (!inRun(c, zone, k)) return null;
    return once([c, k, 'days', zone].join('|'), () => {
      const C = car(c, k), n = TIME[k].days, rows = {}, from = {};
      if (zone === ALL) {
        const price = zeros(n), weight = zeros(n), plain = zeros(n);
        let priced = 0;
        for (const z of Object.values(C.zones)) {
          const d = z.daily || {};
          for (const name in d) {
            if (name === 'price' || name === 'import' || name === 'export') continue;
            const to = rows[name] || (rows[name] = zeros(n));
            for (let i = 0; i < n; i++) to[i] += d[name][i] || 0;
          }
          if (!d.price) continue;
          priced++;
          const p = d.price, demand = d.demand, flat = z.energy.demand || 0;
          for (let i = 0; i < n; i++) { const w = demand ? demand[i] || 0 : flat; price[i] += (p[i] || 0) * w; weight[i] += w; plain[i] += p[i] || 0; }
        }
        return { rows, from, price: priced ? price.map((v, i) => weight[i] > 0 ? v / weight[i] : plain[i] / priced) : null };
      }
      const d = C.zones[zone].daily || {};
      for (const name in d) if (name !== 'price' && name !== 'import' && name !== 'export') rows[name] = d[name];
      for (const b of C.borders) {
        const other = b.to === zone ? b.from : b.from === zone ? b.to : null;
        if (!other || !b.daily) continue;
        const sign = b.to === zone ? 1 : -1, to = from[other] || (from[other] = zeros(n));
        for (let i = 0; i < n; i++) to[i] += sign * (b.daily[i] || 0);
      }
      return { rows, from, price: d.price || null };
    });
  }
  const byDay = D => !!D && Object.keys(D.rows).length > 0;
  function weekly(values) {          // the mean of each seven days, and of what is left at the end
    const out = [];
    for (let i = 0; i < values.length; i += 7) {
      let sum = 0, n = 0;
      for (let j = i; j < Math.min(i + 7, values.length); j++) { sum += values[j]; n++; }
      out.push(sum / n);
    }
    return out;
  }

  /* The hours of a zone, unpacked when first asked for: base64, deflate, 32-bit steps from
     one value to the next (little-endian, as every machine a browser runs on is), then a
     running sum over each row and its scale taken off. */
  const hourSets = {};
  const unpacked = new Map();
  const hasHours = (c, zone, k) => TIME[k].step > 0 && CAN_UNPACK && !!car(c, k) && (car(c, k).hourly || []).includes(zone);
  async function hoursOf(c, zone, k) {
    const key = [c, k, zone].join('|');
    if (unpacked.has(key)) return unpacked.get(key);
    const id = 'hours-' + k + '-' + c;
    const all = hourSets[id] || (hourSets[id] = json(id) || { zones: {} });
    const z = all.zones[zone];
    if (!z || !CAN_UNPACK) return null;
    const text = atob(z.packed), bytes = new Uint8Array(text.length);
    for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
    const steps = new Int32Array(await new Response(stream).arrayBuffer());
    const n = steps.length / z.rows.length, out = { rows: {}, from: {}, price: null, n };
    z.rows.forEach((name, r) => {
      const row = new Float64Array(n), scale = z.scales[r];
      let sum = 0;
      for (let i = 0; i < n; i++) { sum += steps[r * n + i]; row[i] = sum / scale; }
      if (name === 'price') out.price = row;
      else if (name.startsWith('from:')) out.from[name.slice(5)] = row;
      else out.rows[name] = row;
    });
    unpacked.set(key, out);
    return out;
  }

  /* The steps a figure of a run shows, as the bar asks for them: days, weeks, or the hours of
     the days shown, of which a run has n. `days` turns a row of days into them, and `hours` a
     row of hours. */
  function frame(k, n) {
    const x = [];
    if (state.res === 'hourly') {
      const per = TIME[k].perDay, a = Math.min(n, state.from * per), b = Math.min(n, (state.from + state.span) * per);
      for (let i = a; i < b; i++) x.push(stepAt(i, TIME[k].step));
      return { x, per: 'hour', hours: v => Array.from(v.subarray(a, b)), days: v => x.map((_, i) => v[Math.floor((a + i) / per)] || 0) };
    }
    const week = state.res === 'weekly';
    for (let i = 0; i < TIME[k].days; i += week ? 7 : 1) x.push(dayAt(i));
    return { x, per: week ? 'week' : 'day', days: week ? weekly : (v => v) };
  }

  /* A zone's series as the bar asks for them. */
  async function view(c, zone, k) {
    if (state.res === 'hourly') {
      const H = hasHours(c, zone, k) ? await hoursOf(c, zone, k) : null;
      if (!H) return null;
      const F = frame(k, H.n);
      return { x: F.x, rows: mapValues(H.rows, F.hours), from: mapValues(H.from, F.hours), price: H.price ? F.hours(H.price) : null, per: F.per };
    }
    const D = daysOf(c, zone, k);
    if (!D) return null;
    const F = frame(k, 0);
    return { x: F.x, rows: mapValues(D.rows, F.days), from: mapValues(D.from, F.days), price: D.price ? F.days(D.price) : null, per: F.per };
  }

  /* What the storages of a zone held, or those of all zones together: a kind of storage each,
     with what it can hold, the mean of each day, and the floor and the ceiling it had to keep.
     A storage that states no floor has zero, and one that states no ceiling its volume. MWh. */
  function storesOf(c, zone, k) {
    const S = car(c, k) && car(c, k).storage;
    if (!S) return null;
    return once([c, k, 'stores', zone].join('|'), () => {
      const n = TIME[k].days, out = {};
      for (const z of zone === ALL ? Object.keys(S.zones) : S.zones[zone] ? [zone] : []) for (const label in S.zones[z]) {
        const e = S.zones[z][label];
        const o = out[label] || (out[label] = { volume: 0, start: 0, end: 0, unstated: 0, daily: zeros(n), floor: zeros(n), ceiling: zeros(n), floored: false, capped: false });
        o.volume += e.volume; o.start += e.start; o.end += e.end; o.unstated += e.unstated || 0;
        o.floored = o.floored || !!e.floor; o.capped = o.capped || !!e.ceiling;
        for (let i = 0; i < n; i++) {
          o.daily[i] += e.daily[i] || 0;
          o.floor[i] += e.floor ? e.floor[i] || 0 : 0;
          o.ceiling[i] += e.ceiling ? e.ceiling[i] || 0 : e.volume;
        }
      }
      return Object.keys(out).length ? out : null;
    });
  }
  const placeOf = l => { const i = P.order.indexOf(l); return i < 0 ? P.order.length : i; };
  const inOrder = list => list.slice().sort((a, b) => placeOf(a) - placeOf(b) || a.localeCompare(b));
  const storeLabels = (c, zone) => once([c, 'storelabels', zone].join('|'), () => {
    const seen = new Set();
    for (let k = 0; k < N; k++) for (const l in storesOf(c, zone, k) || {}) seen.add(l);
    return inOrder(Array.from(seen));
  });
  /* A zone's kinds of storage together: what they can hold, and as shares of it the end less
     the start and the mean of what they held. */
  function storeSum(c, zone, k) {
    const S = storesOf(c, zone, k);
    if (!S) return null;
    let volume = 0, start = 0, end = 0, held = 0;
    for (const l in S) {
      volume += S[l].volume; start += S[l].start; end += S[l].end;
      held += S[l].daily.reduce((a, b) => a + b, 0) / Math.max(1, S[l].daily.length);
    }
    return volume > 0 ? { volume, change: 100 * (end - start) / volume, held: 100 * held / volume } : null;
  }
  /* The levels as the bar asks for them: days, weeks, or the hours of the days shown. */
  async function levelsOf(c, zone, k) {
    const S = storesOf(c, zone, k);
    if (!S) return null;
    let H = null;
    if (state.res === 'hourly') { H = hasHours(c, zone, k) ? await hoursOf(c, zone, k) : null; if (!H) return null; }
    const F = frame(k, H ? H.n : 0), rows = {};
    for (const label in S) {
      const st = S[label], level = H ? H.rows['level:' + label] : st.daily;
      if (!level || !(st.volume > 0)) continue;
      rows[label] = { volume: st.volume, level: H ? F.hours(level) : F.days(level),
        floor: st.floored ? F.days(st.floor) : null, ceiling: st.capped ? F.days(st.ceiling) : null };
    }
    return { x: F.x, per: F.per, rows };
  }

  /* What a fuel chapter holds two deep, of a zone or of all zones together: the emissions by
     fuel, and the cost of the fuel and of its CO2 by fuel. */
  const nested = part => (c, zone, k) => !inRun(c, zone, k) ? {}
    : zone !== ALL ? car(c, k).zones[zone][part] || {} : once([c, k, part].join('|'), () => {
      const out = {};
      for (const z of Object.values(car(c, k).zones)) for (const a in z[part] || {}) for (const b in z[part][a]) {
        const to = out[a] || (out[a] = {});
        to[b] = (to[b] || 0) + z[part][a][b];
      }
      return out;
    });
  const emissionsOf = nested('emissions'), costOf = nested('cost');
  const emissionOrder = names => names.slice().sort((a, b) => (a !== 'CO2') - (b !== 'CO2') || a.localeCompare(b));

  /* The technologies a zone's figures name: nine at most, the rest together as "other".
     Chosen over every run, so that a colour and a place in the stack mean the same in each. */
  function labelsOf(c, zone) {
    return once([c, 'labels', zone].join('|'), () => {
      const total = {};
      for (let k = 0; k < N; k++) {
        const e = energyOf(c, zone, k);
        for (const name in e) {
          const [group, label] = split(name);
          if (group === 'made' || group === 'drawn') total[label] = (total[label] || 0) + Math.abs(e[name]);
        }
      }
      const ranked = Object.keys(total).sort((a, b) => total[b] - total[a]);
      const keep = new Set(ranked.slice(0, ranked.length <= 9 ? 9 : 8));
      return { all: inOrder(ranked), kept: inOrder(ranked.filter(l => keep.has(l))), rest: ranked.filter(l => !keep.has(l)) };
    });
  }

  /* ---------- the map a chapter starts with */

  /* What a map can colour its zones by, by the kind of its chapter. `f` takes a zone's numbers,
     its chapter in the run, and the zone's name. `tight`: the scale starts at the lowest zone,
     not at zero. `foot`: what the colours of a scale around zero say. */
  const meanPrice = z => z.price ? z.price.mean : null;
  const unservedShare = z => z.energy.demand ? 100 * (z.energy.unserved || 0) / z.energy.demand : 0;
  function storeShare(C, zone, f) {  // a number of each of a zone's storages, summed, as a share of what they can hold
    const S = C.storage && C.storage.zones[zone];
    if (!S) return null;
    let sum = 0, volume = 0;
    for (const l in S) { sum += f(S[l]); volume += S[l].volume; }
    return volume > 0 ? 100 * sum / volume : null;
  }
  const meanOf = v => v.reduce((a, b) => a + b, 0) / Math.max(1, v.length);
  const MEASURES = {
    carrier: [
      { key: 'price', label: 'Price, mean', unit: 'EUR/MWh', d: 1, robust: true, tight: true, f: meanPrice },
      { key: 'net', label: 'Net import', unit: 'TWh', d: 1, div: true, foot: 'Blue: the zone sent more than it took. ',
        f: z => (z.energy.import || 0) - (z.energy.export || 0) },
      { key: 'demand', label: 'Demand', unit: 'TWh', d: 1, f: z => z.energy.demand || 0 },
      { key: 'made', label: 'Made by units', unit: 'TWh', d: 1, f: z => groupTotal(z.energy, 'made') },
      { key: 'unserved', label: 'Unserved, share of demand', unit: '%', d: 2, f: unservedShare },
      { key: 'curtailed', label: 'Curtailed', unit: 'TWh', d: 2, f: z => z.energy.curtailed || 0 },
    ],
    water: [
      { key: 'inflow', label: 'Inflow', unit: 'TWh', d: 1, f: z => z.energy.inflow || 0 },
      { key: 'turbined', label: 'Turbined', unit: 'TWh', d: 1, f: z => groupTotal(z.energy, 'drawn') },
      { key: 'value', label: 'Water value, mean', unit: 'EUR/MWh', d: 1, robust: true, tight: true, f: meanPrice },
      { key: 'spill', label: 'Spilled, share of inflow', unit: '%', d: 1, f: z => z.energy.inflow ? 100 * (z.energy.spill || 0) / z.energy.inflow : 0 },
      { key: 'kept', label: 'In storage at the end, less the start', unit: '% of volume', d: 1, div: true,
        foot: 'Blue: the storages ended lower than they started. ', f: (z, C, zone) => storeShare(C, zone, e => e.end - e.start) },
    ],
    vehicles: [
      { key: 'demand', label: 'Driving', unit: 'TWh', d: 1, f: z => z.energy.demand || 0 },
      { key: 'intake', label: 'Taken from the grid', unit: 'TWh', d: 1, f: z => z.intake || 0 },
      { key: 'held', label: 'Held in the batteries, mean', unit: '% of volume', d: 0, f: (z, C, zone) => storeShare(C, zone, e => meanOf(e.daily)) },
      { key: 'price', label: 'Price at the vehicles, mean', unit: 'EUR/MWh', d: 1, robust: true, tight: true, f: meanPrice },
      { key: 'unserved', label: 'Driving not met, share', unit: '%', d: 2, f: unservedShare },
    ],
  };
  function fuelMeasures(c) {         // an emission a measure, CO2 first; then the fuel and what both cost
    const names = new Set();
    for (let k = 0; k < N; k++) for (const z of Object.values((car(c, k) || { zones: {} }).zones)) for (const e in z.emissions || {}) names.add(e);
    const of = emissionOrder(Array.from(names)).map(e => ({ key: 'em:' + e, label: cap(emissionName(e)), unit: 'Mt', d: 1,
      f: z => sumOf((z.emissions || {})[e]) }));
    return [of[0],
      { key: 'burnt', label: 'Fuel burnt', unit: 'TWh', d: 1, f: z => groupTotal(z.energy, 'drawn') },
      { key: 'co2cost', label: 'Cost of the CO2', unit: 'M EUR', d: 0, f: z => sumOf((z.cost || {}).CO2) },
      { key: 'fuelcost', label: 'Cost of the fuel', unit: 'M EUR', d: 0, f: z => sumOf((z.cost || {}).fuel) },
      ...of.slice(1)].filter(Boolean);
  }
  const measuresOf = c => once(c + '|measures', () => (kindOf(c) === 'fuel' ? fuelMeasures(c) : MEASURES[kindOf(c)] || MEASURES.carrier)
    .filter(m => RUNS.some((_, k) => car(c, k) && Object.keys(car(c, k).zones).some(z => Math.abs(m.f(car(c, k).zones[z], car(c, k), z) || 0) > 1e-9))));

  const tip = $('#tip');
  function showTip(ev, title, lines) {
    if (!tip) return;
    tip.textContent = '';
    tip.append(h('b', { text: title }), ...lines.filter(Boolean).map(l => h('small', { text: l })));
    tip.hidden = false;
    const w = tip.offsetWidth, hgt = tip.offsetHeight;
    tip.style.left = clamp(ev.clientX + 14, 6, innerWidth - w - 6) + 'px';
    tip.style.top = (ev.clientY + 16 + hgt > innerHeight ? ev.clientY - hgt - 10 : ev.clientY + 16) + 'px';
  }
  const hideTip = () => { if (tip) tip.hidden = true; };

  function netFlows(c, k) {          // a pair of zones each: the flow over the run, first to second and back
    return once([c, k, 'flows'].join('|'), () => {
      const pairs = {};
      for (const b of car(c, k) ? car(c, k).borders : []) {
        const [a, o] = b.from < b.to ? [b.from, b.to] : [b.to, b.from];
        const p = pairs[a + '|' + o] || (pairs[a + '|' + o] = { a, o, there: 0, back: 0 });
        if (b.from === a) p.there += b.energy; else p.back += b.energy;
      }
      return pairs;
    });
  }

  function drawMap(c) {
    const ch = chapters[c], k = state.run, base = state.against, C = car(c, k), dark = isDark(), here = zoneOf(c);
    /* The tick in the bar asks for the run shown less the other; a chapter the other does
       not have keeps the run's own numbers, and says so. */
    const change = MANY && state.less && !!car(c, base), alone = MANY && state.less && !change;
    const list = measuresOf(c);
    const M = list.find(m => m.key === state.measure[c]) || list[0];
    const box = $('.mapbox', ch.map), foot = $('.foot', ch.map), scale = $('.ramp', ch.map);
    box.textContent = ''; scale.textContent = ''; foot.textContent = '';
    $('.sub', ch.map).textContent = !MANY ? '' : change ? pair() : letter(k);
    if (!Object.keys(MAP.zones).length) { box.append(h('p', { class: 'empty', text: 'No map of the zones is at hand.' })); return; }
    if (!C || !M) { box.append(h('p', { class: 'empty', text: RUNS[k].label + ' has no ' + nameOf(c) + '.' })); return; }

    const zones = Object.keys(MAP.zones), on = zones.filter(z => C.zones[z]);
    const own = Object.fromEntries(on.map(z => [z, M.f(C.zones[z], C, z)]));
    const other = change ? Object.fromEntries(on.map(z => [z, car(c, base).zones[z] ? M.f(car(c, base).zones[z], car(c, base), z) : null])) : {};
    const value = change ? Object.fromEntries(on.map(z => [z, own[z] == null || other[z] == null ? null : own[z] - other[z]])) : own;
    const div = M.div || change;
    const known = on.map(z => value[z]).filter(v => v != null && isFinite(v)).sort((a, b) => a - b);
    let lo = Math.min(0, known[0] || 0), hi = known[known.length - 1] || 0, cut = false;
    if (M.tight) lo = known[0] || 0;
    const median = known[Math.floor(known.length / 2)] || 0;
    if (!div && M.robust && median > 0 && hi > 3 * median) { hi = 2 * median; cut = true; }
    const most = Math.max(...known.map(Math.abs), 1e-9);
    const shade = v => {
      if (v == null || !isFinite(v)) return cssVar('land');
      if (div) return ramp(P.div[dark ? 'dark' : 'light'], (v / most + 1) / 2);
      if (v === 0 && lo === 0) return cssVar('line');
      return ramp(P.seq[dark ? 'dark' : 'light'], hi > lo ? (v - lo) / (hi - lo) : 0.5);
    };
    const digits = most >= 100 ? 0 : M.d;
    const say = v => change ? signed(v, digits) : fmt(v, digits);

    const svg = s('svg', { viewBox: `0 0 ${MAP.width} ${MAP.height}`, role: 'img',
      'aria-label': 'Map of ' + lowerFirst(M.label) + ' by zone, ' + nameOf(c) });
    for (const p of MAP.around) svg.append(s('path', { class: 'around', d: p }));
    for (const z of zones) {
      if (!C.zones[z]) { svg.append(s('path', { class: 'zone none', d: MAP.zones[z].path })); continue; }
      const path = s('path', { class: 'zone' + (z === here ? ' sel' : ''), d: MAP.zones[z].path, fill: shade(value[z]),
        tabindex: 0, 'aria-label': z + ', ' + say(value[z]) + ' ' + M.unit });
      path.addEventListener('pointermove', ev => showTip(ev, z, change
        ? [M.label + ', ' + pair() + ': ' + signed(value[z], M.d) + ' ' + M.unit,
          letter(k) + ': ' + fmt(own[z], M.d) + ', ' + letter(base) + ': ' + fmt(other[z], M.d)]
        : [M.label + ': ' + fmt(value[z], M.d) + ' ' + M.unit, z === here ? 'Click for all zones together' : 'Click for this zone']));
      path.addEventListener('pointerleave', hideTip);
      path.addEventListener('click', () => pick(c, z));
      path.addEventListener('keydown', ev => { if (ev.key === 'Enter') pick(c, z); });
      svg.append(path);
    }
    /* The zone clicked is drawn last, so that its outline is whole. */
    const sel = $('.zone.sel', svg); if (sel) svg.append(sel);

    /* An arrow a border: which way the net flow went over the run, or which way it changed.
       How much is the arrow's width and how dark it is, never its length. Drawn from 2 % of
       the largest; every one on the borders of the zone clicked. */
    const mine = netFlows(c, k), theirs = change ? netFlows(c, base) : {}, arrows = [];
    const lines = Array.from(new Set(Object.keys(mine).concat(Object.keys(theirs)))).map(key => {
      const a = mine[key] || { there: 0, back: 0 }, b = theirs[key] || { there: 0, back: 0 };
      const [from, to] = key.split('|');
      return { key, a: from, o: to, own: a.there - a.back, other: b.there - b.back, there: a.there, back: a.back,
        v: a.there - a.back - (change ? b.there - b.back : 0) };
    });
    const max = Math.max(0, ...lines.filter(l => MAP.links[l.key]).map(l => Math.abs(l.v)));
    for (const l of lines) {
      const link = MAP.links[l.key], near = l.a === here || l.o === here, share = max ? Math.abs(l.v) / max : 0;
      if (!link || Math.abs(l.v) < 1e-6 || (!near && share < 0.02)) continue;
      const [cx, cy, wx, wy, len] = link, dir = l.v >= 0 ? 1 : -1, ux = wx * dir, uy = wy * dir;
      const from = l.v >= 0 ? l.a : l.o, to = l.v >= 0 ? l.o : l.a;
      const size = Math.sqrt(share), w = 1 + 3.2 * size, head = 5 + w * 1.3;
      const weight = Math.max(near ? 0.85 : 0, 0.45 + 0.55 * size);
      const sx = cx - ux * len / 2, sy = cy - uy * len / 2, ex = cx + ux * len / 2, ey = cy + uy * len / 2;
      const bx = ex - ux * head, by = ey - uy * head;
      const mark = s('g', { opacity: weight.toFixed(2) },
        s('line', { class: 'flowhalo', x1: sx, y1: sy, x2: bx, y2: by, 'stroke-width': w + 2, 'stroke-linecap': 'round' }),
        s('line', { class: 'flow', x1: sx, y1: sy, x2: bx, y2: by, 'stroke-width': w, 'stroke-linecap': 'round' }),
        s('path', { class: 'flowhead', d: `M${ex},${ey}L${bx - uy * head * 0.6},${by + ux * head * 0.6}L${bx + uy * head * 0.6},${by - ux * head * 0.6}Z` }));
      const hit = s('line', { x1: sx, y1: sy, x2: ex, y2: ey, stroke: 'transparent', 'stroke-width': Math.max(16, w + 10) });
      hit.addEventListener('pointermove', ev => showTip(ev, (change ? 'More net flow ' : 'Net flow ') + from + ' to ' + to, change
        ? [pair() + ': ' + energy(Math.abs(l.v)), 'net ' + l.a + ' to ' + l.o + ', ' + letter(k) + ': ' + energy(l.own),
          'net ' + l.a + ' to ' + l.o + ', ' + letter(base) + ': ' + energy(l.other)]
        : [energy(Math.abs(l.v)), l.a + ' to ' + l.o + ': ' + energy(l.there), l.o + ' to ' + l.a + ': ' + energy(l.back)]));
      hit.addEventListener('pointerleave', hideTip);
      svg.append(s('g', { class: near ? 'own' : null }, mark, hit));
      arrows.push([sx, sy, ex, ey]);
    }
    box.append(svg);

    /* A label stays on its zone's centre unless it would cover an arrow or another label;
       then it takes the nearest free place beside the centre, and none where there is none. */
    const boxes = [], places = [[0, 0], [0, -1], [0, 1], [-0.6, 0], [0.6, 0], [-0.6, -1], [0.6, -1], [-0.6, 1], [0.6, 1], [0, -2], [0, 2]];
    const onArrow = q => arrows.some(([x1, y1, x2, y2]) => {
      for (let i = 0; i <= 24; i++) {
        const px = x1 + (x2 - x1) * i / 24, py = y1 + (y2 - y1) * i / 24;
        if (px > q[0] - 1 && px < q[2] + 1 && py > q[1] - 1 && py < q[3] + 1) return true;
      }
      return false;
    });
    const onLabel = q => boxes.some(p => q[0] < p[2] && q[2] > p[0] && q[1] < p[3] && q[3] > p[1]);
    for (const z of on.slice().sort((a, b) => Math.abs(value[b] || 0) - Math.abs(value[a] || 0))) {
      const x = MAP.zones[z].at[0], y = MAP.zones[z].at[1] + 3;
      const text = s('text', { class: 'maplabel', x, y, 'text-anchor': 'middle' }, shortZone(z) + ' ' + say(value[z]));
      svg.append(text);
      let bb = null; try { bb = text.getBBox(); } catch (e) { bb = null; }
      if (!bb || !bb.width) continue;
      const at = ([dx, dy]) => [bb.x + dx * bb.width, bb.y + dy * (bb.height + 1), bb.x + bb.width + dx * bb.width, bb.y + bb.height + dy * (bb.height + 1)];
      const free = places.find(p => !onArrow(at(p)) && !onLabel(at(p)));
      if (!free) { text.remove(); continue; }
      text.setAttribute('x', x + free[0] * bb.width); text.setAttribute('y', y + free[1] * (bb.height + 1));
      boxes.push(at(free));
    }

    const stops = (div ? P.div : P.seq)[dark ? 'dark' : 'light'];
    scale.append(h('span', { text: div ? '-' + fmt(most, M.d) : fmt(lo, M.d) }),
      h('i', { class: 'bar-of', style: 'background: linear-gradient(90deg, ' + stops.join(', ') + ')' }),
      h('span', { text: (div ? '+' + fmt(most, M.d) : (cut ? 'from ' : '') + fmt(hi, M.d)) + ' ' + M.unit + (change ? ', ' + pair() : '') }));
    foot.textContent = (alone ? RUNS[base].label + ' has no ' + nameOf(c) + ': the map is of ' + letter(k) + ' alone. ' : '')
      + (change ? '' : M.foot || '')
      + (!max ? '' : change ? 'Arrows: which way the net flow across a border changed; the thickest is ' + energy(max) + '.'
        : 'Arrows: the net flow across a border over the run; the thickest is ' + energy(max) + '.');
  }

  /* ---------- the zone shown: its numbers, and what it made and drew */

  function factsOfOne(c, zone, k) {  // name, value, a line under it, and whether it is a fault
    const f = figuresOf(c, zone, k), all = zone === ALL, out = [];
    if (!f) return out;
    out.push(['Demand', energy(f.demand), all || f.peak == null ? null : 'at most ' + power(f.peak)]);
    out.push(['Made by units', energy(f.made), f.drawn ? 'and ' + energy(f.drawn) + ' drawn by units' : null]);
    if (all) {
      if (f.crossed) out.push(['Sent across borders', energy(f.crossed), f.loss ? energy(f.loss) + ' lost on the way' : null]);
      if (f.weighted != null) out.push(['Price, by demand', fmt(f.weighted, 1) + ' EUR/MWh', 'zone means from ' + fmt(f.lowest, 1) + ' to ' + fmt(f.highest, 1)]);
    } else {
      if (f.taken || f.sent) out.push([f.net >= 0 ? 'Net import' : 'Net export', energy(Math.abs(f.net)), energy(f.taken) + ' in, ' + energy(f.sent) + ' out']);
      if (f.mean != null) {
        out.push(['Price, mean', fmt(f.mean, 1) + ' EUR/MWh', [f.weighted != null ? 'by demand ' + fmt(f.weighted, 1) : '',
          f.lowest != null ? 'from ' + fmt(f.lowest, 1) + ' to ' + fmt(f.highest, 0) : ''].filter(Boolean).join('; ') || null]);
        if (f.atPenalty != null) out.push(['Hours at the penalty price', fmt(f.atPenalty, 0), fmt(f.atZero, 0) + ' at zero']);
        else if (f.atZero != null) out.push(['Hours at a price of zero', fmt(f.atZero, 0)]);
      }
    }
    if (f.unserved > 0) out.push(['Unserved', energy(f.unserved), all ? 'in ' + count(f.short, 'zone')
      : f.shortHours != null ? 'in ' + fmt(f.shortHours, 0) + ' hours, at most ' + power(f.shortPeak) : null, true]);
    else out.push(['Unserved', 'none']);
    if (f.curtailed) out.push(['Curtailed', energy(f.curtailed), 'could be made and was not']);
    const e = energyOf(c, zone, k);
    for (const [name, title] of [['inflow', 'Inflow'], ['spill', 'Spilled'], ['surplus', 'Surplus']]) if (e[name]) out.push([title, energy(e[name])]);
    return out;
  }
  function factsOfMany(c, zone) {    // a row a number, a column a run
    const all = zone === ALL, F = RUNS.map((_, k) => figuresOf(c, zone, k));
    const row = (name, f, bad) => [name, F.map(x => x ? f(x) : '-'), F.map(x => !!(x && bad && bad(x)))];
    const rows = [row('Demand', x => energy(x.demand)), row('Made by units', x => energy(x.made)),
      row('Drawn by units', x => energy(x.drawn))];
    if (all) rows.push(row('Sent across borders', x => energy(x.crossed)), row('Price, by demand', x => x.weighted == null ? '-' : fmt(x.weighted, 1)));
    else rows.push(row('Net import', x => energy(x.net)), row('Price, mean', x => x.mean == null ? '-' : fmt(x.mean, 1)),
      row('Price, by demand', x => x.weighted == null ? '-' : fmt(x.weighted, 1)),
      row('Hours at the penalty price', x => x.atPenalty == null ? '-' : fmt(x.atPenalty, 0)));
    rows.push(row('Unserved', x => x.unserved > 0 ? energy(x.unserved) : 'none', x => x.unserved > 0), row('Curtailed', x => energy(x.curtailed)));
    return rows.filter(r => r[1].some(v => v !== '-' && v !== 'none' && v !== energy(0)) || r[0] === 'Unserved');
  }

  /* The numbers of a zone in a chapter that is no carrier's, by its kind: a name, a value, a
     line under it, and whether it is a fault. */
  function priceOf(c, zone, k, how) {  // the mean price of a zone; of all zones, the zones' means by a weight
    const C = car(c, k);
    if (zone !== ALL) {
      const p = C.zones[zone].price;
      return p && p.mean != null ? [fmt(p.mean, 1) + ' EUR/MWh', 'from ' + fmt(p.lowest, 1) + ' to ' + fmt(p.highest, 0)] : null;
    }
    let sum = 0, weight = 0, lo = Infinity, hi = -Infinity;
    for (const z in C.zones) {
      const p = C.zones[z].price, w = how.weight(z);
      if (!p || p.mean == null || !(w > 0)) continue;
      sum += p.mean * w; weight += w; lo = Math.min(lo, p.mean); hi = Math.max(hi, p.mean);
    }
    return weight ? [fmt(sum / weight, 1) + ' EUR/MWh', how.by + '; zone means from ' + fmt(lo, 1) + ' to ' + fmt(hi, 1)] : null;
  }
  function lowOf(c, zone, k) {       // where a zone's storages came closest to their floor
    const S = zone !== ALL && car(c, k).storage && car(c, k).storage.zones[zone];
    let best = null;
    for (const label in S || {}) {
      const e = S[label], share = e.low ? 100 * e.low.above_floor / e.volume : null;
      if (share != null && (!best || share < best.share)) best = { share, label, day: e.low.day };
    }
    return best && ['Lowest, against its floor', best.share < 0.05 ? 'at the floor' : fmt(best.share, 1) + ' % of volume above it',
      best.label + ', ' + dayText(best.day)];
  }
  const FACTS = {
    water(c, zone, k) {
      const f = figuresOf(c, zone, k), out = [];
      if (!f) return out;
      const e = energyOf(c, zone, k), S = storeSum(c, zone, k), inflow = e.inflow || 0, came = inflow + f.made;
      out.push(['Inflow', energy(inflow)]);
      if (f.made) out.push(['Pumped in', energy(f.made)]);
      out.push(['Turbined', energy(f.drawn), came ? fmt(100 * f.drawn / came, 0) + ' % of what came in' : null]);
      if (e.spill) out.push(['Spilled', energy(e.spill), inflow ? fmt(100 * e.spill / inflow, 1) + ' % of the inflow' : null]);
      if (S) out.push(['In storage at the end', signed(S.change, 1) + ' % of volume', 'against the start; ' + energy(S.volume * 1e-6) + ' can be held']);
      const value = priceOf(c, zone, k, { by: 'by volume', weight: z => (storeSum(c, z, k) || {}).volume || 0 });
      if (value) out.push(['Water value, mean', ...value]);
      const low = lowOf(c, zone, k);
      if (low) out.push(low);
      if (e.unserved || e.surplus) out.push(['Dummy on the water', energy((e.unserved || 0) + (e.surplus || 0)),
        energy(e.unserved || 0) + ' added, ' + energy(e.surplus || 0) + ' taken away', true]);
      return out;
    },
    vehicles(c, zone, k) {
      const f = figuresOf(c, zone, k), out = [];
      if (!f) return out;
      const C = car(c, k), e = energyOf(c, zone, k), S = storeSum(c, zone, k);
      const intake = zone === ALL ? Object.values(C.zones).reduce((sum, z) => sum + (z.intake || 0), 0) : C.zones[zone].intake || 0;
      out.push(['Driving', energy(f.demand), zone === ALL || f.peak == null ? null : 'at most ' + power(f.peak)]);
      out.push(['Taken from the grid', intake ? energy(intake) : '-',
        intake && Math.abs(intake - f.made) < 5e-4 ? 'all of it reached the batteries' : energy(f.made) + ' reached the batteries']);
      if (f.drawn) out.push(['Given back to the grid', energy(f.drawn)]);
      if (S) out.push(['Held in the batteries, mean', fmt(S.held, 0) + ' % of volume', 'of the ' + energy(S.volume * 1e-6) + ' that the fleets choosing their hours can hold'],
        ['In the batteries at the end', signed(S.change, 1) + ' % of volume', 'against the start']);
      const price = priceOf(c, zone, k, { by: 'by driving', weight: z => C.zones[z].energy.demand || 0 });
      if (price) out.push(['Price at the vehicles, mean', ...price]);
      if (f.unserved > 0) out.push(['Driving not met', energy(f.unserved), zone === ALL ? 'in ' + count(f.short, 'zone')
        : f.shortHours != null ? 'in ' + fmt(f.shortHours, 0) + ' hours' : null, true]);
      else out.push(['Driving not met', 'none']);
      if (e.surplus) out.push(['Shed by a dummy', energy(e.surplus), null, true]);
      const low = lowOf(c, zone, k);
      if (low) out.push(low);
      return out;
    },
    fuel(c, zone, k) {
      const f = figuresOf(c, zone, k), out = [];
      if (!f) return out;
      const E = emissionsOf(c, zone, k), cost = costOf(c, zone, k), prices = car(c, k).emission_price || {};
      const paid = Object.values(cost.fuel || {}), bought = paid.filter(v => v > 0).reduce((a, b) => a + b, 0);
      const sold = -paid.filter(v => v < 0).reduce((a, b) => a + b, 0), emitted = sumOf(cost.CO2);
      out.push(['Fuel burnt', energy(f.drawn), 'bought for ' + million(bought)]);
      if (f.made) out.push(['Fuel sold', energy(f.made), 'for ' + million(sold) + ', by units that sell into a priced node']);
      for (const name of emissionOrder(Object.keys(E))) out.push([cap(emissionName(name)), tonnes(sumOf(E[name])),
        prices[name] == null ? 'counted, not priced' : 'at ' + fmt(prices[name], 2) + ' EUR a tonne' + (name === 'CO2' && emitted ? ': ' + million(emitted) : '')]);
      out.push(['Fuel and CO2, cost', million(bought - sold + emitted), sold ? 'the fuel bought and the CO2, less the fuel sold' : 'the fuel bought and the CO2']);
      return out;
    },
  };
  function factsAcross(c, zone, make) {  // the same numbers, a row each and a column a run
    const per = RUNS.map((_, k) => make(c, zone, k)), names = [];
    for (const list of per) for (const row of list) if (!names.includes(row[0])) names.push(row[0]);
    return names.map(name => {
      const cells = per.map(list => list.find(row => row[0] === name));
      return [name, cells.map(x => x ? x[1] : '-'), cells.map(x => !!(x && x[3]))];
    });
  }

  /* The bars under a zone's numbers, a group of them each: what was made and drawn by
     technology for a carrier, the turbines by kind of plant for the water, and the fuel with
     its CO2. A group has a heading for one run and for several, each run's numbers by label,
     and their unit; `side` is the side of the balance whose capacities give hours at full load. */
  function barsOf(c, zone) {
    const kind = kindOf(c), E = RUNS.map((_, k) => energyOf(c, zone, k));
    const of = group => E.map(e => {
      const out = {};
      for (const name in e) { const [g, l] = split(name); if (g === group) out[l] = e[name]; }
      return out;
    });
    if (kind === 'vehicles') return [];
    if (kind === 'water') return [{ one: 'Turbined, by kind of plant: energy and share', many: 'Turbined, by kind of plant: TWh', values: of('drawn'), unit: 'TWh' }];
    if (kind === 'fuel') return [
      { one: 'Burnt, by fuel: energy and share', many: 'Burnt, by fuel: TWh', values: of('drawn'), unit: 'TWh' },
      { one: 'Sold, by fuel', many: 'Sold, by fuel: TWh', values: of('made'), unit: 'TWh' },
      { one: 'CO2, by fuel: tonnes and share', many: 'CO2, by fuel: Mt', values: RUNS.map((_, k) => emissionsOf(c, zone, k).CO2 || {}), unit: 'Mt' }];
    const caps = RUNS.some((_, k) => Object.keys(capacityOf(c, zone, k)).length);
    return [{ one: 'Made, by technology: energy' + (caps ? ', share, and hours at full capacity' : ' and share'), many: 'Made, by technology: TWh',
      values: of('made'), unit: 'TWh', side: 'made' },
    { one: 'Drawn by units, beside the demand', many: 'Drawn by units, beside the demand: TWh', values: of('drawn'), unit: 'TWh', side: 'drawn' }];
  }

  function drawZone(c) {
    const ch = chapters[c], zone = zoneOf(c), all = zone === ALL, k = state.run, body = $('.zonebody', ch.zone);
    const zones = new Set(RUNS.flatMap((_, i) => car(c, i) ? Object.keys(car(c, i).zones) : []));
    $('h4', ch.zone).textContent = all ? 'All ' + zones.size + ' zones together' : zone;
    $('.back', ch.zone).hidden = all;
    const make = FACTS[kindOf(c)];
    const groups = barsOf(c, zone).filter(g => g.values.some(v => Object.values(v).some(Boolean)));
    const most = {};                 // the bars of one unit are on one scale
    for (const g of groups) most[g.unit] = Math.max(most[g.unit] || 1e-9, ...g.values.flatMap(v => Object.values(v).map(Math.abs)));
    const track = (v, g, label, thin) => h('i', { class: thin ? 'thin' : null, style: `width: ${100 * Math.abs(v || 0) / most[g.unit]}%; background: ${colourOf(label)}` });
    const labels = g => inOrder(Array.from(new Set(g.values.flatMap(v => Object.keys(v).filter(l => v[l])))));
    const out = [];

    if (!MANY) {
      out.push(h('dl', { class: 'facts' }, (make ? make(c, zone, k) : factsOfOne(c, zone, k)).map(([name, value, small, bad]) => h('div', {}, h('dt', { text: name }),
        h('dd', { class: bad ? 'bad' : null }, value, small ? h('small', { text: small }) : null)))));
      /* A bar a label, with its share of the group and, of a unit's capacity, its hours at full load. */
      const mw = capacityOf(c, zone, 0), hours = TIME[0].hours;
      for (const g of groups) {
        const v = g.values[0], total = sumOf(v);
        out.push(h('h5', { text: g.one }), h('div', { class: 'mix' }, labels(g).flatMap(l => {
          const full = g.side && mw[g.side + ':' + l];
          return [h('span', { text: l }), h('span', { class: 'track' }, track(v[l], g, l)),
            h('span', { class: 'n', text: g.unit === 'Mt' ? tonnes(v[l]) : energy(v[l]) }),
            h('span', { class: 'm', text: (total ? fmt(100 * v[l] / total, 0) + ' %' : '') + (full && hours ? ' · ' + fmt(v[l] * 1e6 / full, 0) + ' h' : '') })];
        })));
      }
    } else {
      const head = h('tr', {}, h('th', {}), RUNS.map((_, i) => h('th', { class: 'n' + (i === k ? ' on' : '') }, chip(i))));
      out.push(h('table', { class: 'data sides' }, h('thead', {}, head), h('tbody', {}, (make ? factsAcross(c, zone, make) : factsOfMany(c, zone)).map(([name, values, bad]) =>
        h('tr', {}, h('td', { text: name }), values.map((v, i) => h('td', { class: 'n' + (bad[i] ? ' bad' : '') + (i === k ? ' on' : ''), text: v })))))));
      /* A label a row, a bar a run, the bars of one unit on one scale. */
      const style = `grid-template-columns: max-content minmax(60px, 1fr) repeat(${N}, max-content)`;
      const top = () => [h('span', {}), h('span', {}), ...RUNS.map((_, i) => h('span', { class: 'n' }, chip(i)))];
      groups.forEach((g, j) => {
        const digits = v => Math.abs(v) >= 100 ? 0 : g.unit === 'Mt' && Math.abs(v) < 10 ? 2 : 1;
        out.push(h('h5', { text: g.many + (j ? '' : ', a bar a run from ' + letter(0) + ' down') }), h('div', { class: 'mix', style }, top(), labels(g).flatMap(l => [
          h('span', { text: l }), h('span', { class: 'track' }, g.values.map(v => track(v[l], g, l, true))),
          ...g.values.map((v, i) => h('span', { class: 'n' + (i === k ? ' on' : ''), text: v[l] ? fmt(v[l], digits(v[l])) : '-' }))])));
      });
    }
    body.replaceChildren(...out);
  }

  /* One legend a chapter: the colours of its figures of the balance, for the zone shown. */
  function drawLegend(c) {
    const ch = chapters[c], zone = zoneOf(c), L = labelsOf(c, zone), E = RUNS.map((_, k) => energyOf(c, zone, k));
    /* In the run's sum, or on some day: what a storage took and gave back may sum to nothing. */
    const any = name => E.some(e => e[name]) || RUNS.some((_, k) => { const D = daysOf(c, zone, k); return !!D && alive(D.rows[name]); });
    const key = label => h('span', {}, h('i', { style: 'background: ' + colourOf(label) }), label);
    const out = L.kept.map(key);
    if (L.rest.length) out.push(key('other'));
    if (zone !== ALL && (any('import') || any('export'))) out.push(h('span', {}, h('i', { style: 'background: ' + colourOf('net import') }), 'net import, or export below zero'));
    for (const name of ['inflow', 'unserved', 'stored', 'spill', 'surplus', 'loss']) if (any(name)) out.push(key(name));
    if (any('demand')) out.push(h('span', {}, h('i', { class: 'line' }), wordsOf(c).demand));
    ch.legend.replaceChildren(...out);
  }

  /* ---------- the figures */

  function ready(card, text) {       // a panel with a figure, or with a line saying why it has none
    const plot = $('.plot', card.el), note = $('.empty', card.el);
    if (note) note.remove();
    plot.hidden = !!text;
    plot.style.height = '';
    if (text) {
      if (window.Plotly) Plotly.purge(plot);
      delete plot.dataset.bound;
      plot.after(h('p', { class: 'empty', text }));
      $('.foot', card.el).textContent = '';
    }
    return plot;
  }
  function none(c, zone, k) {        // why a run has nothing to draw for a zone
    const who = (MANY ? RUNS[k].label : 'The run'), what = nameOf(c);
    if (!inRun(c, zone, k)) return who + ' has no ' + what + (zone === ALL ? '.' : ' in ' + zone + '.');
    return 'The page carries no hours of ' + (zone === ALL ? 'all zones together' : zone) + (MANY ? ' for ' + RUNS[k].label : '') + '.';
  }
  /* Why a run has no figure over time: it gives its sums over the run only. */
  const sumsOnly = (c, k, what) => (MANY ? RUNS[k].label : 'This summary') + ' gives ' + nameOf(c)
    + ' as sums over the run: no ' + what + ' by the day.';
  /* The axis of a figure over time. Its floating legend is headed with what is under the
     pointer: "day: 185", or the week or the hour, as dates where the runs have them. */
  function xAxis(V) {
    if (FIRST === null) return { title: { text: V.per === 'hour' ? 'hour of the run' : 'day of the run' },
      unifiedhovertitle: { text: (V.per === 'week' ? 'week from day' : V.per) + ': %{x}' } };
    const format = V.per === 'hour' ? '%-d %b %Y %H:%M' : '%-d %b %Y';
    return { type: 'date', hoverformat: format, unifiedhovertitle: { text: (V.per === 'week' ? 'week from' : V.per) + ': %{x|' + format + '}' } };
  }
  /* What a part of a stack says in the floating legend: its name and its value, and nothing at
     a step where it is nothing, for a part that is above zero on some days and below it on
     others is two traces. Written here and not left to a template: Plotly gives a trace with a
     template no way to stay out of a step, and takes no format with a sign in it. */
  const says = (y, name, word) => {
    const shown = y.map(v => Math.abs(v) >= 0.005);
    return { hovertext: y.map((v, i) => shown[i] ? name + ' : ' + word(v) : ''), hoverinfo: shown.map(on => on ? 'text' : 'none') };
  };
  const revision = () => state.res + (state.res === 'hourly' ? '|' + state.from + '|' + state.span : '');
  const mean = V => V.per === 'hour' ? '' : ', mean of the ' + V.per;
  const where = zone => zone === ALL ? 'all zones' : zone;
  function fill(label) {
    const out = { fillcolor: colourOf(label), line: { width: 0, shape: 'hv', color: colourOf(label) } };
    const shape = patternOf(label);
    if (shape) out.fillpattern = { shape, fillmode: 'overlay', fgcolor: cssVar('surface'), fgopacity: 0.6, size: 6, solidity: 0.3 };
    return out;
  }
  const lineOf = (x, y, name, unit, by) => ({ type: 'scatter', mode: 'lines', x, y: y.map(a => a / by), name,
    line: { color: cssVar('ink'), width: 1.2, shape: 'hv' }, hovertemplate: '%{y:,.2f} ' + unit + '<extra>' + name + '</extra>' });
  function react(card, plot, data, layout) {
    Plotly.react(plot, data, merge(baseLayout(), layout), config(card.key));
    /* A figure drawn into a panel that has changed its height since takes the new one. */
    if (plot._fullLayout && Math.abs(plot._fullLayout.height - plot.clientHeight) > 2) Plotly.Plots.resize(plot);
    if (!plot.dataset.bound) {       // a click on a day opens its hours
      plot.dataset.bound = '1';
      plot.on('plotly_click', ev => {
        const pt = ev.points && ev.points[0];
        if (!pt || pt.data.type === 'bar' || !card.timed || state.res === 'hourly' || !WITH_HOURS || !CAN_UNPACK) return;
        openHours(pt.pointNumber * (state.res === 'weekly' ? 7 : 1));
      });
    }
  }

  /* What a view adds to a zone's balance and what it takes from it, a part each: a label,
     its values and its side. Above zero is what met the demand; below it what else took
     energy; the two together are the demand. Of fuel, what units burnt is above zero and
     what they sold below it. */
  function partsOf(V, L, kind) {
    const n = V.x.length, parts = [];
    const group = (name, sign) => {
      for (const l of L.kept) parts.push([l, V.rows[name + ':' + l] || null, sign, name]);
      const other = zeros(n); let any = false;
      for (const l of L.rest) { const v = V.rows[name + ':' + l]; if (v) { any = true; for (let i = 0; i < n; i++) other[i] += v[i]; } }
      parts.push(['other', any ? other : null, sign, name]);
    };
    group(kind === 'fuel' ? 'drawn' : 'made', 1);
    group(kind === 'fuel' ? 'made' : 'drawn', -1);
    parts.push(['inflow', V.rows.inflow || null, 1, '']);
    const stored = V.rows.stored;
    parts.push(['from store', stored ? stored.map(v => Math.max(0, -v)) : null, 1, '']);
    parts.push(['stored', stored ? stored.map(v => Math.max(0, v)) : null, -1, '']);
    const net = zeros(n);
    for (const o in V.from) for (let i = 0; i < n; i++) net[i] += V.from[o][i];
    parts.push(['net import', net.map(v => Math.max(0, v)), 1, '']);
    parts.push(['net export', net.map(v => Math.max(0, -v)), -1, '']);
    parts.push(['unserved', V.rows.unserved || null, 1, '']);
    for (const name of ['spill', 'surplus', 'loss']) parts.push([name, V.rows[name] || null, -1, '']);
    return parts;
  }
  const alive = v => !!v && v.some(a => Math.abs(a) > 1e-9);
  const unitOf = peak => peak >= 2000 ? ['GW', 1000] : ['MW', 1];

  async function drawBalance(c, card, token) {
    const zone = zoneOf(c), k = state.run, V = await view(c, zone, k);
    if (card.token !== token) return;
    $('.sub', card.el).textContent = where(zone) + (MANY ? ', ' + letter(k) : '');
    if (!V) { ready(card, none(c, zone, k)); return; }
    if (!byDay(V)) { ready(card, sumsOnly(c, k, 'balance')); return; }
    const plot = ready(card), n = V.x.length, parts = partsOf(V, labelsOf(c, zone), kindOf(c)).filter(p => alive(p[1]));
    let peak = 0;
    for (let i = 0; i < n; i++) peak = Math.max(peak, parts.reduce((sum, p) => sum + (p[2] > 0 ? p[1][i] : 0), 0));
    const [unit, by] = unitOf(peak);
    /* What units drew, or sold, is named so: a battery is in the stack twice, as what it made and as what it drew. */
    const below = kindOf(c) === 'fuel' ? ['made', ', sold'] : ['drawn', ', drawn'];
    const data = parts.map(([label, v, sign, group]) => {
      const y = v.map(a => sign * a / by);
      return Object.assign({ type: 'scatter', mode: 'lines', x: V.x, y, name: label, stackgroup: sign > 0 ? 'up' : 'down' },
        says(y, label + (group === below[0] ? below[1] : ''), v => fmt(v, 2) + ' ' + unit), fill(label));
    });
    if (alive(V.rows.demand)) data.push(lineOf(V.x, V.rows.demand, wordsOf(c).demand, unit, by));
    react(card, plot, data, { hovermode: 'x unified', uirevision: revision(), xaxis: xAxis(V), yaxis: { title: { text: unit + wordsOf(c).of + mean(V) } } });
  }

  /* The run shown less the run it is set against, part by part: what was made more is above
     zero and what was made less below it, and the two together are the change in demand. */
  async function drawChange(c, card, token) {
    const zone = zoneOf(c), k = state.run, base = state.against;
    const sums = [k, base].find(i => inRun(c, zone, i) && !byDay(daysOf(c, zone, i)));
    if (sums !== undefined && inRun(c, zone, k) && inRun(c, zone, base)) { changeOverRun(c, card, zone, k, base, sums); return; }
    const [V, W] = await Promise.all([view(c, zone, k), view(c, zone, base)]);
    if (card.token !== token) return;
    $('.sub', card.el).textContent = where(zone) + ', ' + pair();
    if (!V) { ready(card, none(c, zone, k)); return; }
    if (!W) { ready(card, none(c, zone, base)); return; }
    if (V.x.length !== W.x.length) { ready(card, 'The two runs do not cover the same days.'); return; }
    const plot = ready(card), n = V.x.length, L = labelsOf(c, zone), kind = kindOf(c), mine = partsOf(V, L, kind), theirs = partsOf(W, L, kind);
    const below = kind === 'fuel' ? ['made', ', sold'] : ['drawn', ', drawn'];
    const rows = mine.map(([label, v, sign, group], j) => {
      const w = theirs[j][1], d = zeros(n);
      for (let i = 0; i < n; i++) d[i] = sign * ((v ? v[i] : 0) - (w ? w[i] : 0));
      return [label, d, group === below[0] ? below[1] : ''];
    }).filter(r => alive(r[1]));
    let peak = 0;
    for (let i = 0; i < n; i++) peak = Math.max(peak, rows.reduce((sum, r) => sum + Math.abs(r[1][i]), 0));
    const [unit, by] = unitOf(peak), data = [];
    for (const [label, d, what] of rows) for (const sign of [1, -1]) {
      const y = d.map(a => sign * Math.max(0, sign * a) / by);
      if (alive(y)) data.push(Object.assign({ type: 'scatter', mode: 'lines', x: V.x, y, name: label, stackgroup: sign > 0 ? 'up' : 'down' },
        says(y, label + what, v => signed(v, 2) + ' ' + unit), fill(label)));
    }
    if (V.rows.demand && W.rows.demand) {
      const d = V.rows.demand.map((a, i) => a - W.rows.demand[i]), name = wordsOf(c).demand;
      if (alive(d)) data.push(Object.assign(lineOf(V.x, d, name, unit, by),
        { text: d.map(v => signed(v / by, 2)), hovertemplate: '%{text} ' + unit + '<extra>' + name + '</extra>' }));
    }
    react(card, plot, data, { hovermode: 'x unified', uirevision: revision(), xaxis: xAxis(V),
      yaxis: { title: { text: unit + mean(V) + '; ' + pair() } } });
  }

  /* The same change over the whole run, a bar a part, where one of the two gives its sums
     and no days. A bar to the right met more of the demand: more made, more imported, less
     drawn by units. The bar of the demand is the sum of the others. */
  function changeOverRun(c, card, zone, k, base, sums) {
    const a = energyOf(c, zone, k), b = energyOf(c, zone, base), L = labelsOf(c, zone), rows = [];
    const add = (label, mine, theirs, sign, what) => {
      if (Math.abs(mine - theirs) >= 5e-4) rows.push({ label, name: label + (what || ''), v: sign * (mine - theirs), mine, theirs });
    };
    const net = e => (e.import || 0) - (e.export || 0);
    add('demand', a.demand || 0, b.demand || 0, 1);
    for (const l of L.all) add(l, a['made:' + l] || 0, b['made:' + l] || 0, 1);
    add('inflow', a.inflow || 0, b.inflow || 0, 1);
    add('net import', net(a), net(b), 1);
    add('unserved', a.unserved || 0, b.unserved || 0, 1);
    for (const l of L.all) add(l, a['drawn:' + l] || 0, b['drawn:' + l] || 0, -1, ', drawn');
    for (const name of ['stored', 'spill', 'surplus', 'loss']) add(name, a[name] || 0, b[name] || 0, -1);
    $('.sub', card.el).textContent = where(zone) + ', ' + pair() + ', over the run';
    if (!rows.length) { ready(card, 'Nothing differs by a gigawatt-hour.'); return; }
    const plot = ready(card), ink = cssVar('ink');
    if (rows.length > 16) plot.style.height = rows.length * 17 + 70 + 'px';     // a bar keeps its name
    const marker = { color: rows.map(r => r.label === 'demand' ? ink : colourOf(r.label)) };
    if (rows.some(r => patternOf(r.label))) marker.pattern = { shape: rows.map(r => patternOf(r.label)), fillmode: 'overlay',
      fgcolor: cssVar('surface'), fgopacity: 0.6, size: 6, solidity: 0.3 };
    const data = [{ type: 'bar', orientation: 'h', y: rows.map(r => r.name), x: rows.map(r => r.v), marker,
      customdata: rows.map(r => [letter(k) + ' ' + energy(r.mine) + ', ' + letter(base) + ' ' + energy(r.theirs), signed(r.v, 2)]),
      hovertemplate: '%{customdata[1]} TWh<br>%{customdata[0]}<extra>%{y}</extra>' }];
    react(card, plot, data, { bargap: 0.25, uirevision: 'run', yaxis: { autorange: 'reversed', type: 'category', dtick: 1, tickfont: { size: 11 } },
      xaxis: { title: { text: 'TWh over the run; ' + pair() } } });
    $('.foot', card.el).textContent = RUNS[sums].label + ' gives its balance as sums over the run, so this is the change over the whole run. '
      + 'A bar to the right met more of the demand: more made or imported, less drawn by units.';
  }

  /* A line a run; the run shown is the heavy one. The axis is cut where a few hours at the
     penalty would flatten every other hour, and says so. */
  function priceLines(card, plot, rows, per, layout, left) {
    const every = rows.flatMap(r => r.y).sort((a, b) => a - b);
    const top = every[every.length - 1], q = every[Math.floor(0.95 * (every.length - 1))], low = Math.min(0, every[0]);
    const cut = q > 0 && top > 2.5 * q ? 1.6 * q : null;
    const data = rows.map(r => ({ type: 'scatter', mode: 'lines', x: r.x, y: r.y, name: letter(r.k) + ' · ' + RUNS[r.k].label,
      line: { color: slot(MANY ? r.k : 0), width: r.k === state.run ? 2 : 1.2, shape: r.shape }, opacity: r.k === state.run ? 1 : 0.8,
      hovertemplate: '%{y:,.1f} EUR/MWh<extra>' + (MANY ? letter(r.k) : '') + '</extra>' }));
    react(card, plot, data, merge({ hovermode: 'x', showlegend: MANY, legend: legendAbove, margin: { t: MANY ? 4 : 8 },
      yaxis: { title: { text: 'EUR/MWh' + per }, range: cut ? [low, cut] : undefined, rangemode: 'tozero' } }, layout));
    $('.foot', card.el).textContent = [cut ? 'The axis is cut at ' + fmt(cut, 0) + ': the highest shown is ' + fmt(top, 0) + ' EUR/MWh.' : '',
      (left || []).length ? 'Not drawn, having no price by the ' + (state.res === 'hourly' ? 'hour' : 'day') + ' here: ' + left.join(', ') + '.' : '']
      .filter(Boolean).join(' ');
  }
  async function drawPrice(c, card, token) {
    const zone = zoneOf(c), views = await Promise.all(RUNS.map((_, k) => view(c, zone, k)));
    if (card.token !== token) return;
    $('.sub', card.el).textContent = zone === ALL ? wordsOf(c).priceBy : zone;
    const rows = views.map((V, k) => V && V.price && { k, x: V.x, y: V.price, shape: 'hv' }).filter(Boolean);
    if (!rows.length) { ready(card, views[state.run] ? sumsOnly(c, state.run, 'price') : none(c, zone, state.run)); return; }
    const V = views[rows[0].k];
    const left = RUNS.map((r, k) => inRun(c, zone, k) && !rows.some(row => row.k === k) ? r.label : null).filter(Boolean);
    priceLines(card, ready(card), rows, mean(V), { hovermode: 'x unified', uirevision: revision(), xaxis: xAxis(V) }, left);
  }
  /* How the price was spread over the run: every hour's, or every day's, the dearest first. */
  async function drawSpread(c, card, token) {
    const zone = zoneOf(c);
    const hours = await Promise.all(RUNS.map((_, k) => hasHours(c, zone, k) ? hoursOf(c, zone, k) : null));
    if (card.token !== token) return;
    const byHour = RUNS.every((_, k) => !inRun(c, zone, k) || hours[k]);
    const rows = RUNS.map((_, k) => {
      const D = byHour ? hours[k] : daysOf(c, zone, k);
      if (!D || !D.price) return null;
      const y = Array.from(D.price).sort((a, b) => b - a);
      return { k, y, x: y.map((_, i) => 100 * (i + 0.5) / y.length), shape: 'linear' };
    }).filter(Boolean);
    const per = byHour ? 'hours' : 'days';
    $('.sub', card.el).textContent = (zone === ALL ? 'all zones, by demand' : zone) + ', by ' + per.slice(0, -1);
    if (!rows.length) { ready(card, inRun(c, zone, state.run) ? sumsOnly(c, state.run, 'price') : none(c, zone, state.run)); return; }
    priceLines(card, ready(card), rows, '', { xaxis: { title: { text: '% of the ' + per + ' of the run, the dearest first' }, range: [0, 100] } });
  }

  /* What a zone took from each neighbour, above zero, and sent to it, below. */
  async function drawExchange(c, card, token) {
    const zone = zoneOf(c), k = state.run;
    $('.sub', card.el).textContent = zone === ALL ? '' : zone + (MANY ? ', ' + letter(k) : '');
    if (zone === ALL) { ready(card, 'A click on a zone shows what it exchanged with each of its neighbours.'); return; }
    if (!inRun(c, zone, k)) { ready(card, none(c, zone, k)); return; }
    const year = daysOf(c, zone, k).from, others = Object.keys(year);
    if (!others.length) {
      const bordered = car(c, k).borders.some(b => b.from === zone || b.to === zone);
      ready(card, bordered ? sumsOnly(c, k, 'exchange') : zone + ' has no border on this carrier.');
      return;
    }
    const V = await view(c, zone, k);
    if (card.token !== token) return;
    if (!V) { ready(card, none(c, zone, k)); return; }
    const plot = ready(card), n = V.x.length;
    const size = o => year[o].reduce((sum, v) => sum + Math.abs(v), 0);
    const ranked = others.sort((a, b) => size(b) - size(a));
    const kept = ranked.slice(0, ranked.length <= 8 ? 8 : 7), rest = ranked.slice(kept.length);
    const rows = kept.map((o, i) => [o, V.from[o] || zeros(n), slot(i)]);
    if (rest.length) {
      const sum = zeros(n);
      for (const o of rest) for (let i = 0; i < n; i++) sum[i] += (V.from[o] || [])[i] || 0;
      rows.push([rest.length + ' others', sum, colourOf('other thermal')]);
    }
    let peak = 0;
    const net = zeros(n);
    for (const [, v] of rows) for (let i = 0; i < n; i++) net[i] += v[i];
    for (let i = 0; i < n; i++) peak = Math.max(peak, rows.reduce((sum, [, v]) => sum + Math.abs(v[i]), 0));
    const [unit, by] = unitOf(peak), data = [];
    for (const [o, v, colour] of rows) for (const [sign, stack] of [[1, 'in'], [-1, 'out']]) {
      const y = v.map(a => sign * Math.max(0, sign * a) / by);
      data.push(Object.assign({ type: 'scatter', mode: 'lines', x: V.x, y, name: o, legendgroup: o,
        showlegend: sign === 1, stackgroup: stack, fillcolor: colour, line: { width: 0, shape: 'hv', color: colour } },
        says(y, (sign === 1 ? 'from ' : 'to ') + o, v => fmt(v, 2) + ' ' + unit)));
    }
    data.push(lineOf(V.x, net, 'net import', unit, by));
    react(card, plot, data, { hovermode: 'x unified', uirevision: revision(), xaxis: xAxis(V), showlegend: true, legend: legendAbove,
      margin: { t: 4 }, yaxis: { title: { text: unit + mean(V) + '; import above zero' } } });
  }

  /* What the storages held, each kind as a share of what it can hold, so that a small storage
     reads as well as a large one. With one kind of storage there is a line a run. With several
     there is a line a kind: solid for the run shown, dashed for the run it is set against.
     Dotted are the floor and the ceiling the run shown had to keep. The figure is the run
     shown's: where that run has no levels, as a reference has none, the card says so and draws
     nothing, as a map does of a chapter the run does not have. */
  async function drawStorage(c, card, token) {
    const zone = zoneOf(c), k = state.run, labels = storeLabels(c, zone), one = labels.length === 1;
    const shown = !MANY ? [k] : one ? RUNS.map((_, i) => i) : [k, state.against];
    const views = await Promise.all(shown.map(i => levelsOf(c, zone, i)));
    if (card.token !== token) return;
    const first = views[shown.indexOf(k)], others = shown.filter((i, j) => i !== k && views[j]);
    $('.sub', card.el).textContent = where(zone) + (!MANY || (first && one && others.length) ? ''
      : ', ' + letter(k) + (first && others.length ? ' and ' + letter(others[0]) : ''));
    /* Why a run has no line: it gives no levels at all, or the page has no hours of it. */
    const without = (i, lettered) => storesOf(c, zone, i) ? none(c, zone, i)
      : (!MANY ? 'The run' : (lettered ? letter(i) + ' · ' : '') + RUNS[i].label) + ' has no storage levels' + (zone === ALL ? '' : ' in ' + zone) + '.';
    if (!labels.length) { ready(card, 'No storage here in ' + where(zone) + '.'); return; }
    if (!first) { ready(card, without(k)); return; }
    const plot = ready(card), data = [], edges = new Set(), share = (v, volume) => v.map(a => 100 * a / volume);
    shown.forEach((i, j) => {
      const V = views[j];
      if (!V) return;
      for (const label of labels) {
        const r = V.rows[label];
        if (!r) continue;
        const colour = one && MANY ? slot(i) : colourOf(label);
        const name = one && MANY ? letter(i) + ' · ' + RUNS[i].label : label + (MANY ? ', ' + letter(i) : '');
        /* The floating legend has a row a line: a kind's floor and ceiling are said in its row. */
        const kept = i !== k ? [] : [[r.floor, 'floor'], [r.ceiling, 'ceiling']].filter(e => e[0]);
        const text = r.level.map((a, j) => energy(a * 1e-6) + kept.map(([edge, what]) => ', ' + what + ' ' + fmt(100 * edge[j] / r.volume, 0) + ' %').join(''));
        data.push({ type: 'scatter', mode: 'lines', x: V.x, y: share(r.level, r.volume), text, name,
          line: { color: colour, width: i === k ? 2 : 1.3, dash: !one && i !== k ? DASHED : 'solid' },
          hovertemplate: '%{y:.1f} %, %{text}<extra>' + name + '</extra>' });
        for (const [edge, what] of kept) {
          edges.add(what);
          data.push({ type: 'scatter', mode: 'lines', x: V.x, y: share(edge, r.volume), name: label + ', ' + what, showlegend: false,
            line: { color: colour, width: 1, dash: 'dot' }, hoverinfo: 'skip' });
        }
      }
    });
    const named = data.filter(d => d.showlegend !== false).length;
    react(card, plot, data, { hovermode: 'x unified', uirevision: revision(), xaxis: xAxis(first), showlegend: named > 1, legend: legendOfLines,
      margin: { t: named > 1 ? 4 : 8 }, yaxis: { title: { text: '% of what it can hold' + mean(first) }, range: [0, 103] } });
    const S = storesOf(c, zone, k) || {}, sizes = labels.filter(l => S[l]).map(l => l + ' ' + energy(S[l].volume * 1e-6));
    const unstated = labels.filter(l => S[l] && S[l].unstated > 0);
    $('.foot', card.el).textContent = shown.filter(i => i !== k && !others.includes(i)).map(i => without(i, true)).concat([
      sizes.length ? 'Can hold' + (MANY ? ' in ' + letter(k) : '') + ': ' + sizes.join(', ') + '.' : '',
      edges.size ? 'Dotted: the ' + Array.from(edges).join(' and the ') + ' it had to keep' + (MANY ? ' in ' + letter(k) : '') + '.' : '',
      !one && others.length ? 'Dashed: ' + letter(others[0]) + '.' : '',
      named > 1 ? 'A click on a name above takes its line away.' : '',
      unstated.length ? 'The input states no volume for ' + unstated.join(', ') + ': the highest level of the run stands for it.' : '',
    ]).filter(Boolean).join(' ');
  }

  /* A mean day of the vehicles over the whole run: what was charged and what they drove in
     each hour of the day, and on the axis to the right what the batteries held. */
  async function drawDay(c, card, token) {
    const zone = zoneOf(c), k = state.run;
    const hours = await Promise.all(RUNS.map((_, i) => hasHours(c, zone, i) ? hoursOf(c, zone, i) : null));
    if (card.token !== token) return;
    $('.sub', card.el).textContent = where(zone) + ', over the run';
    if (!hours[k]) { ready(card, none(c, zone, k)); return; }
    const plot = ready(card), lines = [], held = [];
    const day = (row, i) => {        // the mean of each hour of the day, the day starting at midnight
      const per = TIME[i].perDay, first = Math.round(TIME[i].offset / TIME[i].step), sum = zeros(per), n = zeros(per);
      for (let j = 0; j < row.length; j++) { const at = (first + j) % per; sum[at] += row[j]; n[at]++; }
      return sum.map((v, j) => n[j] ? v / n[j] : 0);
    };
    hours.forEach((H, i) => {
      if (!H) return;
      const x = zeros(TIME[i].perDay).map((_, j) => j * TIME[i].step), tag = MANY ? ', ' + letter(i) : '', S = storesOf(c, zone, i) || {};
      const total = group => {
        const out = new Float64Array(H.n);
        for (const name in H.rows) if (split(name)[0] === group) for (let j = 0; j < H.n; j++) out[j] += H.rows[name][j];
        return out;
      };
      const add = (row, name, colour, dash) => {
        if (alive(row)) lines.push({ x, y: day(row, i), name: name + tag, line: { color: MANY ? slot(i) : colour, width: i === k ? 2 : 1.3, dash } });
      };
      add(total('made'), 'charging', colourOf('charging'), 'solid');
      add(total('drawn'), 'given back', colourOf('to the grid'), DASHED);
      if (i === k && H.rows.demand) lines.push({ x, y: day(H.rows.demand, i), name: 'driving' + tag, line: { color: cssVar('ink'), width: 1.2 } });
      for (const label in S) {
        const row = H.rows['level:' + label];
        if (row && S[label].volume > 0) held.push({ x, y: day(row, i).map(v => 100 * v / S[label].volume), name: 'held' + tag,
          line: { color: MANY ? slot(i) : colourOf(label), width: i === k ? 1.8 : 1.2, dash: 'dot' } });
      }
    });
    const [unit, by] = unitOf(Math.max(0, ...lines.flatMap(l => l.y)));
    const data = lines.map(l => Object.assign({ type: 'scatter', mode: 'lines', hovertemplate: '%{y:,.2f} ' + unit + '<extra>' + l.name + '</extra>' },
      l, { y: l.y.map(v => v / by) }))
      .concat(held.map(l => Object.assign({ type: 'scatter', mode: 'lines', yaxis: 'y2', hovertemplate: '%{y:.0f} % held<extra>' + l.name + '</extra>' }, l)));
    const right = merge(baseLayout().yaxis, { overlaying: 'y', side: 'right', showgrid: false, rangemode: 'tozero',
      title: { text: '% of what the batteries can hold' } });
    react(card, plot, data, { hovermode: 'x unified', showlegend: true, legend: legendOfLines, margin: { t: 4 },
      xaxis: { title: { text: 'hour of the day, in the model\'s time' }, dtick: 3, range: [-0.5, 23.5], unifiedhovertitle: { text: 'hour: %{x}' } },
      yaxis: { title: { text: unit + ', mean of the hour' }, rangemode: 'tozero' }, yaxis2: held.length ? right : undefined });
    $('.foot', card.el).textContent = held.length ? 'Dotted, to the right: what the batteries of the fleets that choose their hours held.' : '';
  }

  /* The CO2 of the fuel burnt in the run shown, a band a fuel; with several runs, a line a run
     is the whole of it. */
  async function drawCO2(c, card, token) {
    const zone = zoneOf(c), k = state.run, views = await Promise.all(RUNS.map((_, i) => view(c, zone, i)));
    if (card.token !== token) return;
    $('.sub', card.el).textContent = where(zone) + (MANY ? ', ' + letter(k) : '');
    const V = views[k];
    if (!V) { ready(card, none(c, zone, k)); return; }
    const of = W => Object.keys(W.rows).filter(name => split(name)[0] === 'co2' && alive(W.rows[name]));
    const names = of(V);
    if (!names.length) { ready(card, 'No CO2 from fuel in ' + where(zone) + (MANY ? ' in ' + RUNS[k].label : '') + '.'); return; }
    const plot = ready(card), n = V.x.length, whole = W => { const sum = zeros(W.x.length); for (const name of of(W)) for (let i = 0; i < sum.length; i++) sum[i] += W.rows[name][i]; return sum; };
    const totals = views.map(W => W ? whole(W) : null), top = Math.max(0, ...totals.filter(Boolean).flat());
    const [unit, by] = top >= 2000 ? ['kt an hour', 1000] : ['t an hour', 1];
    const labels = inOrder(names.map(name => split(name)[1]));
    const data = labels.map(label => {
      const y = V.rows['co2:' + label].map(a => a / by);
      return Object.assign({ type: 'scatter', mode: 'lines', x: V.x, y, name: label, stackgroup: 'up' },
        says(y, label, v => fmt(v, 2) + ' ' + unit), fill(label));
    });
    if (MANY) totals.forEach((y, i) => {
      if (y && y.length === n) data.push({ type: 'scatter', mode: 'lines', x: V.x, y: y.map(a => a / by), name: letter(i),
        line: { color: slot(i), width: i === k ? 2 : 1.2, shape: 'hv' }, hovertemplate: '%{y:,.2f} ' + unit + '<extra>all, ' + letter(i) + '</extra>' });
    });
    react(card, plot, data, { hovermode: 'x unified', uirevision: revision(), xaxis: xAxis(V), yaxis: { title: { text: unit + mean(V) }, rangemode: 'tozero' } });
    const price = (car(c, k).emission_price || {}).CO2;
    $('.foot', card.el).textContent = [price != null ? 'A tonne costs ' + fmt(price, 2) + ' EUR' + (MANY ? ' in ' + letter(k) : '') + '.' : '',
      MANY ? 'A line a run: all of its CO2 from fuel.' : ''].filter(Boolean).join(' ');
  }

  /* The figures of a chapter, by its kind. A chapter with an odd number of them has its last
     across the row. */
  function chapterFigures(c) {
    const kind = kindOf(c), W = wordsOf(c);
    const stores = RUNS.some((_, k) => car(c, k) && car(c, k).storage && Object.keys(car(c, k).storage.zones).length);
    const balance = { key: 'balance', title: W.balance, draw: drawBalance, timed: true };
    const change = MANY && { key: 'change', title: 'What changed', draw: drawChange, timed: true };
    const price = { key: 'price', title: W.price, draw: drawPrice, timed: true };
    const storage = stores && { key: 'storage', title: W.storage, draw: drawStorage, timed: true };
    const list = (kind === 'water' ? [balance, change, price, storage]
      : kind === 'vehicles' ? [balance, change, storage, { key: 'day', title: 'A mean day', draw: drawDay, timed: false }, price]
      : kind === 'fuel' ? [balance, change, { key: 'co2', title: 'CO2 from the fuel', draw: drawCO2, timed: true }]
      : [balance, change, price, { key: 'exchange', title: 'Exchange with each neighbour', draw: drawExchange, timed: true },
        { key: 'spread', title: 'Price, sorted', draw: drawSpread, timed: false }, storage]).filter(Boolean);
    if (list.length % 2) list[list.length - 1] = Object.assign({ wide: true }, list[list.length - 1]);
    return list;
  }

  /* ---------- a chapter */

  function figureCard(c, def) {
    const card = { key: c + '-' + def.key, def, timed: def.timed, token: 0, el: null };
    const wide = h('button', { type: 'button', text: 'Widen', title: 'Across the row, or back to half of it' });
    wide.addEventListener('click', () => {
      const on = card.el.classList.toggle('wide');
      wide.textContent = on ? 'Narrow' : 'Widen';
      for (const other of chapters[c].cards) if (!other.el.hidden && window.Plotly && $('.js-plotly-plot', other.el)) Plotly.Plots.resize($('.plot', other.el));
    });
    /* A figure put away waits on the chapter's shelf, which stays in sight above the others. */
    const away = h('button', { type: 'button', text: 'Put away', title: 'Out of the chapter; it waits on the shelf above the figures' });
    away.addEventListener('click', () => {
      const shelf = chapters[c].shelf;
      card.el.hidden = true;
      const back = h('button', { type: 'button', class: 'new', text: def.title, title: 'Back into the chapter' });
      back.addEventListener('click', () => {
        back.remove(); card.el.hidden = false; shelf.hidden = !$('button', shelf);
        drawCard(c, card);
      });
      shelf.append(back); shelf.hidden = false;
    });
    if (def.wide) wide.textContent = 'Narrow';
    card.el = h('article', { class: 'panel' + (def.wide ? ' wide' : ''), 'data-figure': def.key },
      h('header', {}, h('h4', { text: def.title }), h('span', { class: 'sub' }), h('span', { class: 'tools' }, wide, away)),
      h('div', { class: 'plot' }), h('p', { class: 'foot' }));
    return card;
  }
  function drawCard(c, card) {
    if (card.el.hidden || !window.Plotly) return;
    card.def.draw(c, card, ++card.token);
  }

  function mount(sec) {
    const c = sec.dataset.carrier, body = $('.chapter-body', sec);
    if (!body || chapters[c] || !RUNS.some((_, k) => car(c, k))) return;
    const list = measuresOf(c);
    const select = h('select', { 'aria-label': 'Colour the zones by' },
      list.map(m => h('option', { value: m.key, text: m.label + ', ' + m.unit })));
    select.addEventListener('change', () => { state.measure[c] = select.value; drawMap(c); });
    const map = h('article', { class: 'panel mappanel' },
      h('header', {}, h('h4', { text: 'By zone' }), h('span', { class: 'sub' }), h('span', { class: 'tools' }, select)),
      h('div', { class: 'mapbox' }), h('div', { class: 'ramp' }), h('p', { class: 'foot' }));
    const back = h('button', { type: 'button', class: 'back', text: 'All zones', hidden: true });
    back.addEventListener('click', () => pick(c, ALL));
    const zone = h('article', { class: 'panel zonepanel' },
      h('header', {}, h('h4', {}), h('span', { class: 'sub', text: 'over the run' }), h('span', { class: 'tools' }, back)),
      h('div', { class: 'zonebody' }));
    const legend = h('div', { class: 'legend' });
    const cards = chapterFigures(c).map(def => figureCard(c, def));
    const shelf = h('div', { class: 'shelf', hidden: true }, h('span', { text: 'Put away. A click brings a figure back:' }));
    body.append(h('div', { class: 'panels' }, map, zone), legend, shelf, h('div', { class: 'panels' }, cards.map(card => card.el)));
    chapters[c] = { sec, map, zone, legend, cards, shelf };
    $$('tr[data-zone]', sec).forEach(tr => tr.addEventListener('click', () => pick(c, tr.dataset.zone)));
    render(c);
  }
  function render(c, timedOnly) {
    const ch = chapters[c]; if (!ch) return;
    if (!timedOnly) {
      drawMap(c); drawZone(c); drawLegend(c);
      const here = zoneOf(c);
      $$('tr[data-zone]', ch.sec).forEach(tr => tr.classList.toggle('here', tr.dataset.zone === here));
    }
    for (const card of ch.cards) if (!timedOnly || card.timed) drawCard(c, card);
  }
  const renderAll = timedOnly => { for (const c in chapters) render(c, timedOnly); };
  function pick(c, zone) {           // a second click on the zone shown gives all zones back
    const known = RUNS.some((_, k) => car(c, k) && car(c, k).zones[zone]);
    state.zone[c] = zone === ALL || zone === zoneOf(c) || !known ? ALL : zone;
    hideTip();
    render(c);
  }

  /* ---------- the run shown, the run it is set against, and whether the maps show the first
     less the second: the bar holds every choice between the runs */

  function runs() {
    const seg = $('#run'), against = $('#against'), less = $('#less');
    if (!MANY || !seg || !against) return;
    seg.textContent = ''; against.textContent = '';
    RUNS.forEach((r, k) => {
      const b = h('button', { type: 'button', text: r.letter, title: r.label, 'aria-pressed': String(k === state.run) });
      b.addEventListener('click', () => {
        if (k === state.run) return;
        if (k === state.against) state.against = state.run;
        state.run = k;
        runs(); renderAll();
      });
      seg.appendChild(b);
      if (k !== state.run) against.appendChild(h('option', { value: k, text: 'against ' + r.letter + ' · ' + r.label, selected: k === state.against ? '' : null }));
    });
    const say = () => { if (less) $('span', less).textContent = 'maps: ' + pair(); };
    against.onchange = () => { state.against = +against.value; say(); renderAll(); };
    if (less) {
      say();
      $('input', less).checked = state.less;
      $('input', less).onchange = ev => { state.less = ev.target.checked; for (const c in chapters) drawMap(c); };
    }
    /* A table a run: the one of the run shown. */
    $$('.of-run[data-run]', main).forEach(el => { el.hidden = +el.dataset.run !== state.run; });
  }

  /* ---------- days, weeks or hours; and which hours */

  let queued = 0;
  const soon = () => { cancelAnimationFrame(queued); queued = requestAnimationFrame(() => renderAll(true)); };
  function openHours(day) {
    state.res = 'hourly';
    state.from = clamp(day - 3, 0, Math.max(0, DAYS - state.span));
    resolution(); hoursControl(); renderAll(true);
  }
  function resolution() {
    const seg = $('#resolution'); if (!seg) return;
    seg.textContent = '';
    const steps = TIME.map(t => t.step).filter(Boolean);
    const why = !WITH_HOURS ? (steps.length ? 'The page carries no hours: the summary was made with --hourly none'
      : 'The steps of the run are not all as long as each other')
      : !CAN_UNPACK ? 'This browser cannot unpack the hours the page carries' : '';
    for (const [key, label] of [['daily', 'Daily'], ['weekly', 'Weekly'], ['hourly', steps.some(v => v > 1) ? 'By step' : 'Hourly']]) {
      const b = h('button', { type: 'button', text: label, 'aria-pressed': String(state.res === key) });
      if (key === 'hourly' && why) { b.disabled = true; b.title = why; }
      b.addEventListener('click', () => { if (state.res === key) return; state.res = key; resolution(); hoursControl(); renderAll(true); });
      seg.appendChild(b);
    }
  }
  function hoursControl() {
    const box = $('#window'); if (!box) return;
    box.textContent = '';
    box.hidden = state.res !== 'hourly';
    if (box.hidden) return;
    const last = () => Math.max(0, DAYS - state.span);
    state.from = clamp(state.from, 0, last());
    const when = h('span', { class: 'when' });
    const range = h('input', { type: 'range', min: 0, max: last(), step: 1, value: state.from, 'aria-label': 'The first day shown' });
    const say = () => { when.textContent = dayText(state.from) + ' – ' + dayText(Math.min(DAYS, state.from + state.span) - 1); };
    const go = day => { state.from = clamp(day, 0, last()); range.value = state.from; say(); soon(); };
    range.addEventListener('input', () => go(+range.value));
    const spans = h('span', { class: 'seg', role: 'group', 'aria-label': 'Days shown' }, [7, 14, 28].map(days => {
      const b = h('button', { type: 'button', text: days + ' days', 'aria-pressed': String(state.span === days) });
      b.addEventListener('click', () => { state.span = days; hoursControl(); soon(); });
      return b;
    }));
    box.append(h('button', { type: 'button', text: '◀', title: 'Earlier', onclick: () => go(state.from - state.span) }),
      range, h('button', { type: 'button', text: '▶', title: 'Later', onclick: () => go(state.from + state.span) }), when, spans);
    say();
  }

  /* ---------- the page: contents, sorting, theme, menu */

  function contents() {
    const toc = $('#toc'); if (!toc) return [];
    toc.textContent = '';
    return $$('#main > section[id]').map(sec => {
      const head = $(':scope > h2', sec); if (!head) return null;
      const a = h('a', { href: '#' + sec.id, text: head.textContent });
      toc.appendChild(h('li', { class: 'l2' }, a));
      return [sec, a];
    }).filter(Boolean);
  }
  function follow(links) {
    let waiting = false;
    const mark = () => {
      waiting = false;
      let now = links.length ? links[0] : null;
      for (const l of links) if (l[0].getBoundingClientRect().top < 110) now = l;
      links.forEach(l => { if (l === now) l[1].setAttribute('aria-current', 'true'); else l[1].removeAttribute('aria-current'); });
    };
    addEventListener('scroll', () => { if (!waiting) { waiting = true; requestAnimationFrame(mark); } }, { passive: true });
    mark();
  }
  /* A click on a column heading sorts by it: numbers largest first, words A to Z; a second
     click turns the order round. The total row stays at the bottom. */
  function sortable() {
    const number = td => {
      const v = parseFloat((td ? td.textContent : '').replace(/[,%\s]/g, '').replace('−', '-'));
      return Number.isNaN(v) ? null : v;
    };
    $$('table.sortable', main).forEach(table => {
      const body = table.tBodies[0];
      $$('thead th', table).forEach((th, col) => {
        th.tabIndex = 0;
        const go = () => {
          const numeric = th.classList.contains('n');
          const first = numeric ? 'descending' : 'ascending';
          const dir = th.getAttribute('aria-sort') === first ? (first === 'ascending' ? 'descending' : 'ascending') : first;
          $$('thead th', table).forEach(x => x.removeAttribute('aria-sort'));
          th.setAttribute('aria-sort', dir);
          const sign = dir === 'ascending' ? 1 : -1;
          const rows = $$(':scope > tr', body);
          const totals = rows.filter(tr => tr.classList.contains('total'));
          const others = rows.filter(tr => !tr.classList.contains('total'));
          others.sort((a, b) => {
            if (!numeric) return sign * a.cells[col].textContent.localeCompare(b.cells[col].textContent);
            const x = number(a.cells[col]), y = number(b.cells[col]);
            if (x === null || y === null) return (x === null) - (y === null);
            return sign * (x - y);
          });
          others.concat(totals).forEach(tr => body.appendChild(tr));
        };
        th.addEventListener('click', go);
        th.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
      });
    });
  }
  function themeButton() {
    const b = $('#theme'); if (!b) return;
    const order = ['auto', 'light', 'dark'];
    const cur = () => root.dataset.theme || 'auto';
    const label = () => { b.textContent = 'Theme: ' + cur(); };
    label();
    b.addEventListener('click', () => {
      const next = order[(order.indexOf(cur()) + 1) % order.length];
      if (next === 'auto') delete root.dataset.theme; else root.dataset.theme = next;
      try { localStorage.setItem('nem-docs-theme', next === 'auto' ? '' : next); } catch (e) { /* the choice lasts this page */ }
      label(); renderAll();
    });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => renderAll());
  }
  function menuButton() {
    const b = $('#menu'), side = $('aside.side'); if (!b || !side) return;
    const open = on => { side.classList.toggle('open', on); b.setAttribute('aria-expanded', String(on)); };
    b.addEventListener('click', () => open(!side.classList.contains('open')));
    side.addEventListener('click', e => { if (e.target.closest('a')) open(false); });
  }

  /* A chapter is drawn when the reader comes near it. */
  const near = new IntersectionObserver(entries => {
    for (const e of entries) if (e.isIntersecting) { near.unobserve(e.target); mount(e.target); }
  }, { rootMargin: '600px 0px' });
  $$('section.chapter[data-carrier]', main).forEach(sec => near.observe(sec));

  follow(contents());
  sortable();
  runs();
  resolution();
  hoursControl();
  themeButton();
  menuButton();
})();
