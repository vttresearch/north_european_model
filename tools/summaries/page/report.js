/* report.js - the behaviour of report.html: its figures, drawn by Plotly from the data the
   page carries; the choice between countries and bidding zones; the areas picked to show;
   the contents in the sidebar; sorting a table by a column; the theme switch and the menu on
   a narrow screen. tools/input_data_summary.py copies it into every report.html, so the page
   needs nothing beside it. Without it the page still reads: its text and its tables. */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const root = document.documentElement;
  const main = $('#main');
  const json = id => { const el = document.getElementById(id); return el ? JSON.parse(el.textContent) : null; };
  const DATA = json('report-data') || { start: '', levels: {}, palette: {} };

  /* What the reader has chosen. areas is null while every area shows. */
  const state = { level: DATA.start, areas: null, views: {}, byName: {} };
  const pages = {};                 // level -> the page as HTML
  const chartSets = {};             // level -> its figures, parsed when first needed
  const charts = () => chartSets[state.level] || (chartSets[state.level] = json('charts-' + state.level) || {});
  const level = () => DATA.levels[state.level] || { areas: [], noun: 'area', label: '' };
  const selected = code => !state.areas || state.areas.has(code);

  /* ---------- colours: every figure is written in tokens, read here in the page's theme */

  const isDark = () => root.dataset.theme ? root.dataset.theme === 'dark'
    : matchMedia('(prefers-color-scheme: dark)').matches;
  const cssVar = name => getComputedStyle(root).getPropertyValue('--' + name).trim();
  const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
  const hexOf = c => '#' + c.map(v => Math.round(v).toString(16).padStart(2, '0')).join('');
  function ramp(stops, t) {          // a colour at t in 0..1 along evenly spaced stops
    const p = Math.min(1, Math.max(0, t)) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(p));
    const a = rgb(stops[i]), b = rgb(stops[i + 1]);
    return hexOf(a.map((v, k) => v + (b[k] - v) * (p - i)));
  }
  function colour(token, dark) {
    const [name, alpha] = token.slice(1).split('/');
    const P = DATA.palette, mode = dark ? 'dark' : 'light';
    let c;
    if (name.startsWith('c:')) c = (P.series[name.slice(2)] || P.series.other)[dark ? 1 : 0];
    else if (name.startsWith('s:')) c = P.slots[(+name.slice(2)) % P.slots.length][dark ? 1 : 0];
    else if (name.startsWith('seq:')) c = ramp(P.seq[mode], +name.slice(4));
    else if (name.startsWith('div:')) c = ramp(P.div[mode], (+name.slice(4) + 1) / 2);
    else c = cssVar(name);
    if (alpha === undefined || !/^#[0-9a-f]{6}$/i.test(c)) return c;
    return `rgba(${rgb(c).join(',')},${alpha})`;
  }
  function scale(name, dark) {       // a Plotly colorscale from a ramp
    const stops = DATA.palette[name][dark ? 'dark' : 'light'];
    return stops.map((c, i) => [i / (stops.length - 1), c]);
  }
  function resolve(v, dark) {        // a copy of a figure with its tokens made colours
    if (typeof v === 'string') {
      if (v.startsWith('@scale:')) return scale(v.slice(7), dark);
      if (v.startsWith('@geo:')) return ((charts()['@geo'] || {})[v.slice(7)] || {})[v[5]] || [];
      return v[0] === '@' ? colour(v, dark) : v;
    }
    if (Array.isArray(v)) return v.map(x => resolve(x, dark));
    if (v && typeof v === 'object') { const o = {}; for (const k in v) o[k] = resolve(v[k], dark); return o; }
    return v;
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

  /* The look every figure shares. A figure states only what is its own. */
  function baseLayout(dark) {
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
      margin: { l: 10, r: 10, t: 34, b: 10 },
      colorway: DATA.palette.slots.map(s => s[dark ? 1 : 0]),
      hoverlabel: { bgcolor: cssVar('raised'), bordercolor: line2, font: { color: ink, size: 12.5 }, align: 'left' },
      legend: { font: { size: 12, color: ink2 }, bgcolor: 'rgba(0,0,0,0)', itemsizing: 'constant', tracegroupgap: 4,
        traceorder: 'normal' },
      modebar: { bgcolor: 'rgba(0,0,0,0)', color: muted, activecolor: ink, orientation: 'h' },
      bargap: 0.34, hovermode: 'closest', dragmode: 'zoom',
      _axis: axis,
    };
  }
  function finishLayout(layout) {    // the shared axis look, under every axis the figure has
    const axis = layout._axis; delete layout._axis;
    if (!layout.xaxis) layout.xaxis = {};
    if (!layout.yaxis) layout.yaxis = {};
    // A log axis is read at its powers of ten, written out in full.
    const log = { dtick: 1, exponentformat: 'none', separatethousands: true };
    for (const k in layout) if (/^[xy]axis\d*$/.test(k))
      layout[k] = merge(layout[k].type === 'log' ? merge(axis, log) : axis, layout[k]);
    return layout;
  }

  /* ---------- the areas picked: rows, points and traces of the others leave the figure */

  const POINT_KEYS = ['x', 'y', 'text', 'hovertext', 'customdata', 'ids', 'base', 'width', 'offset', 'textposition'];
  function keepPoints(trace, keep) {
    const out = Object.assign({}, trace);
    const cut = a => a.filter((_, i) => keep[i]);
    for (const k of POINT_KEYS) if (Array.isArray(out[k]) && out[k].length === keep.length) out[k] = cut(out[k]);
    if (out.marker) {
      out.marker = Object.assign({}, out.marker);
      for (const k of ['color', 'size', 'symbol', 'opacity'])
        if (Array.isArray(out.marker[k]) && out.marker[k].length === keep.length) out.marker[k] = cut(out.marker[k]);
    }
    for (const e of ['error_x', 'error_y']) if (out[e]) {
      out[e] = Object.assign({}, out[e]);
      for (const k of ['array', 'arrayminus'])
        if (Array.isArray(out[e][k]) && out[e][k].length === keep.length) out[e][k] = cut(out[e][k]);
    }
    return out;
  }
  const byName = (a, b) => String(a).localeCompare(String(b));
  const inOrder = list => list.every((v, i) => i === 0 || byName(list[i - 1], v) <= 0);
  function pick(view, data, layout, named) {
    const l = level(), codeOf = l.codeOf;
    // An axis names its areas in full or by code; anything else on it is not an area and stays.
    const shown = v => v in codeOf ? selected(codeOf[v]) : !l.codes.has(v) || selected(v);
    const alongAxis = (spec, sized) => {   // one axis lists the areas: a row, or a column, for each
      const ax = spec.axis, key = ax + 'axis';
      // Rows that are not areas themselves say which area each belongs to.
      const kept = spec.of ? (v => !(v in spec.of) || selected(spec.of[v])) : shown;
      return alongWith(ax, key, kept, spec, sized);
    };
    const alongWith = (ax, key, shown, spec, sized) => {
      data = data.map(t => {
        if (!Array.isArray(t[ax])) return t;
        const keep = t[ax].map(shown);
        if (t.type === 'heatmap') {
          const o = Object.assign({}, t);
          for (const k of [ax, 'z', 'text', 'customdata'])
            if (Array.isArray(o[k])) o[k] = (ax === 'y' || k === ax) ? o[k].filter((_, i) => keep[i])
              : o[k].map(r => r.filter((_, i) => keep[i]));
          return o;
        }
        return keepPoints(t, keep);
      });
      const axis = layout[key] = Object.assign({ showgrid: false }, layout[key]);
      if (Array.isArray(axis.categoryarray)) {
        axis.categoryarray = axis.categoryarray.filter(shown);
        if (named && sized) axis.categoryarray.sort(byName);
      }
      const n = Array.isArray(axis.categoryarray) ? axis.categoryarray.length
        : new Set(data.flatMap(t => Array.isArray(t[ax]) ? t[ax] : [])).size;
      if (sized && spec.px) layout.height = spec.pad + spec.px * Math.max(n, 1);
    };
    if (view.rows) alongAxis(view.rows, true);
    if (view.cols) alongAxis(view.cols, false);
    // An area that is not picked: off a chart, faint on a map, where it still says where things are.
    const faint = t => view.map ? Object.assign({}, t, { opacity: 0.18 }) : null;
    data = data.map(t => {
      const m = t.meta || {};
      if (Array.isArray(m.areas)) return keepPoints(t, m.areas.map(selected));
      if (Array.isArray(m.pairs)) return keepPoints(t, m.pairs.map(p => p.some(selected)));
      if (Array.isArray(m.ends)) return m.ends.some(selected) ? t : faint(t);
      if (m.area === undefined || selected(m.area)) return t;
      return faint(t);
    }).filter(Boolean);
    return { data, layout };
  }

  /* ---------- drawing */

  function config(name) {
    return {
      responsive: true, displaylogo: false, displayModeBar: true,
      modeBarButtonsToRemove: ['select2d', 'lasso2d'],
      toImageButtonOptions: { format: 'png', scale: 2, filename: name },
    };
  }
  function draw(fig) {
    const name = fig.dataset.chart, spec = charts()[name], plot = $('.plot', fig);
    if (!spec || !plot || !window.Plotly) return;
    const index = Math.min(state.views[name] || 0, spec.views.length - 1), view = spec.views[index];
    const dark = isDark();
    let data = resolve(view.data, dark);
    let layout = merge(baseLayout(dark), resolve(view.layout || {}, dark));
    ({ data, layout } = pick(view, data, layout, !!state.byName[name]));
    orderSwitch(fig, view);
    layout = finishLayout(layout);
    // On a narrow page the legend goes under the plot, which keeps its width.
    const narrow = plot.clientWidth < 720 && !view.map && layout.showlegend !== false;
    const named = data.filter(t => t.name && t.showlegend !== false).length;
    if (narrow && named > 1) {
      layout.legend = merge(layout.legend, { orientation: 'h', x: 0, xanchor: 'left', y: -0.14, yanchor: 'top' });
      if (layout.height) layout.height += 24 * Math.ceil(named / 2) + 20;
    }
    plot.dataset.narrow = narrow ? '1' : '';
    layout.uirevision = index + '|' + (state.areas ? Array.from(state.areas).sort().join(',') : '');
    if (layout.height) plot.style.height = layout.height + 'px';
    Plotly.react(plot, data, layout, config(name));
    fig.dataset.drawn = '1';
    if (view.map && !plot.dataset.bound) {
      plot.dataset.bound = '1';
      plot.on('plotly_click', ev => {
        const m = ev.points && ev.points[0] && ev.points[0].data.meta;
        if (m && m.area !== undefined) toggleArea(m.area);
      });
    }
  }
  const nearView = new IntersectionObserver(entries => {
    for (const e of entries) if (e.isIntersecting && !e.target.dataset.drawn) draw(e.target);
  }, { rootMargin: '500px 0px' });
  function redraw() {                // what is drawn follows the change; the rest draws when reached
    $$('figure.chart', main).forEach(fig => { if (fig.dataset.drawn) draw(fig); });
  }
  let resized = 0;
  addEventListener('resize', () => {   // a figure that became narrow, or wide again, is laid out anew
    clearTimeout(resized);
    resized = setTimeout(() => $$('figure.chart', main).forEach(fig => {
      const plot = $('.plot', fig);
      if (fig.dataset.drawn && plot && (plot.clientWidth < 720) !== (plot.dataset.narrow === '1')) draw(fig);
    }), 200);
  });

  /* A figure whose rows come in an order of their own, largest first or tightest first, can
     be put in order of name instead, which is the order to find one row in. */
  function orderSwitch(fig, view) {
    const box = $('.views.order', fig); if (!box) return;
    const name = fig.dataset.chart;
    const rows = view.rows && (view.layout || {})[view.rows.axis + 'axis'];
    const list = rows && Array.isArray(rows.categoryarray) ? rows.categoryarray : null;
    const can = !!list && list.length > 2 && !view.rows.fixed && !inOrder(list)
      && !view.data.some(t => t.type === 'heatmap');
    if (!can) { box.textContent = ''; return; }
    let b = $('button', box);
    if (!b) {
      b = document.createElement('button');
      b.type = 'button'; b.textContent = 'A\u2013Z'; b.title = 'Rows in order of name';
      b.addEventListener('click', () => { state.byName[name] = !state.byName[name]; draw(fig); });
      box.appendChild(b);
    }
    b.setAttribute('aria-pressed', String(!!state.byName[name]));
  }

  /* A figure with more than one way to show its numbers gets a switch for them. */
  function viewSwitch(fig) {
    const name = fig.dataset.chart, spec = charts()[name], box = $('.views.show', fig);
    if (!spec || !box || spec.views.length < 2) return;
    spec.views.forEach((view, i) => {
      const b = document.createElement('button');
      b.type = 'button'; b.textContent = view.label;
      b.setAttribute('aria-pressed', String((state.views[name] || 0) === i));
      b.addEventListener('click', () => {
        state.views[name] = i;
        $$('button', box).forEach((x, k) => x.setAttribute('aria-pressed', String(k === i)));
        draw(fig);
      });
      box.appendChild(b);
    });
  }

  /* ---------- the page for one level */

  let links = [];
  function contents() {
    const toc = $('#toc'); if (!toc) return [];
    toc.textContent = '';
    const out = [];
    const add = (sec, cls) => {
      const h = $(':scope > h2, :scope > h3', sec); if (!h) return;
      const li = document.createElement('li'); li.className = cls;
      const a = document.createElement('a'); a.href = '#' + sec.id; a.textContent = h.textContent;
      li.appendChild(a); toc.appendChild(li); out.push([sec, a]);
    };
    $$('#main > section[id]:not(.abstract)').forEach(sec => {
      add(sec, 'l2');
      $$(':scope > section[id]', sec).forEach(s => add(s, 'l3'));
    });
    return out;
  }
  function current() {               // the section being read
    let now = links.length ? links[0] : null;
    for (const l of links) if (l[0].getBoundingClientRect().top < 110) now = l;
    return now;
  }
  function follow() {
    let queued = false;
    const mark = () => {
      queued = false;
      const now = current();
      links.forEach(l => { if (l === now) l[1].setAttribute('aria-current', 'true'); else l[1].removeAttribute('aria-current'); });
    };
    addEventListener('scroll', () => { if (!queued) { queued = true; requestAnimationFrame(mark); } }, { passive: true });
    return mark;
  }

  /* A click on a column heading sorts by it: numbers largest first, words A to Z; a second
     click turns the order round. A cell with no number sorts last either way, and the total
     row stays at the bottom. */
  function sortable() {
    const number = td => {
      const v = parseFloat((td ? td.textContent : '').replace(/[,%x\s]|GW|MW|TWh|GWh/g, '').replace('−', '-'));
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

  /* A table row of an area that is not picked is hidden. Total rows stay: they are the
     whole system's, whatever is picked. */
  function tableRows() {
    $$('tr[data-area]', main).forEach(tr => { tr.hidden = !selected(tr.dataset.area.split(' ')[0]); });
  }

  /* A link to something inside a fold opens the fold. */
  function openTarget() {
    const id = decodeURIComponent(location.hash.slice(1)); if (!id) return;
    const el = document.getElementById(id); if (!el) return;
    for (let p = el; p; p = p.parentElement) if (p.tagName === 'DETAILS') p.open = true;
  }

  let mark = () => {};
  function mount() {
    const l = level();
    l.codeOf = l.codeOf || Object.fromEntries(l.areas.map(a => [a.name, a.code]));
    l.codes = l.codes || new Set(l.areas.map(a => a.code));
    links = contents();
    sortable();
    tableRows();
    nearView.disconnect();
    $$('figure.chart', main).forEach(fig => { viewSwitch(fig); nearView.observe(fig); });
    openTarget();
    mark();
  }

  /* ---------- the controls: level, areas, theme, menu */

  function setLevel(next) {
    if (next === state.level || !pages[next]) return;
    const here = current(), id = here ? here[0].id : '';
    const from = level(), to = DATA.levels[next];
    if (state.areas) {               // the same places at the other level
      const countries = new Set(from.areas.filter(a => state.areas.has(a.code)).map(a => a.country));
      const codes = to.areas.filter(a => countries.has(a.country)).map(a => a.code);
      state.areas = codes.length && codes.length < to.areas.length ? new Set(codes) : null;
    }
    state.level = next;
    main.innerHTML = pages[next];
    mount();
    controls();
    const el = id && document.getElementById(id);
    if (el) el.scrollIntoView(); else scrollTo(0, 0);
  }
  function toggleArea(code) {
    const all = level().areas.map(a => a.code);
    const now = new Set(state.areas || []);
    if (now.has(code)) now.delete(code); else now.add(code);
    state.areas = now.size && now.size < all.length ? now : null;
    controls(); tableRows(); redraw();
  }
  function controls() {
    const seg = $('#level'), button = $('#areas'), panel = $('#areas-panel');
    if (seg) {
      seg.textContent = '';
      for (const key of Object.keys(DATA.levels)) {
        const b = document.createElement('button');
        b.type = 'button'; b.textContent = DATA.levels[key].label;
        b.setAttribute('aria-pressed', String(key === state.level));
        b.addEventListener('click', () => setLevel(key));
        seg.appendChild(b);
      }
    }
    if (!button || !panel) return;
    const l = level(), n = l.areas.length, picked = state.areas ? state.areas.size : 0;
    button.textContent = picked ? `${picked} of ${n} ${l.plural}` : `All ${n} ${l.plural}`;
    button.classList.toggle('on', picked > 0);
    panel.textContent = '';
    const head = document.createElement('div'); head.className = 'ap-head';
    const note = document.createElement('span');
    note.textContent = picked ? 'Figures and tables show the picked ' + l.plural + '; totals and findings stay the whole system’s.'
      : 'Pick ' + l.plural + ' to show only those in every figure and table. A click on a map picks too.';
    const clear = document.createElement('button');
    clear.type = 'button'; clear.textContent = 'Show all'; clear.disabled = !picked;
    clear.addEventListener('click', () => { state.areas = null; controls(); tableRows(); redraw(); });
    head.append(note, clear); panel.appendChild(head);
    const grid = document.createElement('div'); grid.className = 'ap-grid';
    for (const a of l.areas) {
      const label = document.createElement('label');
      const box = document.createElement('input'); box.type = 'checkbox'; box.checked = !!state.areas && state.areas.has(a.code);
      box.addEventListener('change', () => toggleArea(a.code));
      const text = document.createElement('span'); text.textContent = a.name;
      label.append(box, text); grid.appendChild(label);
    }
    panel.appendChild(grid);
  }
  function areasButton() {
    const button = $('#areas'), panel = $('#areas-panel'); if (!button || !panel) return;
    const open = on => { panel.hidden = !on; button.setAttribute('aria-expanded', String(on)); };
    button.addEventListener('click', () => open(panel.hidden));
    document.addEventListener('click', e => { if (!panel.hidden && !e.target.closest('#areas, #areas-panel')) open(false); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') open(false); });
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
      label(); redraw();
    });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', redraw);
  }
  function menuButton() {
    const b = $('#menu'), side = $('aside.side'); if (!b || !side) return;
    const open = on => { side.classList.toggle('open', on); b.setAttribute('aria-expanded', String(on)); };
    b.addEventListener('click', () => open(!side.classList.contains('open')));
    side.addEventListener('click', e => { if (e.target.closest('a')) open(false); });
  }

  /* The page as written is the starting level; the other level waits in a template. */
  pages[state.level] = main.innerHTML;
  $$('template[data-level]').forEach(t => { pages[t.dataset.level] = t.innerHTML; });
  mark = follow();
  mount();
  controls();
  areasButton();
  addEventListener('hashchange', openTarget);
  themeButton();
  menuButton();
})();
