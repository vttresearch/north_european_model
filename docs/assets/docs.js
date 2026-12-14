/* docs.js - the behaviour of every page in docs/: the sidebar (the page list, grouped, with
   the current page's contents beneath it), the search, the theme switch, copy buttons,
   heading links, the previous/next pager, and the filter of a div.lookup. Everything is built from PAGES below and from
   the page's own HTML at load, so a page edited by hand needs only its content. No external
   scripts; it works opened from disk.

   TO ADD A PAGE: one line in PAGES, in its group. Nothing else lists the pages.
   The contents list reads the page: every <section id> with an <h2>, and with
   <body data-toc-depth="3"> also every nested <section id> with an <h3>. A <p class="group-h">
   between sections starts a group, on the page and in the contents list.
   The search hides the sections that do not hold every word typed, and the pages in the
   list whose title and line do not; "/" focuses it, Escape clears it.

   ON GITHUB the pages are read through htmlpreview.github.io, linked from docs/README.md. The
   preview writes the page into its own document under a <base> of the raw file, so this script
   takes the page's address from document.baseURI, never from location, and sends every link
   back through the preview (previewLinks). A page script that reads its own query string reads
   new URL(document.baseURI).searchParams; one that builds #links needs nothing more. */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

  /* The pages, by the reader's journey: [group, [[file name without .html, title, one line], ...]].
     A group is what its reader is doing. */
  const PAGES = [
    ['Start', [
      ['index', 'Overview', 'What a build does, stage by stage, and where to start'],
    ]],
    ['Writing the data', [
      ['source-workbook-conventions', 'Workbook conventions', 'What to write in a sheet, and what the builder makes of it'],
      ['variants', 'Variants', 'Several versions of the same data in one workbook, chosen per country'],
      ['investment', 'Investment and lifetimes', 'What an investment run can build, and when a unit exists'],
    ]],
    ['How a build works', [
      ['source-data', 'Source data phase', 'How the workbooks a config lists become one table per data type'],
      ['timeseries', 'Time series', 'Every hourly series a run reads, and the pipeline every source shares'],
      ['input-excel', 'Input Excel', 'The last phase: what inputData.xlsx gets, and why'],
    ]],
    ['The sources', [
      ['climate-sources', 'Climate sources', 'The weather a build stands on, and fetching it from Copernicus'],
      ['vre-timeseries', 'Wind and solar', "Capacity factors from PECD 4.2's weather years"],
      ['hydro-pecd42', 'Hydro', 'Inflow as Copernicus serves it, and level limits from shares'],
      ['tyndp2026-weather-timeseries', 'TYNDP 2026 weather', "Wind, solar and demand of TYNDP 2026's weather scenarios"],
      ['elec-demand-timeseries', 'Electricity demand', "A TYNDP 2024 profile scaled to each node's yearly energy"],
      ['dh-demand-timeseries', 'District heating demand', 'Heat demand from outdoor temperature'],
      ['ev-fleets', 'Electric vehicle fleets', 'A fixed share and one flexible fleet a zone, or every car fixed'],
      ['unit-limits-timeseries', 'Unit limits by month', 'Availability and must-run that change over the year'],
    ]],
    ['Running', [
      ['running-the-model', 'Running the model', 'From a built folder to a Backbone run worth trusting'],
      ['results-summary', 'Reading a run', "A run's checks, and its energy, prices, storages and fuel by zone, alone or beside other runs"],
      ['mod-storage-tracker', 'A planned year', 'A Backbone mod: a plan of the year, then the rolling run held to it'],
      ['mod-simplifying-NEBB', 'Simplifying for speed', 'A Backbone mod that makes the problem cheaper to solve'],
    ]],
    ['Scenarios', [
      ['tyndp2026-scenario', 'TYNDP 2026 scenario', 'What is carried from TYNDP 2026, and every difference'],
    ]],
    ['For maintainers', [
      ['identified-gaps', 'Identified gaps', 'What the build does not write, does not check, or holds provisionally'],
      ['components', 'Page components', 'The markup these pages are made of, for editors'],
    ]],
  ];

  const FLAT = PAGES.flatMap(([group, pages]) => pages.map(([slug, title, about]) => ({ slug, title, about, group })));
  const BY_SLUG = new Map(FLAT.map(p => [p.slug, p]));
  /* Read through htmlpreview.github.io: the preview's own address carries the page's as its query. */
  const PREVIEW = /^\?https?:\/\//.test(location.search) && document.baseURI !== location.href;
  const page = () => new URL(document.baseURI);
  const here = decodeURIComponent(page().pathname.split('/').pop() || 'index.html').replace(/\.html$/i, '') || 'index';
  const hrefOf = slug => `${slug}.html`;
  const fromPage = $$('a[href]');   // the links as the page wrote them, before this script adds any

  /* A query parameter of this page (?q=, ?find=), and setting one, in the preview or not. */
  const param = key => page().searchParams.get(key);
  function setParam(key, value) {
    try {
      const u = page(); u.hash = '';
      if (value) u.searchParams.set(key, value); else u.searchParams.delete(key);
      history.replaceState(null, '', (PREVIEW ? `${location.pathname}?${u.href}` : u.href) + location.hash);
    } catch (e) { /* a page opened from disk may refuse; the page still works */ }
  }

  /* In the preview a relative link resolves against the raw file: a page opens as source, and a
     #section leaves the preview. The preview rewrites the links of the page as it loads it, but
     sends a link to another page's #section to this page instead, and leaves the links this
     script builds alone. So every link is set again from what the page wrote: a page through the
     preview, a code file as GitHub shows it. The page's source still holds the hrefs as written. */
  /* PLANNED (Tomi, 2026-11-27): files of the Backbone checkout above are named, not linked, for
     now: a link that climbs out of this repository works from a clone but not online. Later,
     pages write such a link relative (../../docs/x.md), true in a clone, and viaPreview sends
     it to Backbone's public master, https://gitlab.vtt.fi/backbone/backbone/-/blob/master/. */
  const RAW = /^https:\/\/raw\.githubusercontent\.com\/([^/]+)\/([^/]+)\//;
  function viaPreview(h) {
    if (!h || /^[a-z][a-z0-9+.-]*:|^\/\//i.test(h)) return null;
    if (h.startsWith('#')) return location.pathname + location.search + h;
    const u = new URL(h, document.baseURI);
    return /\.html?$/i.test(u.pathname) ? `${location.pathname}?${u.href}` : u.href.replace(RAW, 'https://github.com/$1/$2/blob/');
  }
  function previewLinks() {
    if (!PREVIEW) return;
    const set = (a, h) => { const v = viaPreview(h); if (v) a.href = v; };
    $$('a[href]').filter(a => !fromPage.includes(a)).forEach(a => set(a, a.getAttribute('href')));
    fetch(page().href).then(r => r.text()).then(src => {
      const orig = $$('a[href]', new DOMParser().parseFromString(src, 'text/html'));
      if (orig.length === fromPage.length) fromPage.forEach((a, i) => set(a, orig[i].getAttribute('href')));
    }).catch(() => { /* the links stay as the preview left them */ });
    document.addEventListener('click', e => {   // a #link a page script builds later
      const a = e.target.closest && e.target.closest('a[href^="#"]');
      if (a) { e.preventDefault(); location.hash = a.getAttribute('href'); }
    });
  }

  /* ---------- the sidebar: pages, and this page's contents ---------- */
  function buildNav() {
    const nav = $('#nav'); if (!nav) return null;
    let toc = null;
    PAGES.forEach(([group, pages]) => {
      const g = document.createElement('div'); g.className = 'ng';
      g.innerHTML = `<p class="ngh">${group}</p><ul></ul>`;
      const ul = $('ul', g);
      pages.forEach(([slug, title, about]) => {
        const li = document.createElement('li'); li.dataset.slug = slug;
        const a = document.createElement('a'); a.className = 'pg'; a.href = hrefOf(slug); a.title = about;
        a.textContent = title;
        li.appendChild(a);
        if (slug === here) {
          a.setAttribute('aria-current', 'page');
          toc = document.createElement('ul'); toc.className = 'toc'; toc.id = 'toc'; toc.setAttribute('aria-label', 'On this page');
          li.appendChild(toc);
        }
        ul.appendChild(li);
      });
      nav.appendChild(g);
    });
    return toc;
  }

  function sectionHeading(sec) { return $(':scope > h2, :scope > h3', sec); }
  const labelOf = h => (h.dataset.toc || h.textContent).replace(/\s+/g, ' ').trim();

  function buildToc(toc) {
    if (!toc) return [];
    const depth = +(document.body.dataset.tocDepth || 2);
    const links = [];
    const add = (sec, cls) => {
      const h = sectionHeading(sec); if (!h || !sec.id) return;
      const li = document.createElement('li'); li.className = cls;
      const a = document.createElement('a'); a.href = '#' + sec.id; a.textContent = labelOf(h);
      li.appendChild(a); toc.appendChild(li); links.push([sec, h, a]);
    };
    $$('main > section[id], main > .group-h').forEach(el => {
      if (el.classList.contains('group-h')) {
        const li = document.createElement('li'); li.className = 'tg'; li.textContent = (el.dataset.toc || el.textContent).trim();
        toc.appendChild(li); return;
      }
      add(el, 'l2');
      if (depth >= 3) $$(':scope > section[id]', el).forEach(s => add(s, 'l3'));
    });
    return links;
  }

  function trackToc(links) {
    if (!links.length) return;
    const side = $('aside.side');
    let ticking = false, current = null;
    const update = () => {
      ticking = false;
      let pick = null;
      for (const [, h, a] of links) { if (h.offsetParent === null) continue; if (h.getBoundingClientRect().top < 110) pick = a; else break; }
      if (!pick) pick = links[0][2];
      if (pick === current) return;
      if (current) current.removeAttribute('aria-current');
      pick.setAttribute('aria-current', 'true'); current = pick;
      if (side && getComputedStyle(side).position === 'sticky') {
        const r = pick.getBoundingClientRect(), s = side.getBoundingClientRect();
        if (r.top < s.top + 40 || r.bottom > s.bottom - 40) side.scrollTop += r.top - s.top - side.clientHeight / 3;
      }
    };
    window.addEventListener('scroll', () => { if (!ticking) { ticking = true; requestAnimationFrame(update); } }, { passive: true });
    update();
  }

  /* ---------- search: sections of this page, and the page list ---------- */
  function setupSearch(links) {
    const box = $('#q'); if (!box) return;
    const qc = $('#qc');
    const all = $$('main section');
    const own = new Map(all.map(s => {
      let t = '';
      s.childNodes.forEach(n => { if (!(n.nodeType === 1 && n.tagName === 'SECTION')) t += ' ' + n.textContent; });
      return [s, t.toLowerCase()];
    }));
    const tops = $$('main > section');
    const initialOpen = new Map($$('main details').map(d => [d, d.open]));
    const pageItems = $$('#nav li[data-slug]');
    const visit = (s, words) => {
      const mine = words.every(w => own.get(s).includes(w));
      let child = false;
      $$(':scope > section', s).forEach(c => { if (visit(c, words)) child = true; });
      s.hidden = !(mine || child);
      s.dataset.hit = mine ? '1' : '';
      return mine || child;
    };
    const run = () => {
      const words = box.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
      if (!words.length) {
        all.forEach(s => { s.hidden = false; delete s.dataset.hit; });
        $$('main .group-h').forEach(g => { g.hidden = false; });
        pageItems.forEach(li => li.classList.remove('gone'));
        $$('#nav .ng').forEach(g => { g.hidden = false; });
        initialOpen.forEach((o, d) => { d.open = o; });
        qc.textContent = '';
        mark([], []);
      } else {
        tops.forEach(s => visit(s, words));
        $$('main .group-h').forEach(g => {
          let n = g.nextElementSibling, any = false;
          while (n && !n.classList.contains('group-h')) { if (n.tagName === 'SECTION' && !n.hidden) any = true; n = n.nextElementSibling; }
          g.hidden = !any;
        });
        const hits = all.filter(s => s.dataset.hit === '1');
        hits.forEach(s => $$('details', s).forEach(d => { if (words.every(w => d.textContent.toLowerCase().includes(w))) d.open = true; }));
        let pages = 0;
        pageItems.forEach(li => {
          const p = BY_SLUG.get(li.dataset.slug);
          const ok = li.dataset.slug === here || words.every(w => `${p.title} ${p.about} ${p.slug}`.toLowerCase().includes(w));
          li.classList.toggle('gone', !ok);
          if (ok && li.dataset.slug !== here) pages++;
        });
        $$('#nav .ng').forEach(g => { g.hidden = $$('li[data-slug]', g).every(li => li.classList.contains('gone')); });
        qc.textContent = `${hits.length} of ${all.length} sections here` + (pages ? ` · ${pages} other page${pages === 1 ? '' : 's'} by title` : '');
        mark(words, hits);
      }
      links.forEach(([sec, , a]) => a.classList.toggle('gone', sec.hidden || !!sec.closest('[hidden]')));
      setParam('q', words.length ? box.value.trim() : '');
    };
    let timer = 0;
    box.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(run, 140); });
    box.addEventListener('keydown', e => { if (e.key === 'Escape') { box.value = ''; run(); } });
    document.addEventListener('keydown', e => {
      if (e.key === '/' && document.activeElement !== box && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) {
        e.preventDefault(); const side = $('aside.side'); if (side && getComputedStyle(side).display === 'none') openMenu(true); box.focus();
      }
    });
    const q = param('q');   // a search can be linked: page.html?q=words
    if (q) { box.value = q; run(); }
  }

  /* Highlight the words in a section's own text, not in its subsections. */
  function mark(words, scope) {
    if (!window.CSS || !CSS.highlights || typeof Highlight === 'undefined') return;
    CSS.highlights.delete('q');
    if (!words.length) return;
    const ranges = [];
    for (const s of scope) {
      const walk = document.createTreeWalker(s, NodeFilter.SHOW_TEXT, {
        acceptNode: n => (n.parentElement.closest('section') === s ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT),
      });
      let n;
      while ((n = walk.nextNode()) && ranges.length < 4000) {
        const t = n.data.toLowerCase();
        for (const w of words) {
          let i = t.indexOf(w);
          while (i >= 0) { const r = new Range(); r.setStart(n, i); r.setEnd(n, i + w.length); ranges.push(r); i = t.indexOf(w, i + w.length); }
        }
      }
    }
    CSS.highlights.set('q', new Highlight(...ranges));
  }

  /* ---------- small things ---------- */
  function crumb() {
    const c = $('#crumb'), p = BY_SLUG.get(here);
    if (c && p && p.group !== 'Start') c.insertAdjacentHTML('beforeend', ` <span aria-hidden="true">›</span> ${p.group}`);
  }
  function headingLinks() {
    $$('main section[id] > h2, main section[id] > h3').forEach(h => {
      const a = document.createElement('a'); a.className = 'hash'; a.href = '#' + h.parentElement.id;
      a.textContent = '#'; a.setAttribute('aria-label', 'Link to this section'); h.appendChild(a);
    });
  }
  function pager() {
    const main = $('main'), i = FLAT.findIndex(p => p.slug === here);
    if (!main || i < 0) return;
    const nav = document.createElement('nav'); nav.className = 'pager'; nav.setAttribute('aria-label', 'Previous and next page');
    const link = (p, cls, word) => `<a class="${cls}" href="${hrefOf(p.slug)}"><small>${word} · ${p.group}</small>${p.title}</a>`;
    nav.innerHTML = (i > 0 ? link(FLAT[i - 1], 'prev', 'Previous') : '') + (i < FLAT.length - 1 ? link(FLAT[i + 1], 'next', 'Next') : '');
    const foot = $('main > footer'); if (foot) main.insertBefore(nav, foot); else main.appendChild(nav);
  }
  function copyText(t) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(t);
    return new Promise(res => { const ta = document.createElement('textarea'); ta.value = t; document.body.appendChild(ta); ta.select(); try { document.execCommand('copy'); } catch (e) { /* nothing to do */ } ta.remove(); res(); });
  }
  function copyButtons() {
    $$('main pre, main .cmd').forEach(el => {
      const src = $('code', el); if (!src) return;
      const b = document.createElement('button'); b.type = 'button'; b.className = 'copy'; b.textContent = 'Copy';
      b.addEventListener('click', e => { e.preventDefault(); copyText(src.innerText.trim()).then(() => { b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy'; }, 1200); }); });
      el.appendChild(b);
    });
  }
  function themeButton() {
    const b = $('#theme'); if (!b) return;
    const root = document.documentElement, order = ['auto', 'light', 'dark'];
    const cur = () => root.dataset.theme || 'auto';
    const label = () => { b.textContent = 'Theme: ' + cur(); };
    label();
    b.addEventListener('click', () => {
      const next = order[(order.indexOf(cur()) + 1) % order.length];
      if (next === 'auto') delete root.dataset.theme; else root.dataset.theme = next;
      try { localStorage.setItem('nem-docs-theme', next === 'auto' ? '' : next); } catch (e) { /* storage refused: the choice lasts this page */ }
      label();
    });
  }
  function openMenu(open) {
    const side = $('aside.side'), b = $('#menu'); if (!side) return;
    side.classList.toggle('open', open);
    if (b) b.setAttribute('aria-expanded', String(open));
  }
  function menuButton() {
    const b = $('#menu'), side = $('aside.side'); if (!b || !side) return;
    b.addEventListener('click', () => openMenu(!side.classList.contains('open')));
    side.addEventListener('click', e => { if (e.target.closest('a')) openMenu(false); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && side.classList.contains('open')) openMenu(false); });
  }
  function openTarget() {
    const id = decodeURIComponent(location.hash.slice(1)); if (!id) return;
    const el = document.getElementById(id); if (!el) return;
    for (let p = el; p; p = p.parentElement) if (p.tagName === 'DETAILS') p.open = true;
    requestAnimationFrame(() => el.scrollIntoView({ block: 'start' }));
  }

  /* ---------- lookup: a reference the reader filters ---------- */
  /* Every div.lookup on the page, built from its own markup (the vocabulary is in docs.css).
     Groups are [data-topic][data-label]; their rows are a tbody's tr (not tr.tg) or .lk-item
     elements. A chip a group; a "Silent" chip when a row carries span.lv[data-level="silent"];
     button.chip[data-tag] the page wrote narrows to rows whose data-tags holds the tag. A line
     pasted from a build log is matched against .msg[id][data-match] fragments (split by |), and
     shows the rows whose data-msg names that message. */
  function lookups() {
    const msgs = $$('.msg[id][data-match]');
    const linked = param('find');
    $$('.lookup').forEach(box => {
      const input = $('.tools input', box), chipsEl = $('.chips', box), countEl = $('.count', box), found = $('.found', box);
      const groups = $$('[data-topic][data-label]', box);
      const rowsOf = g => $$(':scope > tr:not(.tg), .lk-item', g);
      const rows = groups.flatMap(rowsOf);
      if (!input || !rows.length) return;
      const group = new Map(groups.flatMap(g => rowsOf(g).map(r => [r, g])));
      const words = new Map(rows.map(r => [r, (r.textContent + ' ' + (r.dataset.k || '')).toLowerCase()]));
      const noun = box.dataset.noun || 'rows';
      let topic = '', silent = false, tag = '';

      const chip = (label, press, n) => {
        const b = document.createElement('button');
        b.type = 'button'; b.className = 'chip'; b.textContent = label; b.setAttribute('aria-pressed', 'false');
        if (n != null) b.insertAdjacentHTML('beforeend', `<span class="n">${n}</span>`);
        b.addEventListener('click', press); return b;
      };
      const tagChips = chipsEl ? $$('button.chip[data-tag]', chipsEl) : [];
      const topicChips = !chipsEl ? [] : groups.map(g => {
        const b = chip(g.dataset.label, () => { topic = topic === g.dataset.topic ? '' : g.dataset.topic; run(); },
          'counts' in box.dataset ? rowsOf(g).length : null);
        b.dataset.topic = g.dataset.topic; chipsEl.insertBefore(b, tagChips[0] || null); return b;
      });
      tagChips.forEach(b => {
        b.type = 'button'; b.setAttribute('aria-pressed', 'false');
        if ('counts' in box.dataset && !$('.n', b)) {
          const n = rows.filter(r => (r.dataset.tags || '').split(/\s+/).includes(b.dataset.tag)).length;
          b.insertAdjacentHTML('beforeend', `<span class="n">${n}</span>`);
        }
        b.addEventListener('click', () => { tag = tag === b.dataset.tag ? '' : b.dataset.tag; run(); });
      });
      let silentChip = null;
      if (chipsEl && rows.some(r => $('.lv[data-level="silent"]', r))) {
        silentChip = chip('Silent', () => { silent = !silent; run(); });
        silentChip.classList.add('silent'); silentChip.title = 'What no build reports'; chipsEl.appendChild(silentChip);
      }

      const messageIn = q => {
        if (q.length < 12) return null;
        for (const m of msgs) for (const f of m.dataset.match.split('|')) if (f && q.includes(f.toLowerCase())) return m;
        return null;
      };
      const titleOf = m => {
        const sec = m.closest('section'), h = sec && $(':scope > h3, :scope > h2', sec);
        if (!h) return 'the message';
        const c = h.cloneNode(true); $$('.hash', c).forEach(x => x.remove()); return c.textContent.trim();
      };

      function run() {
        topicChips.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.topic === topic)));
        tagChips.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.tag === tag)));
        if (silentChip) silentChip.setAttribute('aria-pressed', String(silent));
        const q = input.value.trim().toLowerCase();
        const msg = messageIn(q);
        const ws = msg ? [] : q.split(/\s+/).filter(Boolean);
        let shown = 0;
        rows.forEach(r => {
          let ok = (!topic || group.get(r).dataset.topic === topic)
            && (!silent || !!$('.lv[data-level="silent"]', r))
            && (!tag || (r.dataset.tags || '').split(/\s+/).includes(tag));
          if (ok && msg) ok = (r.dataset.msg || '').split(/\s+/).includes(msg.id);
          if (ok && ws.length) ok = ws.every(w => words.get(r).includes(w));
          r.hidden = !ok; if (ok) shown++;
        });
        groups.forEach(g => { g.hidden = !rowsOf(g).some(r => !r.hidden); });
        if (countEl) countEl.textContent = (q || topic || silent || tag) ? `${shown} of ${rows.length} ${noun}` : `${rows.length} ${noun}`;
        if (found) {
          found.replaceChildren();
          found.hidden = !msg;
          if (msg) {
            const p = document.createElement('p'), s = document.createElement('strong'), a = document.createElement('a');
            a.href = '#' + msg.id; a.textContent = titleOf(msg);
            s.append('That message is under ', a); p.append(s);
            found.append(p);
            const asks = $$(':scope > p', msg).find(x => /Asks:/.test(x.textContent));
            if (asks) found.append(asks.cloneNode(true));
          }
        }
      }
      input.addEventListener('input', run);
      input.addEventListener('keydown', e => { if (e.key === 'Escape') { input.value = ''; topic = ''; silent = false; tag = ''; run(); } });
      if (linked) input.value = linked;   // a lookup can be linked: page.html?find=words
      run();
    });
  }

  /* ---------- page hooks ---------- */
  const hooks = {
    /* components.html: each live sample's markup, read from the sample itself so the two never differ. */
    components() {
      $$('.demo').forEach(d => {
        const live = $('.demo-live', d), code = $('.demo-code', d); if (!live || !code) return;
        const lines = live.innerHTML.replace(/^\s*\n/, '').replace(/\s+$/, '').split('\n');
        const ind = Math.min(...lines.filter(l => l.trim()).map(l => l.match(/^ */)[0].length));
        const pre = document.createElement('pre'), c = document.createElement('code');
        c.textContent = lines.map(l => l.slice(ind)).join('\n');
        pre.appendChild(c); code.replaceChildren(pre);
      });
    },
    /* index.html: say in the console which page of PAGES the front door does not link. */
    index() {
      const linked = new Set($$('main a[href]').map(a => a.getAttribute('href').replace(/#.*$/, '').replace(/\.html$/, '')));
      const missing = FLAT.filter(p => p.slug !== 'index' && !linked.has(p.slug)).map(p => p.slug);
      if (missing.length) console.warn('index.html links no page for: ' + missing.join(', '));
    },
  };

  const hook = hooks[here];
  if (hook) hook();
  lookups();
  const toc = buildNav();
  const links = buildToc(toc);
  crumb();
  themeButton();
  menuButton();
  setupSearch(links);
  headingLinks();
  copyButtons();
  pager();
  previewLinks();
  trackToc(links);
  openTarget();
  window.addEventListener('hashchange', openTarget);
})();
