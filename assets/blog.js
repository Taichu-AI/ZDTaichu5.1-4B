(() => {
  'use strict';

  const D = window.TAICHU_DATA;
  const zh = document.documentElement.lang === 'zh-CN';
  const t = (cn, en) => (zh ? cn : en);
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = v => (v === null || v === undefined ? '—' : Number(v).toFixed(2));
  const mean = arr => arr.reduce((a, b) => a + b, 0) / arr.length;

  /* -------------------------------------------------------------------------
   * Toast & Clipboard Copy
   * ----------------------------------------------------------------------- */
  const toastEl = $('.toast');
  let toastTimer;
  function notify(msg) {
    if (!toastEl) return;
    toastEl.hidden = false;
    toastEl.textContent = msg;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toastEl.hidden = true; }, 2100);
  }
  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.cssText = 'position:fixed;left:-9999px';
      document.body.append(ta);
      ta.select();
      try { document.execCommand('copy'); } catch {}
      ta.remove();
    }
    notify(t('已复制到剪贴板', 'Copied to clipboard'));
  }

  function downloadCsv(filename, header, rows) {
    const csvCell = v => {
      const s = v === null || v === undefined ? '' : String(v);
      return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    };
    const body = '\ufeff' + [header, ...rows].map(r => r.map(csvCell).join(',')).join('\n') + '\n';
    const blob = new Blob([body], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  /* -------------------------------------------------------------------------
   * Floating Chart Tooltip
   * ----------------------------------------------------------------------- */
  const tip = document.createElement('div');
  tip.className = 'chart-tip';
  tip.hidden = true;
  document.body.append(tip);

  function bindTooltips(root) {
    $$('[data-tip]', root).forEach(el => {
      el.style.cursor = 'pointer';
      el.addEventListener('mouseenter', e => {
        tip.innerHTML = el.dataset.tip;
        tip.hidden = false;
        moveTip(e);
      });
      el.addEventListener('mousemove', moveTip);
      el.addEventListener('mouseleave', () => { tip.hidden = true; });
    });
  }
  function moveTip(e) {
    const pad = 14;
    let x = e.clientX + pad;
    let y = e.clientY + pad;
    const w = tip.offsetWidth || 200;
    const h = tip.offsetHeight || 60;
    if (x + w > window.innerWidth - 12) x = e.clientX - w - pad;
    if (y + h > window.innerHeight - 12) y = e.clientY - h - pad;
    tip.style.left = Math.max(8, x) + 'px';
    tip.style.top = Math.max(8, y) + 'px';
  }

  /* -------------------------------------------------------------------------
   * 1. Embodied Manipulation 3-in-1 Interactive Panel
   * ----------------------------------------------------------------------- */
  const manipRoot = $('#manip-panel');
  if (manipRoot && D) {
    const state = {
      tab: 'full',
      sortKey: null,
      sortDir: 'desc'
    };

    const SERIES_COLORS = ['#5b21b6', '#64748b', '#8b5cf6', '#a78bfa', '#94a3b8', '#cbd5e1'];

    function renderManipChart(tab) {
      if (tab === 'robodojo') {
        const rows = D.robodojoSpecialist.rows;
        const W = 880, rowH = 44, top = 26, left = 236, right = 148, chartW = W - left - right;
        const H = top + rows.length * rowH + 34;
        const maxVal = 70;
        const parts = [
          `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="RoboDojo Specialist Score">`,
          `<g font-family="var(--font-sans)" style="font-variant-numeric:tabular-nums">`
        ];
        for (let tick = 0; tick <= 70; tick += 10) {
          const x = left + (tick / maxVal) * chartW;
          parts.push(`<line x1="${x.toFixed(1)}" y1="${top - 6}" x2="${x.toFixed(1)}" y2="${H - 28}" stroke="${tick === 0 ? '#cfc9de' : '#eeeaf5'}"/>`);
          parts.push(`<text x="${x.toFixed(1)}" y="${H - 10}" text-anchor="middle" font-size="11.5" fill="#706982">${tick}</text>`);
        }
        const oursScore = rows.find(r => r.ours).score;
        rows.forEach((r, i) => {
          const y = top + i * rowH;
          const bw = (r.score / maxVal) * chartW;
          const lbl = zh ? r.labelZh : r.labelEn;
          const fill = r.ours ? '#5b21b6' : (r.model === 'GPT-6 Astra' ? '#7c6fa6' : '#c7c1da');
          const tfill = r.ours ? '#4c1d95' : '#2c273b';
          const valLabel = r.sr !== null ? `${fmt(r.score)}  (SR ${fmt(r.sr)}%)` : fmt(r.score);
          const diff = r.ours ? '' : `<div class="tip-sub">vs ZDTaichu5.1-4B: ${(r.score - oursScore >= 0 ? '+' : '') + (r.score - oursScore).toFixed(2)}</div>`;
          const tipHtml = esc(`<strong>${lbl}</strong><div>Score: ${fmt(r.score)}${r.sr !== null ? ' · SR: ' + fmt(r.sr) + '%' : ''}</div>${diff}`);
          parts.push(`<g data-tip="${tipHtml}">`);
          parts.push(`<text x="${left - 12}" y="${y + 19}" text-anchor="end" font-size="13.5" font-weight="${r.ours ? 700 : 500}" fill="${tfill}">${esc(lbl)}</text>`);
          parts.push(`<rect x="${left}" y="${y + 4}" width="${chartW}" height="22" rx="5" fill="#f3f1f8"/>`);
          parts.push(`<rect x="${left}" y="${y + 4}" width="${Math.max(4, bw).toFixed(1)}" height="22" rx="5" fill="${fill}"/>`);
          parts.push(`<text x="${(left + bw + 9).toFixed(1)}" y="${y + 19}" font-size="13" font-weight="${r.ours ? 720 : 600}" fill="${tfill}">${esc(valLabel)}</text>`);
          parts.push(`</g>`);
        });
        parts.push(`</g></svg>`);
        return { legend: '', svg: parts.join(''), noMin: false };
      }

      const ds = tab === 'full' ? D.manipulationFull : D.manipulationNoVla;
      const models = ds.chartModels.map(name => ds.rows.find(r => r.model === name)).filter(Boolean);
      const metrics = ds.metrics;
      const W = 900, H = 310, left = 42, right = 18, top = 24, bottom = 42;
      const chartW = W - left - right, chartH = H - top - bottom;
      const groupW = chartW / metrics.length;
      const nBars = models.length;
      const barW = Math.min(34, (groupW - 34) / nBars);
      const barGap = 5;
      const clusterW = nBars * barW + (nBars - 1) * barGap;
      const oursRow = ds.rows.find(r => r.ours);

      const legend = models.map((m, idx) =>
        `<span class="legend-item${m.ours ? ' ours' : ''}"><span class="legend-dot" style="background:${SERIES_COLORS[idx]}"></span>${esc(m.model)}</span>`
      ).join('');

      const parts = [
        `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Manipulation chart">`,
        `<g font-family="var(--font-sans)" style="font-variant-numeric:tabular-nums">`
      ];
      for (let tick = 0; tick <= 100; tick += 20) {
        const y = top + chartH - (tick / 100) * chartH;
        parts.push(`<line x1="${left}" y1="${y.toFixed(1)}" x2="${W - right}" y2="${y.toFixed(1)}" stroke="${tick === 0 ? '#c9c1dc' : '#eeeaf5'}"/>`);
        parts.push(`<text x="${left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11.5" fill="#706982">${tick}</text>`);
      }

      metrics.forEach((met, gi) => {
        const gx = left + gi * groupW + (groupW - clusterW) / 2;
        const gCenter = left + gi * groupW + groupW / 2;
        parts.push(`<text x="${gCenter.toFixed(1)}" y="${H - 14}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#14121d">${esc(met.label)}${met.sub ? ' (Score)' : ''}</text>`);
        models.forEach((m, mi) => {
          const val = m[met.key];
          const bx = gx + mi * (barW + barGap);
          if (val === null || val === undefined) {
            parts.push(`<text x="${(bx + barW / 2).toFixed(1)}" y="${top + chartH - 6}" text-anchor="middle" font-size="11" fill="#a19ab2">—</text>`);
            return;
          }
          const bh = (val / 100) * chartH;
          const by = top + chartH - bh;
          const color = SERIES_COLORS[mi];
          const oursVal = oursRow[met.key];
          const diffStr = (m.ours || oursVal == null) ? '' : `<div class="tip-sub">vs ZDTaichu5.1-4B: ${(val - oursVal >= 0 ? '+' : '') + (val - oursVal).toFixed(2)}</div>`;
          const extraSr = (met.key === 'robodojoScore' && m.robodojoSr != null) ? ` · SR ${fmt(m.robodojoSr)}%` : '';
          const tipHtml = esc(`<strong>${m.model}</strong><div>${met.label}: ${fmt(val)}${met.unit}${extraSr}</div>${diffStr}`);
          parts.push(`<g data-tip="${tipHtml}">`);
          parts.push(`<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3.5" fill="${color}"/>`);
          parts.push(`<text x="${(bx + barW / 2).toFixed(1)}" y="${(by - 5).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="${m.ours ? 750 : 560}" fill="${m.ours ? '#4c1d95' : '#433e52'}">${val.toFixed(1)}</text>`);
          parts.push(`</g>`);
        });
      });

      parts.push(`</g></svg>`);
      return { legend, svg: parts.join(''), noMin: false };
    }

    function renderManipTable(tab) {
      if (tab === 'robodojo') {
        const rows = [...D.robodojoSpecialist.rows];
        if (state.sortKey) {
          rows.sort((a, b) => {
            const av = a[state.sortKey] ?? -1, bv = b[state.sortKey] ?? -1;
            return state.sortDir === 'desc' ? bv - av : av - bv;
          });
        }
        const maxScore = Math.max(...rows.map(r => r.score));
        const maxSr = Math.max(...rows.map(r => r.sr ?? -1));
        const sortIcon = k => state.sortKey === k ? (state.sortDir === 'desc' ? '↓' : '↑') : '↕';
        return `
          <div class="table-wrap"><table class="ed-table">
            <thead><tr>
              <th class="col-sticky">${t('模型', 'Model')}</th>
              <th class="sortable${state.sortKey === 'score' ? ' sorted' : ''}" data-sort="score">${t('完成度 Score', 'Completion Score')}<span class="sort-ind">${sortIcon('score')}</span></th>
              <th class="sortable${state.sortKey === 'sr' ? ' sorted' : ''}" data-sort="sr">${t('任务成功率 SR (%)', 'Success Rate (%)')}<span class="sort-ind">${sortIcon('sr')}</span></th>
            </tr></thead>
            <tbody>
              ${rows.map(r => `
                <tr class="${r.ours ? 'row-ours' : ''}">
                  <td class="col-sticky"><span class="model-cell">${esc(zh ? r.labelZh : r.labelEn)}</span></td>
                  <td class="bar-cell${r.score === maxScore ? ' best-val' : ''}"><span class="bar-bg" style="width:${Math.min(92, (r.score / 70) * 92).toFixed(1)}%"></span><span class="bar-val">${fmt(r.score)}</span></td>
                  <td class="bar-cell${r.sr === maxSr ? ' best-val' : ''}">${r.sr !== null ? `<span class="bar-bg" style="width:${Math.min(92, (r.sr / 70) * 92).toFixed(1)}%"></span><span class="bar-val">${fmt(r.sr)}%</span>` : '<span class="bar-val">—</span>'}</td>
                </tr>
              `).join('')}
            </tbody>
          </table></div>
          <div class="table-foot"><span>${t('点击列头可按分数排序。标 * 模型使用各自执行框架。完成度按泛化、精细操作、长程、记忆、开放指令五维等权计算。注：RoboDojo 专项版模型权重暂不开源，配套仿真轨迹数据与评测 Harness 均已开源。', 'Click column headers to sort. Models marked * use their own harness. Completion score weights 5 dimensions equally. Note: the RoboDojo specialist weights are not open-sourced; the RoboDojo SFT trajectories and evaluation harness remain open-source.')}</span></div>
        `;
      }

      const ds = tab === 'full' ? D.manipulationFull : D.manipulationNoVla;
      const rows = [...ds.rows];
      if (state.sortKey) {
        rows.sort((a, b) => {
          const av = a[state.sortKey] ?? -1, bv = b[state.sortKey] ?? -1;
          return state.sortDir === 'desc' ? bv - av : av - bv;
        });
      }
      const maxByKey = {};
      ds.metrics.forEach(m => {
        maxByKey[m.key] = Math.max(...rows.map(r => r[m.key] ?? -1));
      });
      const sortIcon = k => state.sortKey === k ? (state.sortDir === 'desc' ? '↓' : '↑') : '↕';

      return `
        <div class="table-wrap"><table class="ed-table">
          <thead><tr>
            <th class="col-sticky">${t('模型', 'Model')}</th>
            <th style="text-align:left">${t('类型', 'Type')}</th>
            ${ds.metrics.map(m => `
              <th class="sortable${state.sortKey === m.key ? ' sorted' : ''}" data-sort="${m.key}">
                ${esc(m.label)}${m.sub ? `<span class="col-sub">${esc(m.sub)}</span>` : `<span class="col-sub">SR (%)</span>`}
                <span class="sort-ind">${sortIcon(m.key)}</span>
              </th>
            `).join('')}
          </tr></thead>
          <tbody>
            ${rows.map(r => `
              <tr class="${r.ours ? 'row-ours' : ''}">
                <td class="col-sticky"><span class="model-cell">${esc(r.model)}</span></td>
                <td style="text-align:left;color:var(--muted);font-size:.78rem">${esc(zh ? r.catZh : r.catEn)}</td>
                ${ds.metrics.map(m => {
                  const v = r[m.key];
                  if (v === null || v === undefined) return '<td>—</td>';
                  const isBest = Math.abs(v - maxByKey[m.key]) < 1e-9;
                  if (m.key === 'robodojoScore') {
                    return `<td class="bar-cell${isBest ? ' best-val' : ''}">
                      <span class="bar-bg" style="width:${Math.min(92, (v / 65) * 92).toFixed(1)}%"></span>
                      <span class="score-pair" style="position:relative;z-index:1">
                        <span class="score-main">${fmt(v)}</span>
                        <span class="score-sr">${r.robodojoSr !== null ? 'SR ' + fmt(r.robodojoSr) + '%' : 'SR —'}</span>
                      </span>
                    </td>`;
                  }
                  return `<td class="bar-cell${isBest ? ' best-val' : ''}"><span class="bar-bg" style="width:${Math.min(92, v * 0.92).toFixed(1)}%"></span><span class="bar-val">${fmt(v)}</span></td>`;
                }).join('')}
              </tr>
            `).join('')}
          </tbody>
        </table></div>
        <div class="table-foot"><span>${
          tab === 'full'
            ? t('点击任意指标列头排序。均在 PyRUA 框架下启用 VLA 工具评测，数值为任务成功率（%）。', 'Click any metric header to sort. Evaluated with VLA tools enabled in PyRUA; values are success rates (%).')
            : t('点击任意指标列头排序。不调用 VLA 工具，直接进行末端执行器控制（Direct EEF Control）。标 * 模型使用各自执行框架，其余使用 PyRUA。', 'Click any metric header to sort. Direct end-effector control (Direct EEF Control) without VLA tools. Models marked * use their own harness.')
        }</span></div>
      `;
    }

    function exportManipCsv() {
      if (state.tab === 'full') {
        downloadCsv(
          'manipulation-full.csv',
          ['Category', 'Model', 'Scale', 'LIBERO-PRO (%)', 'RoboTwin 2.0 (%)', 'RoboCasa365 (%)'],
          D.manipulationFull.rows.map(r => [r.catEn, r.model, r.scale, fmt(r.libero), fmt(r.robotwin), fmt(r.robocasa)])
        );
      } else if (state.tab === 'novla') {
        downloadCsv(
          'manipulation-no-vla.csv',
          ['Category', 'Model', 'Scale', 'LIBERO-PRO (%)', 'RoboTwin 2.0 (%)', 'RoboCasa365 (%)', 'RoboDojo Score', 'RoboDojo SR (%)'],
          D.manipulationNoVla.rows.map(r => [r.catEn, r.model, r.scale, fmt(r.libero), fmt(r.robotwin), r.robocasa ?? '', fmt(r.robodojoScore), r.robodojoSr ?? ''])
        );
      } else {
        downloadCsv(
          'robodojo-specialist.csv',
          ['Model', 'Scale', 'Completion Score', 'Success Rate (%)'],
          D.robodojoSpecialist.rows.map(r => [r.labelEn, r.scale, fmt(r.score), r.sr ?? ''])
        );
      }
    }

    function renderManip() {
      const ds = state.tab === 'full' ? D.manipulationFull : (state.tab === 'novla' ? D.manipulationNoVla : D.robodojoSpecialist);
      const chart = renderManipChart(state.tab);
      $('#manip-callout', manipRoot).innerHTML = ds.takeaway[zh ? 'zh' : 'en'];
      $('#manip-legend', manipRoot).innerHTML = chart.legend;
      $('#manip-legend', manipRoot).hidden = !chart.legend;
      $('#manip-svg', manipRoot).innerHTML = chart.svg;
      $('#manip-table', manipRoot).innerHTML = renderManipTable(state.tab);
      bindTooltips(manipRoot);

      $$('[data-sort]', manipRoot).forEach(th => {
        th.addEventListener('click', () => {
          const k = th.dataset.sort;
          if (state.sortKey === k) state.sortDir = state.sortDir === 'desc' ? 'asc' : 'desc';
          else { state.sortKey = k; state.sortDir = 'desc'; }
          renderManip();
        });
      });
    }

    $$('#manip-tabs button', manipRoot).forEach(btn => {
      btn.addEventListener('click', () => {
        state.tab = btn.dataset.tab;
        state.sortKey = null;
        $$('#manip-tabs button', manipRoot).forEach(b => b.setAttribute('aria-selected', String(b === btn)));
        renderManip();
      });
    });
    $('#manip-dl', manipRoot).addEventListener('click', exportManipCsv);
    renderManip();
  }

  /* -------------------------------------------------------------------------
   * 2. General Vision & Spatial Reasoning (Pareto Scatter + Tiered Table)
   * ----------------------------------------------------------------------- */
  const visionRoot = $('#vision-panel');
  if (visionRoot && D) {
    const V = D.vision;
    const allBenchmarks = V.areas.flatMap(a => a.benchmarks);
    const spatialBenchmarks = V.areas.filter(a => a.domain === 'spatial').flatMap(a => a.benchmarks);
    const generalBenchmarks = V.areas.filter(a => a.domain === 'general').flatMap(a => a.benchmarks);
    const modelMap = Object.fromEntries(V.models.map(m => [m.id, m]));

    function computeMeans(list) {
      const out = {};
      V.models.forEach(m => { out[m.id] = mean(list.map(b => b.scores[m.id])); });
      return out;
    }
    const overallMeans = computeMeans(allBenchmarks);
    const spatialMeans = computeMeans(spatialBenchmarks);
    const generalMeans = computeMeans(generalBenchmarks);

    function renderScoreCells(scoresMap) {
      const peerMax = Math.max(scoresMap.zd51, scoresMap.qwen35_4b);
      const cols = [];
      V.groups.forEach((g, gi) => {
        g.cols.forEach((colId, ci) => {
          const borderCls = (gi > 0 && ci === 0) ? ' border-left-group' : '';
          const v = scoresMap[colId];
          const isOurs = colId === 'zd51';
          const isBest = g.id === 'peer4b' && Math.abs(v - peerMax) < 1e-9;
          const classes = [];
          if (isOurs) classes.push('col-ours');
          if (isBest) classes.push('best-val');
          if (borderCls) classes.push('border-left-group');
          cols.push(`<td class="${classes.join(' ')}">${fmt(v)}</td>`);
        });
      });
      return cols.join('');
    }

    function renderVisionTable() {
      const groupHeaders = V.groups.map((g, gi) =>
        `<th colspan="${g.cols.length}" class="${g.id === 'peer4b' ? 'group-ours' : ''}${gi > 0 ? ' border-left-group' : ''}">${esc(zh ? g.zh : g.en)}</th>`
      ).join('');

      const colHeaders = V.groups.map((g, gi) =>
        g.cols.map((colId, ci) => {
          const b = (gi > 0 && ci === 0) ? ' border-left-group' : '';
          const m = modelMap[colId];
          return `<th class="${m.ours ? 'col-ours' : ''}${b}">${esc(m.short)}<span class="col-sub">${esc(m.scale)}</span></th>`;
        }).join('')
      ).join('');

      const bodyRows = [];
      V.areas.forEach((area, ai) => {
        const areaLabel = zh ? area.zh : area.en;
        area.benchmarks.forEach((b, bi) => {
          const rowCls = (ai > 0 && bi === 0) ? ' class="area-start"' : '';
          const catTd = bi === 0
            ? `<th class="cat-cell" rowspan="${area.benchmarks.length}">${esc(areaLabel)}</th>`
            : '';
          bodyRows.push(`<tr${rowCls}>${catTd}<th class="bm-cell">${esc(b.name)}</th>${renderScoreCells(b.scores)}</tr>`);
        });
      });

      bodyRows.push(`<tr class="row-avg"><th class="col-summary" colspan="2">${t('通用视觉与推理平均 (7 项)', 'General Vision & Reasoning Mean (7)')}</th>${renderScoreCells(generalMeans)}</tr>`);
      bodyRows.push(`<tr class="row-avg"><th class="col-summary" colspan="2">${t('空间与具身理解平均 (7 项)', 'Spatial & Embodied Mean (7)')}</th>${renderScoreCells(spatialMeans)}</tr>`);
      bodyRows.push(`<tr class="row-total"><th class="col-summary" colspan="2">${t('14 项总体平均', 'Overall Mean (14)')}</th>${renderScoreCells(overallMeans)}</tr>`);

      $('#vision-table', visionRoot).innerHTML = `
        <div class="table-wrap"><table class="ed-table vision-compact">
          <thead>
            <tr class="group-row">
              <th class="cat-cell" rowspan="2">${t('类别', 'Category')}</th>
              <th class="bm-cell" rowspan="2">${t('评测集', 'Benchmark')}</th>
              ${groupHeaders}
            </tr>
            <tr>${colHeaders}</tr>
          </thead>
          <tbody>${bodyRows.join('')}</tbody>
        </table></div>
      `;
    }

    $('#vision-callout', visionRoot).innerHTML = V.takeaway[zh ? 'zh' : 'en'];
    $('#vision-dl', visionRoot).addEventListener('click', () => {
      downloadCsv(
        'vision-14-benchmarks.csv',
        ['Category', 'Benchmark', ...V.models.map(m => m.name)],
        V.areas.flatMap(a => a.benchmarks.map(b => [a.en, b.name, ...V.models.map(m => fmt(b.scores[m.id]))]))
      );
    });

    renderVisionTable();
  }

  /* -------------------------------------------------------------------------
   * 3. Embodied 5-Benchmark Head-to-Head Split Card
   * ----------------------------------------------------------------------- */
  const embRoot = $('#embodied-panel');
  if (embRoot && D) {
    const E = D.embodied;
    const ranked = E.models.map(m => ({ ...m, mean: mean(m.scores) })).sort((a, b) => b.mean - a.mean);
    const ours = ranked.find(m => m.ours);
    let selectedId = ranked.find(m => !m.ours).id; // Default: Cosmos3 Nano

    $('#embodied-callout', embRoot).innerHTML = E.takeaway[zh ? 'zh' : 'en'];

    function renderEmbodied() {
      $('#emb-rank-list', embRoot).innerHTML = ranked.map((m, idx) => {
        const cls = ['emb-rank-item'];
        if (m.ours) cls.push('is-ours');
        else if (m.id === selectedId) cls.push('is-selected');
        const tag = m.ours ? `#1` : `#${idx + 1}`;
        return `
          <button type="button" class="${cls.join(' ')}" data-model="${m.id}" ${m.ours ? 'disabled' : ''}>
            <div class="emb-rank-top">
              <span class="emb-rank-name"><span class="rank-badge">${tag}</span>${esc(m.name)}</span>
              <span class="emb-rank-score">${fmt(m.mean)}</span>
            </div>
            <div class="emb-track"><div class="emb-fill" style="width:${Math.min(100, (m.mean / 70) * 100).toFixed(1)}%"></div></div>
          </button>
        `;
      }).join('');

      const opp = ranked.find(m => m.id === selectedId);
      const meanDelta = ours.mean - opp.mean;
      const deltaTag = `<span class="delta-pill ${meanDelta >= 0 ? 'delta-pos' : 'delta-neg'}">${meanDelta >= 0 ? '+' : ''}${meanDelta.toFixed(2)}</span>`;

      $('#emb-detail', embRoot).innerHTML = `
        <div>
          <div class="emb-detail-head">
            <h4>ZDTaichu5.1-4B vs ${esc(opp.name)}</h4>
            <span>${t('均分差', 'Mean Δ')} ${deltaTag}</span>
          </div>
          <div class="h2h-rows">
            ${E.benchmarks.map((bname, bi) => {
              const a = ours.scores[bi], b = opp.scores[bi], d = a - b;
              return `
                <div>
                  <div class="h2h-row-head">
                    <span class="h2h-name">${esc(bname)}</span>
                    <span class="h2h-nums">
                      <span class="h2h-ours">${fmt(a)}</span>
                      <span class="h2h-opp">vs ${fmt(b)}</span>
                      <span class="delta-pill ${d >= 0 ? 'delta-pos' : 'delta-neg'}">${d >= 0 ? '+' : ''}${d.toFixed(2)}</span>
                    </span>
                  </div>
                  <div class="h2h-bars">
                    <div class="h2h-bar-track"><div class="h2h-bar-ours" style="width:${a.toFixed(1)}%"></div></div>
                    <div class="h2h-bar-track"><div class="h2h-bar-opp" style="width:${b.toFixed(1)}%"></div></div>
                  </div>
                </div>
              `;
            }).join('')}
          </div>
        </div>
        <div class="emb-detail-foot">
          ${t(
            '注：5 项基准等权平均。ZDTaichu5.1-4B 的 CV-Bench-2D 为 84.97、CV-Bench-3D 为 93.58（均值 89.28）。紫条为 ZDTaichu5.1-4B，灰条为当前选中对比模型。',
            'Equal-weight mean across 5 benchmarks. ZDTaichu5.1-4B scores 84.97 on CV-Bench-2D and 93.58 on CV-Bench-3D (mean 89.28). Violet = ZDTaichu5.1-4B, gray = selected baseline.'
          )}
        </div>
      `;

      $$('#emb-rank-list button:not(:disabled)', embRoot).forEach(btn => {
        btn.addEventListener('click', () => {
          selectedId = btn.dataset.model;
          renderEmbodied();
        });
      });
    }

    $('#emb-dl', embRoot).addEventListener('click', () => {
      downloadCsv(
        'embodied-5-benchmarks.csv',
        ['Benchmark', ...ranked.map(m => m.name)],
        [
          ...E.benchmarks.map((b, bi) => [b, ...ranked.map(m => fmt(m.scores[bi]))]),
          ['Mean (5 benchmarks)', ...ranked.map(m => fmt(m.mean))]
        ]
      );
    });
    renderEmbodied();
  }

  /* -------------------------------------------------------------------------
   * 4. Video Cinema Switcher, Captions & Controls
   * ----------------------------------------------------------------------- */
  const gallery = $('#recordings');
  if (gallery) {
    const tabs = $$('#video-tabs button');
    const panels = tabs.map(b => document.getElementById(b.getAttribute('aria-controls')));
    const videos = $$('video', gallery);
    const autoplay = $('#autoplay');
    const expandBtn = $('#expand');
    let current = 0;
    let expanded = false;

    function selectVideo(idx) {
      current = idx;
      tabs.forEach((b, i) => b.setAttribute('aria-selected', String(i === idx)));
      panels.forEach((p, i) => {
        p.hidden = !expanded && i !== idx;
        if (p.hidden) videos[i].pause();
      });
    }

    function playClip(video, sec) {
      if (sec !== undefined) video.currentTime = sec;
      video.play().catch(err => {
        if (err.name !== 'AbortError') notify(t('请点击视频播放键继续', 'Press play on the video to continue'));
      });
    }

    videos.forEach((video, idx) => {
      const card = video.closest('.video-card');
      const startBtn = $('.start-video', card);
      const jumpBtn = $('[data-seconds]', card);
      const cues = $('.captions', card);
      if (cues && window.VTTCue && video.addTextTrack) {
        const track = video.addTextTrack('subtitles', 'English', 'en');
        for (const [from, to, text] of JSON.parse(cues.textContent)) {
          const cue = new VTTCue(from, to, text);
          if (idx === 2) cue.line = 0;
          track.addCue(cue);
        }
        track.mode = 'showing';
      }
      if (startBtn) startBtn.onclick = () => playClip(video);
      if (jumpBtn) jumpBtn.onclick = () => playClip(video, Number(jumpBtn.dataset.seconds));
      video.addEventListener('play', () => {
        current = idx;
        videos.forEach(o => { if (o !== video) o.pause(); });
        if (startBtn) startBtn.hidden = true;
      });
      video.addEventListener('ended', () => {
        if (startBtn) startBtn.hidden = false;
        if (!autoplay?.checked || expanded || idx !== current || idx + 1 >= videos.length) return;
        selectVideo(idx + 1);
        const next = videos[idx + 1];
        next.muted = video.muted;
        next.volume = video.volume;
        playClip(next, 0);
      });
    });

    tabs.forEach((b, i) => b.addEventListener('click', () => selectVideo(i)));
    if (expandBtn) {
      const moreTxt = expandBtn.textContent;
      expandBtn.addEventListener('click', () => {
        expanded = !expanded;
        $('#video-tabs').hidden = expanded;
        expandBtn.textContent = expanded ? expandBtn.dataset.less : moreTxt;
        if (autoplay) autoplay.disabled = expanded;
        selectVideo(current);
      });
    }
    selectVideo(0);
  }

  /* -------------------------------------------------------------------------
   * 5. Copy Buttons, Share, Lightbox Viewer & Scroll-Spy TOC
   * ----------------------------------------------------------------------- */
  $('#share')?.addEventListener('click', () => copyText(location.href));
  $$('[data-copy]').forEach(btn => {
    btn.addEventListener('click', () => {
      const target = document.getElementById(btn.dataset.copy);
      copyText(target ? target.textContent.trim() : btn.dataset.copy);
    });
  });
  $$('[data-copy-text]').forEach(btn => {
    btn.addEventListener('click', () => copyText(btn.dataset.copyText));
  });

  // Lightbox for Architecture figure
  const viewer = $('#viewer');
  if (viewer) {
    const img = $('img', viewer);
    const pan = $('.pan', viewer);
    const zoom = $('#zoom', viewer);
    const zoomLabel = zoom.textContent;
    const setZoom = large => {
      pan.classList.toggle('large', large);
      zoom.textContent = large ? zoom.dataset.fit : zoomLabel;
    };
    $$('a.enlarge').forEach(a => {
      a.addEventListener('click', e => {
        if (!viewer.showModal) return;
        e.preventDefault();
        img.src = a.href;
        img.alt = $('img', a)?.alt || '';
        const dl = $('a[download]', viewer);
        dl.href = a.href;
        dl.download = a.href.split('/').pop();
        viewer.showModal();
        setZoom(false);
      });
    });
    zoom.onclick = img.onclick = () => setZoom(!pan.classList.contains('large'));
    $('#close', viewer).onclick = () => viewer.close();
    viewer.addEventListener('click', e => { if (e.target === viewer) viewer.close(); });
  }

  // Scroll progress & TOC spy
  const toc = $('#contents');
  const menuBtn = $('#menu');
  const tocLinks = $$('#contents a:not(.to-top)');
  const sections = tocLinks.map(a => $(a.hash)).filter(Boolean);
  const progress = $('#progress');
  const langLink = $('#language');
  const partner = langLink?.getAttribute('href') || '';
  let lastIdx = -1;

  function onScroll() {
    const max = document.documentElement.scrollHeight - window.innerHeight;
    const ratio = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
    if (progress) progress.style.transform = `scaleX(${ratio})`;
    let idx = -1;
    sections.forEach((sec, i) => { if (sec.getBoundingClientRect().top <= 140) idx = i; });
    if (ratio > 0.995) idx = sections.length - 1;
    if (idx !== lastIdx) {
      tocLinks.forEach((a, i) => {
        if (i === idx) a.setAttribute('aria-current', 'location');
        else a.removeAttribute('aria-current');
      });
      if (langLink) langLink.href = partner + (idx < 0 ? '' : tocLinks[idx].hash);
      lastIdx = idx;
    }
  }
  window.addEventListener('scroll', () => requestAnimationFrame(onScroll), { passive: true });
  window.addEventListener('resize', () => requestAnimationFrame(onScroll));
  onScroll();

  if (menuBtn && toc) {
    menuBtn.addEventListener('click', () => toc.classList.toggle('open'));
    $('.dismiss', toc)?.addEventListener('click', () => toc.classList.remove('open'));
    document.addEventListener('click', e => {
      if (!menuBtn.contains(e.target) && (!toc.contains(e.target) || e.target.closest('a'))) {
        toc.classList.remove('open');
      }
    });
  }
})();
