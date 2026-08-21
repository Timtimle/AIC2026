(() => {
  'use strict';
  const BUILD = 'aic2026-gpt56-explicit-events-v10-20260820';
  const TASK = location.pathname === '/qa' ? 'qa' : 'trake';
  const BTN_ID = TASK === 'qa' ? 'aic-qa-export-live' : 'aic-trake-export-live';
  const LABEL = TASK === 'qa' ? 'Export Q&A ≤100 CSV' : 'Export TRAKE EXACT ≤100 CSV';
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));
  const clean = (v) => String(v ?? '').trim();
  const rawText = (v) => String(v ?? '');
  const intFrame = (v) => {
    const n = Number(clean(v));
    return Number.isInteger(n) && n >= 0 ? n : null;
  };

  function ensureStyle() {
    if (document.getElementById('aic-task-export-live-style')) return;
    const style = document.createElement('style');
    style.id = 'aic-task-export-live-style';
    style.textContent = `
      #aic-task-export-live-wrap{position:fixed;top:12px;right:210px;z-index:2147483646;display:flex;gap:8px;align-items:center}
      #aic-task-export-live-wrap button{border:1px solid rgba(255,255,255,.22);border-radius:8px;padding:8px 12px;background:#0f766e;color:#fff;font:600 13px/1.2 system-ui,-apple-system,Segoe UI,sans-serif;cursor:pointer;box-shadow:0 6px 18px rgba(0,0,0,.28)}
      #aic-task-export-live-wrap button:disabled{opacity:.55;cursor:wait}
      #aic-task-export-live-status{color:#cbd5e1;font:12px/1.2 system-ui,-apple-system,Segoe UI,sans-serif;max-width:320px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
      @media(max-width:900px){#aic-task-export-live-wrap{top:56px;right:12px}#aic-task-export-live-status{display:none}}
    `;
    document.head.appendChild(style);
  }

  function ensureControl() {
    let wrap = document.getElementById('aic-task-export-live-wrap');
    if (wrap) return document.getElementById(BTN_ID);
    ensureStyle();
    wrap = document.createElement('div');
    wrap.id = 'aic-task-export-live-wrap';
    wrap.dataset.build = BUILD;
    wrap.dataset.task = TASK;
    wrap.innerHTML = `<button type="button" id="${BTN_ID}" title="Export current/queued ${TASK.toUpperCase()} answers to answer/ (Alt+E)">${LABEL} <span style="opacity:.7">Alt+E</span></button><span id="aic-task-export-live-status"></span>`;
    document.body.appendChild(wrap);
    const btn = document.getElementById(BTN_ID);
    btn.addEventListener('click', exportNow);
    return btn;
  }

  function qaFromCode(code) {
    const parts = clean(code).split(',').map(x => x.trim());
    if (parts.length < 3) return null;
    const video_id = parts.shift();
    const frame_id = intFrame(parts.shift());
    const answer = parts.join(',').trim();
    if (!video_id || frame_id === null || !answer || /<answer>|NO_FRAME_MAPPING/i.test(answer)) return null;
    return { video_id, frame_id, answer };
  }

  function trakeFromCode(code) {
    const text = clean(code);
    if (!text || /^INVALID:/i.test(text)) return null;
    const parts = text.split(',').map(x => x.trim()).filter(Boolean);
    if (parts.length < 2) return null;
    const video_id = parts.shift();
    const frame_ids = parts.map(intFrame);
    if (!video_id || !frame_ids.length || frame_ids.some(x => x === null)) return null;
    return { video_id, frame_ids };
  }

  function collectRows() {
    if (TASK === 'qa') {
      let codes = $$('#qa-queue code').map(x => clean(x.textContent)).filter(Boolean);
      if (!codes.length) {
        const current = clean($('#qa-selected-submission')?.textContent);
        if (current && !/Select a frame|NO_FRAME_MAPPING|<answer>/i.test(current)) codes = [current];
      }
      return codes.map(qaFromCode).filter(Boolean);
    }
    let codes = $$('.queue-code').map(x => clean(x.textContent)).filter(Boolean);
    if (!codes.length) {
      const current = clean($('#submissionCodeBox')?.textContent);
      if (current) codes = [current];
    }
    return codes.map(trakeFromCode).filter(Boolean);
  }

  async function exportNow() {
    const btn = ensureControl();
    const status = document.getElementById('aic-task-export-live-status');
    let endpoint = '/api/submission/export';
    let body = null;

    const savedId = localStorage.getItem('aic2026.query_id') || '';
    const rawId = window.prompt(`Query ID for ${TASK.toUpperCase()} (examples: p1-19 → query-p1-19-${TASK}.csv, or 19)`, savedId);
    if (rawId === null) return;
    let queryId = String(rawId).trim().replace(/^query-/i, '');
    queryId = queryId.replace(new RegExp(`-${TASK}(?:\\.csv|\\.txt)?$`, 'i'), '');
    const qmatch = queryId.match(/(?:^|[-_])(\d+)$/);
    const queryNo = qmatch ? Number(qmatch[1]) : NaN;
    if (!qmatch || !Number.isInteger(queryNo) || queryNo < 1 || queryNo > 9999 || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$/.test(queryId)) {
      alert('Query ID must look like p1-19 or 19'); return;
    }
    localStorage.setItem('aic2026.query_id', queryId);

    if (TASK === 'qa') {
      const eventDescription = clean($('#qa-event')?.value);
      const question = clean($('#qa-question')?.value);
      const answer = rawText($('#qa-manual-answer')?.value);
      const mode = clean($('#qa-mode')?.value) || 'auto';
      if (eventDescription && question && answer) {
        endpoint = '/api/qa/export-top100';
        body = { event_description: eventDescription, question, answer, mode, query_no: queryNo, query_id: queryId };
      } else {
        const rows = collectRows();
        if (rows.length) body = { task: 'qa', rows, query_no: queryNo, query_id: queryId };
      }
    } else {
      const snapFn = window.__AIC_TRAKE_EXPORT_SNAPSHOT__;
      const snapshot = typeof snapFn === 'function' ? snapFn() : null;
      if (snapshot?.invalid?.length) {
        const first = snapshot.invalid[0];
        alert(`Visible rank #${first.rank} (${first.video_id}) is missing a valid original frame_id. Fix it before export.`);
        return;
      }
      if (snapshot?.job_id && snapshot?.query) {
        endpoint = '/api/trake/export-top100';
        body = {
          query: snapshot.query,
          mode: snapshot.mode || 'deep',
          query_no: queryNo,
          query_id: queryId,
          job_id: snapshot.job_id,
          visible_rows: snapshot.visible_rows || []
        };
      } else {
        const query = clean($('#queryInput')?.value);
        const mode = clean($('#trakeMode')?.value) || 'deep';
        if (query) {
          alert('This result was produced before the exact-job export fix. Run TRAKE Search once again, then export. No CSV was written.');
          return;
        }
        const rows = collectRows();
        if (rows.length) body = { task: 'trake', rows, query_no: queryNo, query_id: queryId };
      }
    }

    if (!body) {
      const msg = TASK === 'qa'
        ? 'Enter EVENT + QUESTION + answer first.'
        : 'Enter a TRAKE query first.';
      if (status) status.textContent = msg;
      alert(msg);
      return;
    }

    btn.disabled = true;
    btn.textContent = TASK === 'trake' ? 'Exporting exact UI run…' : 'Exporting same run…';
    if (status) status.textContent = TASK === 'trake' ? `Official CSV query-${queryNo}-trake.csv · exact current job + exact visible prefix` : `Official CSV query-${queryNo}-${TASK}.csv · same-run ranking`; 
    try {
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
      let data = {};
      try { data = await res.json(); } catch {}
      if (!res.ok) throw new Error(data.detail || `${res.status} ${res.statusText}`);
      const msg = `Exported ${data.count}/100 → ${data.relative_path || data.path || ''}`;
      if (status) status.textContent = msg;
      btn.textContent = `✓ ${data.count}/100`;
      console.log('[AIC2026 exact export]', data);
      if (TASK === 'trake') {
        if (data.visible_top_video && data.export_top_video && data.visible_top_video !== data.export_top_video) throw new Error(`Top-1 invariant failed: UI=${data.visible_top_video}, export=${data.export_top_video}`);
        if (status) status.textContent = `EXACT export ${data.count}/100 · #1 ${data.export_top_video} · job ${data.source_job_id} → ${data.relative_path || data.path || ''}`;
      }
      setTimeout(() => { btn.innerHTML = `${LABEL} <span style="opacity:.7">Alt+E</span>`; }, 1600);
    } catch (err) {
      const msg = `Export failed: ${err?.message || err}`;
      if (status) status.textContent = msg;
      alert(msg);
      btn.innerHTML = `${LABEL} <span style="opacity:.7">Alt+E</span>`;
    } finally {
      btn.disabled = false;
    }
  }

  function init() {
    ensureControl();
    document.addEventListener('keydown', (e) => {
      if (e.altKey && String(e.key).toLowerCase() === 'e') {
        e.preventDefault();
        e.stopImmediatePropagation();
        exportNow();
      }
    }, true);
    window.__AIC_TASK_EXPORT_LIVE__ = { task: TASK, build: BUILD, collectRows, exportNow };
    console.log(`[AIC2026] ${TASK.toUpperCase()} export hotfix ${BUILD} loaded`);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init, { once: true });
  else init();
})();
