(() => {
  const $ = (id) => document.getElementById(id);
  const query = $('kis-query');
  const searchBtn = $('kis-search');
  const clearBtn = $('kis-clear');
  let exportTop100Btn = $('kis-export-top100');
  let exportStateEl = $('kis-export-state');
  const KIS_EXPORT_BUILD = 'official-submission-v8-20260820';
  const limit = $('kis-limit');
  const modeEl = $('kis-mode');
  const resultsEl = $('kis-results');
  const statusEl = $('kis-status');
  const rewriteEl = $('kis-rewrite');
  const countEl = $('kis-count');
  const visibleCountEl = $('kis-visible-count');
  const timingEl = $('kis-timing');
  const loadingEl = $('kis-loading');
  const loadingStageEl = $('kis-loading-stage');
  const engineEl = $('kis-engine');
  const emptyEl = $('kis-empty');
  const detailEl = $('kis-detail');
  const routeChipsEl = $('kis-route-chips');
  const modalityFiltersEl = $('kis-modality-filters');
  const uniqueVideoEl = $('kis-unique-video');
  const mappedOnlyEl = $('kis-mapped-only');
  const tabsEl = $('kis-tabs');
  const pinCountEl = $('kis-pin-count');
  const shortlistEl = $('kis-shortlist');
  const queryKindEl = $('kis-query-kind');
  const videoModal = $('kis-video-modal');
  const imageModal = $('kis-image-modal');
  const imageFull = $('kis-image-full');
  const imageStage = $('kis-image-stage');
  const videoPlayer = $('kis-video-player');
  const helpModal = $('kis-help-modal');
  const toastEl = $('kis-toast');

  let current = [];
  let currentPayload = {};
  let selected = null;
  let pollTimer = null;
  let searchGeneration = 0;
  let sessionCounter = 1;
  let activeSessionId = null;
  let sessions = [];
  let pinned = new Map();
  let activeModalities = new Set();
  let density = 5;
  let neighborRequestToken = 0;
  let viewerResult = null;
  let viewerScale = 1;
  let viewerX = 0;
  let viewerY = 0;
  let viewerDragging = false;
  let viewerDragStart = null;

  const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt = (v, n=3) => Number.isFinite(Number(v)) ? Number(v).toFixed(n) : '—';
  const resultKey = (r) => `${r.video_id}::${r.keyframe_id}`;
  const isTyping = () => ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName || '') || Boolean(document.activeElement?.isContentEditable);

  function ensureExportControl() {
    if (exportTop100Btn) return exportTop100Btn;
    const host = document.querySelector('.kis-top-actions') || document.querySelector('.kis-control-row');
    if (!host) return null;
    const btn = document.createElement('button');
    btn.id = 'kis-export-top100';
    btn.type = 'button';
    btn.className = 'kis-export-topbar';
    btn.title = 'Fresh ranked Top 100 → answer/KIS_*.csv (Alt+E)';
    btn.innerHTML = 'Export Top 100 <kbd>Alt+E</kbd>';
    const qaLink = host.querySelector('a[href="/qa"]');
    host.insertBefore(btn, qaLink || null);
    exportTop100Btn = btn;
    if (!exportStateEl) {
      exportStateEl = document.createElement('span');
      exportStateEl.id = 'kis-export-state';
      exportStateEl.className = 'kis-export-state';
      exportStateEl.setAttribute('aria-live', 'polite');
      btn.insertAdjacentElement('afterend', exportStateEl);
    }
    return btn;
  }

  function toast(message, kind='ok') {
    toastEl.textContent = message;
    toastEl.className = `kis-toast ${kind}`;
    clearTimeout(toastEl._timer);
    toastEl._timer = setTimeout(() => toastEl.classList.add('hidden'), 1600);
  }

  async function health() {
    try {
      const res = await fetch('/api/health');
      const h = await res.json();
      const dot = engineEl.querySelector('.dot');
      dot.className = 'dot ' + ((h.kis_loaded || h.demo) ? 'ok' : '');
      const state = h.demo ? 'demo' : h.kis_loading ? 'loading' : h.kis_loaded ? 'warm' : 'cold';
      engineEl.querySelector('span:last-child').textContent = `KIS ${h.kis_profile || ''} · ${state}`;
      if (h.kis_error) engineEl.title = h.kis_error;
      if (h.kis_export_build && h.kis_export_build !== KIS_EXPORT_BUILD) {
        engineEl.title = `UI/backend build mismatch: ${KIS_EXPORT_BUILD} vs ${h.kis_export_build}`;
      }
    } catch (_) {
      engineEl.querySelector('.dot').className = 'dot bad';
      engineEl.querySelector('span:last-child').textContent = 'backend offline';
    }
  }

  function setBusy(value, text='Searching…') {
    loadingEl.classList.toggle('hidden', !value);
    loadingStageEl.textContent = text;
    searchBtn.disabled = value;
    const exportBtn = ensureExportControl();
    if (exportBtn) exportBtn.disabled = value;
  }

  function queryKind(text) {
    if (/['"“”‘’][^'"“”‘’]{2,}['"“”‘’]/.test(text)) return 'TEXT';
    if (/\b(?:named|called|name\s+is|tên|ten)(?:\s+(?:là|la))?\s+[^,.!?;:]{2,80}/i.test(text)) return 'NAME';
    if (/\b(text|word|written|sign|poster|banner|logo|label|credit|subtitle|watermark|chữ|dòng chữ|văn bản|bảng hiệu|biển số|phụ đề)\b/i.test(text)) return 'OCR';
    if (/\b(says?|speaks?|talking|interview|speech|nói|phỏng vấn|phát biểu)\b/i.test(text)) return 'ASR';
    return 'AUTO';
  }

  function updateQueryKind() {
    const kind = queryKind(query.value);
    queryKindEl.textContent = kind;
    queryKindEl.dataset.kind = kind.toLowerCase();
  }

  function modalityClass(name) {
    const x = String(name || '').toLowerCase();
    if (x.startsWith('ocr')) return 'ocr';
    if (x === 'object') return 'object';
    if (x === 'asr') return 'asr';
    if (x === 'caption') return 'caption';
    if (x === 'pe_core') return 'pe';
    if (x === 'neighbor') return 'neighbor';
    return 'visual';
  }

  function modalityLabel(name) {
    const labels = {visual:'VIS', object:'OBJ', ocr:'OCR', ocr_exact:'OCR!', ocr_strong:'OCR+', asr:'ASR', caption:'CAP', pe_core:'PE', neighbor:'NBR'};
    return labels[name] || String(name || '').toUpperCase();
  }

  function resultModalities(r) {
    const mods = Array.isArray(r.modalities) && r.modalities.length ? r.modalities : ['visual'];
    return [...new Set(mods)];
  }

  function evidenceBadges(r, compact=false) {
    const mods = resultModalities(r);
    const ranks = r.modality_ranks || {};
    return mods.map((m) => {
      const rank = ranks[m];
      const title = rank ? `${m} rank ${rank}` : m;
      return `<span class="kis-evidence ${modalityClass(m)}" title="${esc(title)}">${esc(modalityLabel(m))}${compact || !rank ? '' : `<i>#${esc(rank)}</i>`}</span>`;
    }).join('');
  }

  function filteredResults() {
    let rows = current.slice();
    if (mappedOnlyEl.checked) rows = rows.filter((r) => r.frame_mapping_valid && r.frame_id !== null && r.frame_id !== undefined);
    if (activeModalities.size) {
      rows = rows.filter((r) => resultModalities(r).some((m) => activeModalities.has(m)));
    }
    if (uniqueVideoEl.checked) {
      const seen = new Set();
      rows = rows.filter((r) => {
        if (seen.has(r.video_id)) return false;
        seen.add(r.video_id);
        return true;
      });
    }
    return rows;
  }

  function resultCard(r) {
    const mapped = r.frame_mapping_valid && r.frame_id !== null && r.frame_id !== undefined;
    const key = resultKey(r);
    const isPinned = pinned.has(key);
    const isSelected = selected && resultKey(selected) === key;
    const ts = r.timestamp_seconds == null ? '—' : fmt(r.timestamp_seconds, 2) + 's';
    return `
      <article class="kis-card kis-vbs-card kis-image-first${isSelected ? ' selected' : ''}${isPinned ? ' pinned' : ''}" data-key="${esc(key)}" data-rank="${r.rank}" tabindex="0" title="#${r.rank} · ${esc(r.video_id)} · KF ${esc(r.keyframe_id)} · ${esc(ts)}">
        <div class="kis-thumb kis-vbs-thumb">
          <img src="${esc(r.image_url)}" loading="lazy" alt="${esc(r.video_id)} keyframe ${esc(r.keyframe_id)}" />
          <div class="kis-card-top-overlay">
            <span class="rank">#${r.rank}</span>
            <button class="kis-video-id" data-action="focus-video" title="Temporal context">${esc(r.video_id)}</button>
            <span class="kis-score">${fmt(r.score,4)}</span>
          </div>
          <div class="kis-card-overlays">
            <span class="kis-map ${mapped ? 'ok' : 'bad'}">${mapped ? `F ${esc(r.frame_id)}` : 'UNMAPPED'}</span>
            <button class="kis-card-pin${isPinned ? ' active' : ''}" data-action="pin" title="Pin candidate (P)">${isPinned ? '★' : '☆'}</button>
          </div>
        </div>
      </article>`;
  }

  function render() {
    const rows = filteredResults();
    resultsEl.style.setProperty('--kis-cols', density);
    resultsEl.innerHTML = rows.map(resultCard).join('');
    countEl.textContent = String(current.length);
    visibleCountEl.textContent = rows.length === current.length ? `${rows.length} shown` : `${rows.length}/${current.length} shown`; 

    resultsEl.querySelectorAll('.kis-card').forEach((card) => {
      const getResult = () => current.find((x) => resultKey(x) === card.dataset.key);
      card.addEventListener('click', (e) => {
        const action = e.target.closest('[data-action]')?.dataset.action;
        const r = getResult();
        if (!r) return;
        if (action === 'pin') { e.stopPropagation(); togglePin(r); return; }
        if (action === 'focus-video') { e.stopPropagation(); selectResult(r); loadNeighbors(true); return; }
        selectResult(r);
      });
      card.addEventListener('dblclick', (e) => {
        if (e.target.closest('[data-action]')) return;
        e.preventDefault();
        const r = getResult();
        if (r) openImageViewer(r);
      });
    });
  }

  function selectResult(r) {
    selected = r || null;
    render();
    renderDetail();
  }

  function renderDetail() {
    if (!selected) {
      emptyEl.classList.remove('hidden');
      detailEl.classList.add('hidden');
      detailEl.innerHTML = '';
      return;
    }
    emptyEl.classList.add('hidden');
    detailEl.classList.remove('hidden');
    const mapped = selected.frame_mapping_valid && selected.frame_id != null;
    const key = resultKey(selected);
    const isPinned = pinned.has(key);
    const contributions = selected.modality_contributions || {};
    const contributionRows = Object.entries(contributions)
      .sort((a,b) => Number(b[1]) - Number(a[1]))
      .map(([name, value]) => `<div><span>${esc(modalityLabel(name))}</span><b>${fmt(value,6)}</b></div>`).join('');

    detailEl.innerHTML = `
      <div class="kis-detail-head kis-vbs-detail-head">
        <div><span class="rank">#${selected.rank}</span><strong>${esc(selected.video_id)}</strong></div>
        <div class="kis-detail-badges">${evidenceBadges(selected)}</div>
      </div>
      <div class="kis-detail-image kis-vbs-detail-image"><img src="${esc(selected.image_url)}" alt="Selected keyframe" /></div>
      <div class="kis-detail-actions kis-vbs-actions">
        <button id="kis-copy" class="btn primary" ${mapped ? '' : 'disabled'}>Copy result <kbd>C</kbd></button>
        <button id="kis-pin" class="btn secondary">${isPinned ? '★ Pinned' : '☆ Pin'} <kbd>P</kbd></button>
        <button id="kis-play" class="btn secondary">▶ Video <kbd>V</kbd></button>
        <button id="kis-similar" class="btn secondary">◎ Similar <kbd>S</kbd></button>
      </div>
      <pre class="submission-box kis-vbs-submission">${mapped ? esc(selected.video_id+','+selected.frame_id) : 'Cannot submit: original frame mapping missing'}</pre>
      <div class="kis-detail-meta kis-vbs-meta">
        <div><b>Keyframe</b><span>${esc(selected.keyframe_id)}</span></div>
        <div><b>Original frame</b><span class="${mapped ? 'good-text' : 'bad-text'}">${mapped ? esc(selected.frame_id) : 'UNMAPPED'}</span></div>
        <div><b>Timestamp</b><span>${selected.timestamp_seconds == null ? '—' : fmt(selected.timestamp_seconds,3)+' s'}</span></div>
        <div><b>Final score</b><span>${fmt(selected.score,7)}</span></div>
        <div><b>Visual/base rank</b><span>${selected.base_rank == null ? '—' : '#'+esc(selected.base_rank)}</span></div>
      </div>
      ${contributionRows ? `<div class="kis-contrib"><div class="kis-section-label">Fusion evidence</div>${contributionRows}</div>` : ''}
      <div class="kis-neighbor-head"><span class="kis-section-label">Temporal context</span><span id="kis-neighbor-state" class="shortcut">loading…</span></div>
      <div id="kis-neighbor-strip" class="kis-neighbor-strip"></div>`;

    $('kis-copy').onclick = () => copyResult(selected);
    $('kis-pin').onclick = () => togglePin(selected);
    $('kis-play').onclick = () => playVideo(selected);
    $('kis-similar').onclick = () => searchSimilar(selected);
    detailEl.querySelector('.kis-detail-image img')?.addEventListener('dblclick', () => openImageViewer(selected));
    loadNeighbors(false);
  }

  async function copyResult(r) {
    if (!r || !r.frame_mapping_valid || r.frame_id == null) {
      statusEl.textContent = 'Blocked: result has no validated original frame_id.';
      toast('Unmapped frame — copy blocked', 'bad');
      return;
    }
    const text = `${r.video_id},${r.frame_id}`;
    try { await navigator.clipboard.writeText(text); }
    catch (_) {
      const ta = document.createElement('textarea'); ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove();
    }
    statusEl.textContent = `Copied ${text}`;
    toast(`Copied ${text}`);
  }

  function togglePin(r) {
    if (!r) return;
    const key = resultKey(r);
    if (pinned.has(key)) pinned.delete(key); else pinned.set(key, {...r});
    pinCountEl.textContent = String(pinned.size);
    render();
    if (selected && resultKey(selected) === key) renderDetail();
    renderShortlist();
  }

  function renderShortlist() {
    const rows = [...pinned.values()];
    if (!rows.length) {
      shortlistEl.innerHTML = '<div class="empty kis-shortlist-empty"><b>No pinned candidates</b>Press P or ★ on a result to keep it here.</div>';
      return;
    }
    shortlistEl.innerHTML = rows.map((r) => `
      <div class="kis-shortlist-item" data-key="${esc(resultKey(r))}">
        <img src="${esc(r.image_url)}" loading="lazy" />
        <div><strong>#${r.rank} ${esc(r.video_id)}</strong><span>KF ${esc(r.keyframe_id)} · F ${r.frame_id == null ? '?' : esc(r.frame_id)}</span></div>
        <button data-action="copy" class="kis-mini-btn">Copy</button>
        <button data-action="remove" class="kis-mini-btn">×</button>
      </div>`).join('');
    shortlistEl.querySelectorAll('.kis-shortlist-item').forEach((row) => {
      const r = pinned.get(row.dataset.key);
      row.querySelector('[data-action="copy"]').onclick = () => copyResult(r);
      row.querySelector('[data-action="remove"]').onclick = () => togglePin(r);
      row.querySelector('img').onclick = () => { activatePane('inspect'); selectResult(r); };
      row.querySelector('img').ondblclick = (e) => { e.preventDefault(); openImageViewer(r); };
    });
  }

  async function loadNeighbors(force=false) {
    if (!selected) return;
    const token = ++neighborRequestToken;
    const selectedKey = resultKey(selected);
    const grid = $('kis-neighbor-strip');
    const state = $('kis-neighbor-state');
    if (!grid || !state) return;
    state.textContent = 'loading…';
    try {
      const radius = force ? 18 : 10;
      const res = await fetch(`/api/neighbors/${encodeURIComponent(selected.video_id)}/${encodeURIComponent(selected.keyframe_id)}?radius=${radius}`);
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      if (token !== neighborRequestToken || !selected || resultKey(selected) !== selectedKey) return;
      const frames = data.frames || [];
      state.textContent = `${frames.length} frames`;
      grid.innerHTML = frames.map((f) => {
        const active = String(f.keyframe_id) === String(selected.keyframe_id);
        const ts = f.timestamp_seconds == null ? '' : `${fmt(f.timestamp_seconds,1)}s`;
        return `<button class="kis-neighbor${active ? ' active' : ''}" data-kf="${esc(f.keyframe_id)}" title="KF ${esc(f.keyframe_id)} · F ${esc(f.frame_id)} · ${esc(ts)}">
          <img src="${esc(f.image_url)}" loading="lazy" />
          <span>KF ${esc(f.keyframe_id)}${ts ? ' · '+esc(ts) : ''}</span>
        </button>`;
      }).join('');
      grid.querySelectorAll('.kis-neighbor').forEach((node) => {
        node.onclick = () => {
          const f = frames.find((x) => String(x.keyframe_id) === String(node.dataset.kf));
          if (!f) return;
          const inResults = current.find((x) => x.video_id === f.video_id && String(x.keyframe_id) === String(f.keyframe_id));
          const merged = inResults || {
            rank: selected.rank,
            video_id: f.video_id,
            keyframe_id: f.keyframe_id,
            frame_id: f.frame_id,
            frame_mapping_valid: f.frame_mapping_valid,
            timestamp_seconds: f.timestamp_seconds,
            score: selected.score,
            modalities: selected.modalities,
            modality_ranks: selected.modality_ranks,
            modality_contributions: selected.modality_contributions,
            image_url: f.image_url,
            video_url: selected.video_url,
            base_rank: selected.base_rank,
          };
          selected = merged;
          render();
          renderDetail();
        };
        node.ondblclick = (e) => {
          e.preventDefault();
          const f = frames.find((x) => String(x.keyframe_id) === String(node.dataset.kf));
          if (!f) return;
          const inResults = current.find((x) => x.video_id === f.video_id && String(x.keyframe_id) === String(f.keyframe_id));
          openImageViewer(inResults || {
            rank: selected?.rank || 0, video_id: f.video_id, keyframe_id: f.keyframe_id,
            frame_id: f.frame_id, frame_mapping_valid: f.frame_mapping_valid,
            timestamp_seconds: f.timestamp_seconds, image_url: f.image_url,
            video_url: selected?.video_url, score: selected?.score, modalities: selected?.modalities || []
          });
        };
      });
      grid.querySelector('.kis-neighbor.active')?.scrollIntoView({block:'nearest', inline:'center'});
    } catch (e) {
      if (token !== neighborRequestToken) return;
      state.textContent = 'unavailable';
      grid.innerHTML = `<div class="shortcut">${esc(e.message || e)}</div>`;
    }
  }

  function applyViewerTransform() {
    if (!imageFull) return;
    imageFull.style.transform = `translate(${viewerX}px, ${viewerY}px) scale(${viewerScale})`;
    $('kis-image-reset').textContent = `${Math.round(viewerScale * 100)}%`;
  }

  function resetViewerTransform() {
    viewerScale = 1; viewerX = 0; viewerY = 0;
    applyViewerTransform();
  }

  function viewerRows() {
    const rows = filteredResults();
    return rows.length ? rows : current;
  }

  function prefetchViewerNeighbors(r) {
    const rows = viewerRows();
    const idx = rows.findIndex((x) => resultKey(x) === resultKey(r));
    [idx - 1, idx + 1].forEach((i) => {
      if (i >= 0 && i < rows.length && rows[i]?.image_url) {
        const img = new Image(); img.src = rows[i].image_url;
      }
    });
  }

  function openImageViewer(r) {
    if (!r || !r.image_url) return;
    viewerResult = r;
    $('kis-image-title').textContent = `${r.video_id} · KF ${r.keyframe_id}`;
    const bits = [];
    if (r.frame_id != null) bits.push(`frame ${r.frame_id}`);
    if (r.timestamp_seconds != null) bits.push(`${fmt(r.timestamp_seconds, 3)} s`);
    if (r.rank != null) bits.push(`#${r.rank}`);
    $('kis-image-meta').textContent = bits.join(' · ');
    imageFull.src = r.image_url;
    imageFull.alt = `${r.video_id} keyframe ${r.keyframe_id}`;
    resetViewerTransform();
    imageModal.classList.remove('hidden');
    prefetchViewerNeighbors(r);
  }

  function closeImageViewer() {
    imageModal.classList.add('hidden');
    imageFull.removeAttribute('src');
    viewerResult = null;
    viewerDragging = false;
  }

  function stepImageViewer(delta) {
    const rows = viewerRows();
    if (!rows.length || !viewerResult) return;
    let idx = rows.findIndex((x) => resultKey(x) === resultKey(viewerResult));
    if (idx < 0) idx = 0;
    idx = Math.max(0, Math.min(rows.length - 1, idx + delta));
    selectResult(rows[idx]);
    openImageViewer(rows[idx]);
  }

  async function searchSimilar(r) {
    if (!r) return;
    const similarityMode = modeEl.value === 'pe' ? 'pe' : (modeEl.value === 'fast' ? 'siglip' : 'dual');
    setBusy(true, 'image similarity');
    statusEl.textContent = `similarity · ${r.video_id}/${r.keyframe_id}`;
    try {
      const res = await fetch('/api/kis/similar', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({
          video_id: r.video_id,
          keyframe_id: String(r.keyframe_id),
          result_limit: Number(limit.value),
          mode: similarityMode,
        })
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      currentPayload = data;
      current = data.results || [];
      selected = current.length ? current[0] : null;
      activeModalities.clear();
      const label = `SIM ${r.video_id}/${r.keyframe_id}`;
      createOrUpdateSession(label, data);
      applyPayloadMeta(data, label);
      renderTabs(); renderModalityFilters(); render(); renderDetail();
      resultsEl.scrollTop = 0;
      closeImageViewer();
      toast(`Image similarity: ${current.length} results`);
    } catch (e) {
      toast(`Similarity failed: ${e.message || e}`, 'bad');
      statusEl.textContent = `ERROR: ${e.message || e}`;
    } finally {
      setBusy(false);
    }
  }

  function playVideo(r) {
    if (!r) return;
    $('kis-video-title').textContent = `${r.video_id} · KF ${r.keyframe_id}`;
    $('kis-video-time').textContent = r.timestamp_seconds == null ? '' : `target ${fmt(r.timestamp_seconds,2)} s`;
    const t = r.timestamp_seconds == null ? '' : `#t=${Math.max(0, Number(r.timestamp_seconds)-2).toFixed(2)}`;
    videoPlayer.src = `${r.video_url}${t}`;
    videoModal.classList.remove('hidden');
    videoPlayer.load();
  }

  function closeVideo() {
    videoPlayer.pause();
    videoPlayer.removeAttribute('src');
    videoPlayer.load();
    videoModal.classList.add('hidden');
  }

  function timingText(t={}) {
    const keys = [['translation_rewrite','VI→EN'],['siglip_search','SigLIP'],['object','OBJ'],['text_index','TEXT'],['pe_core','PE'],['neighbor_refine','NBR'],['total','TOTAL']];
    return keys.filter(([k]) => t[k] != null && Number(t[k]) > 0.0005).map(([k,label]) => `<span><b>${label}</b> ${fmt(t[k],2)}s</span>`).join('');
  }

  function renderRoute(data={}) {
    const route = (data.diagnostics || {}).query_route || data.query_route || {};
    const active = Object.entries(route).filter(([,v]) => !!v).map(([k]) => k);
    const aux = ((data.diagnostics || {}).active_auxiliary_branches || []);
    const constraints = ((data.diagnostics || {}).object_constraints || []).map((x) => x.label).filter(Boolean);
    const chips = [];
    active.forEach((name) => chips.push(`<span class="kis-route-chip route-${esc(name)}">${esc(name.toUpperCase())}</span>`));
    aux.forEach((name) => chips.push(`<span class="kis-route-chip aux">+${esc(modalityLabel(name))}</span>`));
    constraints.slice(0,4).forEach((name) => chips.push(`<span class="kis-route-chip object">${esc(name)}</span>`));
    if (!chips.length) chips.push('<span class="kis-route-chip muted">VIS</span>');
    routeChipsEl.innerHTML = chips.join('');
  }

  function renderModalityFilters() {
    const mods = new Set();
    current.forEach((r) => resultModalities(r).forEach((m) => mods.add(m)));
    if (mods.size <= 1 && mods.has('visual')) {
      modalityFiltersEl.innerHTML = '';
      activeModalities.clear();
      return;
    }
    [...activeModalities].forEach((m) => { if (!mods.has(m)) activeModalities.delete(m); });
    modalityFiltersEl.innerHTML = [...mods].map((m) => `<button class="kis-mod-filter${activeModalities.has(m) ? ' active' : ''}" data-mod="${esc(m)}">${esc(modalityLabel(m))}</button>`).join('');
    modalityFiltersEl.querySelectorAll('.kis-mod-filter').forEach((btn) => {
      btn.onclick = () => {
        const m = btn.dataset.mod;
        if (activeModalities.has(m)) activeModalities.delete(m); else activeModalities.add(m);
        renderModalityFilters();
        render();
      };
    });
  }

  function createOrUpdateSession(q, data) {
    const now = Date.now();
    let session = sessions.find((s) => s.id === activeSessionId);
    if (!session || session.data) {
      session = {id:`s${now}-${sessionCounter++}`, query:q, data, created:now};
      sessions.push(session);
      if (sessions.length > 8) sessions.shift();
      activeSessionId = session.id;
    } else {
      session.query = q; session.data = data; session.created = now;
    }
    renderTabs();
  }

  function newSession(focus=true) {
    const session = {id:`s${Date.now()}-${sessionCounter++}`, query:'', data:null, created:Date.now()};
    sessions.push(session);
    if (sessions.length > 8) sessions.shift();
    activeSessionId = session.id;
    current = []; currentPayload = {}; selected = null; activeModalities.clear();
    query.value = '';
    rewriteEl.innerHTML = '<b>Query</b> Ready.';
    timingEl.innerHTML = '';
    routeChipsEl.innerHTML = '';
    renderTabs(); renderModalityFilters(); render(); renderDetail(); updateQueryKind();
    if (focus) query.focus();
  }

  function renderTabs() {
    tabsEl.innerHTML = sessions.map((s, idx) => {
      const label = s.query ? (s.query.length > 34 ? s.query.slice(0,34)+'…' : s.query) : `Search ${idx+1}`;
      return `<button class="kis-search-tab${s.id === activeSessionId ? ' active' : ''}" data-id="${esc(s.id)}" title="${esc(s.query || label)}"><span>${esc(label)}</span><i data-close="1">×</i></button>`;
    }).join('');
    tabsEl.querySelectorAll('.kis-search-tab').forEach((tab) => {
      tab.onclick = (e) => {
        if (e.target.dataset.close) { e.stopPropagation(); closeSession(tab.dataset.id); return; }
        switchSession(tab.dataset.id);
      };
    });
  }

  function closeSession(id) {
    const idx = sessions.findIndex((s) => s.id === id);
    if (idx < 0) return;
    sessions.splice(idx,1);
    if (!sessions.length) { newSession(); return; }
    if (activeSessionId === id) switchSession(sessions[Math.max(0, idx-1)].id);
    else renderTabs();
  }

  function switchSession(id) {
    const s = sessions.find((x) => x.id === id);
    if (!s) return;
    activeSessionId = id;
    query.value = s.query || '';
    const data = s.data || {};
    currentPayload = data;
    current = data.results || [];
    selected = current.length ? current[0] : null;
    activeModalities.clear();
    applyPayloadMeta(data, s.query || '');
    renderTabs(); renderModalityFilters(); render(); renderDetail(); updateQueryKind();
  }

  function applyPayloadMeta(data, fallbackQuery) {
    const anchor = data.anchor_query || data.query || fallbackQuery;
    const visual = data.visual_query;
    rewriteEl.innerHTML = `<b>EN</b> ${esc(anchor || '—')}${visual && visual !== anchor ? `<span class="kis-rewrite-divider">→</span><b>VIS</b> ${esc(visual)}` : ''}`;
    timingEl.innerHTML = timingText(data.timing_seconds || {});
    renderRoute(data);
    const aux = ((data.diagnostics||{}).active_auxiliary_branches||[]).join(', ') || 'none';
    const profile = (data.config||{}).profile || '';
    const mode = data.mode || (data.diagnostics||{}).search_mode || modeEl.value;
    statusEl.textContent = `ready · ${String(mode).toUpperCase()}${profile ? ' · '+profile : ''} · aux ${aux}`;
  }

  async function doSearch() {
    const q = query.value.trim();
    if (!q) return;
    clearTimeout(pollTimer);
    const generation = ++searchGeneration;
    setBusy(true, 'queued');
    statusEl.textContent = 'queued…';
    const targetSessionId = activeSessionId;
    try {
      const res = await fetch('/api/kis/search', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({query:q, result_limit:Number(limit.value), mode:modeEl.value})
      });
      if (!res.ok) throw new Error(await res.text());
      const {job_id} = await res.json();
      const poll = async () => {
        const jr = await fetch(`/api/jobs/${job_id}`);
        if (!jr.ok) throw new Error(await jr.text());
        const job = await jr.json();
        loadingStageEl.textContent = job.stage || job.status;
        statusEl.textContent = job.stage || job.status;
        if (job.status === 'done') {
          // Ignore a response from an older superseded request. The server may
          // finish it, but it must never overwrite a newer operator search.
          if (generation !== searchGeneration) return;
          setBusy(false);
          const data = job.result || {};
          const existing = sessions.find((s) => s.id === targetSessionId);
          if (existing) {
            existing.query = q; existing.data = data; existing.created = Date.now();
          } else {
            sessions.push({id:targetSessionId, query:q, data, created:Date.now()});
            if (sessions.length > 8) sessions.shift();
          }
          // A completed background tab is updated in history only. Keep the
          // currently visible session/result grid untouched.
          if (activeSessionId === targetSessionId) {
            currentPayload = data;
            current = data.results || [];
            selected = current.length ? current[0] : null;
            activeModalities.clear();
            applyPayloadMeta(data, q);
            renderModalityFilters(); render(); renderDetail();
            resultsEl.scrollTop = 0;
            query.blur();
          }
          renderTabs(); health();
          return;
        }
        if (job.status === 'error') {
          if (generation !== searchGeneration) return;
          setBusy(false);
          throw new Error(job.error || 'KIS failed');
        }
        pollTimer = setTimeout(poll, 250);
      };
      await poll();
    } catch (e) {
      if (generation !== searchGeneration) return;
      setBusy(false);
      statusEl.textContent = `ERROR: ${e.message || e}`;
      toast(`Search failed: ${e.message || e}`, 'bad');
    }
  }

  let exportInFlight = false;

  async function exportTop100() {
    const q = query.value.trim();
    if (!q) return toast('Nhập query trước khi export', 'bad');
    const btn = ensureExportControl();
    if (!btn) return toast('Không tìm thấy vị trí đặt nút Export', 'bad');
    if (exportInFlight) return;
    exportInFlight = true;
    btn.disabled = true;
    btn.textContent = 'Exporting…';
    if (exportStateEl) exportStateEl.textContent = 'running Top 100…';
    try {
      const res = await fetch('/api/kis/export-top100', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({query:q, mode:modeEl.value})
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || JSON.stringify(data) || `HTTP ${res.status}`);
      const where = data.relative_path || data.filename || 'answer/';
      toast(`Saved ${data.count} answers → ${where}`);
      statusEl.textContent = `exported ${data.count} · ${where}`;
      if (exportStateEl) { exportStateEl.textContent = `${data.count} → ${where}`; exportStateEl.title = data.path || where; }
    } catch (e) {
      toast(`Export failed: ${e.message || e}`, 'bad');
      statusEl.textContent = `EXPORT ERROR: ${e.message || e}`;
      if (exportStateEl) { exportStateEl.textContent = 'EXPORT ERROR'; exportStateEl.title = String(e.message || e); }
    } finally {
      exportInFlight = false;
      btn.disabled = false;
      btn.innerHTML = 'Export Top 100 <kbd>Alt+E</kbd>';
    }
  }

  function navigate(delta) {
    const rows = filteredResults();
    if (!rows.length) return;
    let idx = selected ? rows.findIndex((r) => resultKey(r) === resultKey(selected)) : -1;
    idx = Math.max(0, Math.min(rows.length-1, idx + delta));
    selectResult(rows[idx]);
    const card = resultsEl.querySelector(`[data-key="${CSS.escape(resultKey(rows[idx]))}"]`);
    card?.scrollIntoView({block:'nearest', inline:'nearest'});
  }

  function setDensity(next) {
    density = Math.max(3, Math.min(9, next));
    document.documentElement.dataset.kisExportBuild = KIS_EXPORT_BUILD;
  $('kis-density-label').textContent = `${density} cols`;
    render();
  }

  function activatePane(name) {
    document.querySelectorAll('.kis-inspector-tab').forEach((b) => b.classList.toggle('active', b.dataset.pane === name));
    document.querySelectorAll('.kis-inspector-pane').forEach((p) => p.classList.remove('active'));
    $(`kis-pane-${name}`).classList.add('active');
  }

  $('kis-new-tab').onclick = () => newSession();
  $('kis-help').onclick = () => helpModal.classList.remove('hidden');
  $('kis-help-close').onclick = () => helpModal.classList.add('hidden');
  $('kis-video-close').onclick = closeVideo;
  $('kis-density-less').onclick = () => setDensity(density-1);
  $('kis-density-more').onclick = () => setDensity(density+1);
  $('kis-scroll-top').onclick = () => { resultsEl.scrollTop = 0; if (filteredResults()[0]) selectResult(filteredResults()[0]); };
  $('kis-copy-shortlist').onclick = async () => {
    const rows = [...pinned.values()].filter((r) => r.frame_mapping_valid && r.frame_id != null);
    if (!rows.length) return toast('Shortlist is empty', 'bad');
    const text = rows.map((r) => `${r.video_id},${r.frame_id}`).join('\n');
    await navigator.clipboard.writeText(text);
    toast(`Copied ${rows.length} candidates`);
  };
  $('kis-clear-shortlist').onclick = () => { pinned.clear(); pinCountEl.textContent = '0'; render(); renderDetail(); renderShortlist(); };
  document.querySelectorAll('.kis-inspector-tab').forEach((b) => b.onclick = () => activatePane(b.dataset.pane));
  uniqueVideoEl.onchange = render;
  mappedOnlyEl.onchange = render;
  searchBtn.onclick = doSearch;
  exportTop100Btn = ensureExportControl();
  if (exportTop100Btn) exportTop100Btn.onclick = exportTop100;
  clearBtn.onclick = () => { query.value=''; updateQueryKind(); query.focus(); };
  query.addEventListener('input', updateQueryKind);
  query.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); doSearch(); } });
  videoModal.addEventListener('click', (e) => { if (e.target === videoModal) closeVideo(); });
  helpModal.addEventListener('click', (e) => { if (e.target === helpModal) helpModal.classList.add('hidden'); });
  imageModal.addEventListener('click', (e) => { if (e.target === imageModal) closeImageViewer(); });
  $('kis-image-close').onclick = closeImageViewer;
  $('kis-image-prev').onclick = () => stepImageViewer(-1);
  $('kis-image-next').onclick = () => stepImageViewer(1);
  $('kis-image-minus').onclick = () => { viewerScale = Math.max(.2, viewerScale / 1.25); applyViewerTransform(); };
  $('kis-image-plus').onclick = () => { viewerScale = Math.min(8, viewerScale * 1.25); applyViewerTransform(); };
  $('kis-image-reset').onclick = resetViewerTransform;
  $('kis-image-similar').onclick = () => searchSimilar(viewerResult);
  imageStage.addEventListener('wheel', (e) => {
    if (imageModal.classList.contains('hidden')) return;
    e.preventDefault();
    const old = viewerScale;
    viewerScale = Math.max(.2, Math.min(8, viewerScale * (e.deltaY < 0 ? 1.14 : .88)));
    const rect = imageStage.getBoundingClientRect();
    const px = e.clientX - rect.left - rect.width/2;
    const py = e.clientY - rect.top - rect.height/2;
    const ratio = viewerScale / old;
    viewerX = px - (px - viewerX) * ratio;
    viewerY = py - (py - viewerY) * ratio;
    applyViewerTransform();
  }, {passive:false});
  imageStage.addEventListener('pointerdown', (e) => {
    if (viewerScale <= 1) return;
    viewerDragging = true;
    viewerDragStart = {x:e.clientX, y:e.clientY, ox:viewerX, oy:viewerY};
    imageStage.setPointerCapture?.(e.pointerId);
    imageStage.classList.add('dragging');
  });
  imageStage.addEventListener('pointermove', (e) => {
    if (!viewerDragging || !viewerDragStart) return;
    viewerX = viewerDragStart.ox + (e.clientX - viewerDragStart.x);
    viewerY = viewerDragStart.oy + (e.clientY - viewerDragStart.y);
    applyViewerTransform();
  });
  const stopDrag = () => { viewerDragging=false; viewerDragStart=null; imageStage.classList.remove('dragging'); };
  imageStage.addEventListener('pointerup', stopDrag);
  imageStage.addEventListener('pointercancel', stopDrag);

  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.key.toLowerCase() === 'l') { e.preventDefault(); newSession(); return; }
    if (e.altKey && e.key.toLowerCase() === 'e') { e.preventDefault(); exportTop100(); return; }
    if (e.key === '?' && !isTyping()) { helpModal.classList.remove('hidden'); return; }
    if (e.key === 'Escape') {
      if (!imageModal.classList.contains('hidden')) return closeImageViewer();
      if (!videoModal.classList.contains('hidden')) return closeVideo();
      if (!helpModal.classList.contains('hidden')) return helpModal.classList.add('hidden');
      query.focus(); return;
    }
    if (!imageModal.classList.contains('hidden')) {
      if (e.key === 'ArrowLeft') { e.preventDefault(); stepImageViewer(-1); return; }
      if (e.key === 'ArrowRight') { e.preventDefault(); stepImageViewer(1); return; }
      if (e.key === '+' || e.key === '=') { e.preventDefault(); viewerScale=Math.min(8,viewerScale*1.25); applyViewerTransform(); return; }
      if (e.key === '-') { e.preventDefault(); viewerScale=Math.max(.2,viewerScale/1.25); applyViewerTransform(); return; }
      if (e.key === 's' || e.key === 'S') { e.preventDefault(); searchSimilar(viewerResult); return; }
    }
    if (isTyping()) {
      if (e.key === 'Escape') query.blur();
      return;
    }
    if (e.key === '/') { e.preventDefault(); query.focus(); return; }
    if (e.key === 'j' || e.key === 'J' || e.key === 'ArrowDown' || e.key === 'ArrowRight') { e.preventDefault(); navigate(1); return; }
    if (e.key === 'k' || e.key === 'K' || e.key === 'ArrowUp' || e.key === 'ArrowLeft') { e.preventDefault(); navigate(-1); return; }
    if (e.key === 'c' || e.key === 'C') { copyResult(selected); return; }
    if (e.key === 'e' || e.key === 'E') { e.preventDefault(); exportTop100(); return; }
    if (e.key === 'p' || e.key === 'P') { togglePin(selected); return; }
    if (e.key === 'v' || e.key === 'V') { playVideo(selected); return; }
    if (e.key === 's' || e.key === 'S') { searchSimilar(selected); return; }
    if (e.key === 'u' || e.key === 'U') { uniqueVideoEl.checked = !uniqueVideoEl.checked; render(); toast(`1/video ${uniqueVideoEl.checked ? 'ON' : 'OFF'}`); return; }
    if (e.key === '[') { setDensity(density-1); return; }
    if (e.key === ']') { setDensity(density+1); return; }
  });

  document.documentElement.dataset.kisExportBuild = KIS_EXPORT_BUILD;
  $('kis-density-label').textContent = `${density} cols`;
  renderShortlist();
  newSession(false);
  updateQueryKind();
  health();
})();
