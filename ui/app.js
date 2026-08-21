(() => {
  const UI_BUILD = 'aic2026-gpt56-explicit-events-v10-20260820';
  const state = {
    query: '',
    include: '',
    exclude: '',
    resultLimit: 30,
    mode: localStorage.getItem('aic_trake_mode') || 'fast',
    result: null,
    selectedIndex: 0,
    selectedFrames: {},
    neighbors: {},
    queue: [],
    history: loadJson('aic_trake_history', []),
    view: localStorage.getItem('aic_trake_view') || 'sequence',
    busy: false,
    jobId: null,
    health: null,
    historyOpen: false,
    viewer: null,
    viewerScale: 1,
    viewerX: 0,
    viewerY: 0,
    viewerDragging: false,
    viewerDragStart: null,
  };

  const app = document.getElementById('app');

  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[c]));
  }
  function loadJson(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key) || '') || fallback; } catch { return fallback; }
  }
  function saveHistory() {
    localStorage.setItem('aic_trake_history', JSON.stringify(state.history.slice(0,50)));
  }
  function fmt(v, d=3) {
    const n = Number(v); return Number.isFinite(n) ? n.toFixed(d) : '-';
  }
  function currentResults() {
    const list = state.result?.results || [];
    const inc = state.include.split(',').map(x=>x.trim()).filter(Boolean);
    const exc = state.exclude.split(',').map(x=>x.trim()).filter(Boolean);
    return list.filter(r => (!inc.length || inc.includes(r.video_id)) && !exc.includes(r.video_id));
  }
  function selected() {
    const list = currentResults();
    if (!list.length) return null;
    state.selectedIndex = Math.max(0, Math.min(state.selectedIndex, list.length - 1));
    return list[state.selectedIndex];
  }
  function frameState(videoId, eventId, fallback) {
    const key = `${videoId}:${eventId}`;
    if (!state.selectedFrames[key]) state.selectedFrames[key] = {...fallback};
    return state.selectedFrames[key];
  }
  function submissionCode(item) {
    if (!item) return '';
    const frames = item.sequence.map(f => {
      const current = frameState(item.video_id, f.event_id, f);
      const value = current.frame_id;
      return value == null || String(value).trim() === '' ? null : String(value).trim();
    });
    // Official TRAKE submissions require ORIGINAL frame_id values. A keyframe
    // ordinal is a different identifier and must never be silently submitted
    // as a fallback. Surface the mapping problem instead of emitting a wrong
    // answer that merely looks syntactically valid.
    if (frames.some(value => value == null)) return 'INVALID: missing original frame_id mapping';
    return [item.video_id, ...frames].join(', ');
  }

  async function api(path, options={}) {
    const res = await fetch(path, options);
    if (!res.ok) {
      let msg = `${res.status} ${res.statusText}`;
      try { const data = await res.json(); msg = data.detail || msg; } catch {}
      throw new Error(msg);
    }
    return res.json();
  }

  async function refreshHealth() {
    try { state.health = await api('/api/health'); } catch (e) { state.health = {ok:false, engine_error:String(e)}; }
    render();
  }

  async function runSearch() {
    const input = document.getElementById('queryInput');
    const query = (input?.value || state.query).trim();
    if (!query || state.busy) return;
    state.query = query;
    state.busy = true;
    state.result = null;
    state.selectedIndex = 0;
    state.selectedFrames = {};
    render();
    try {
      const start = await api('/api/search', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({query, result_limit:Number(state.resultLimit) || 30, mode:state.mode})
      });
      state.jobId = start.job_id;
      while (true) {
        await new Promise(r => setTimeout(r, 550));
        const job = await api(`/api/jobs/${state.jobId}`);
        if (job.status === 'done') {
          state.result = job.result;
          state.busy = false;
          state.history.unshift({query, at:Date.now(), top:job.result?.results?.[0]?.video_id || '-'});
          saveHistory();
          render();
          return;
        }
        if (job.status === 'error') throw new Error(job.error || 'TRAKE search failed');
      }
    } catch (e) {
      state.busy = false;
      render();
      alert(`Search failed: ${e.message || e}`);
    }
  }

  function resetSearch() {
    state.query=''; state.result=null; state.selectedIndex=0; state.selectedFrames={}; state.neighbors={};
    render(); setTimeout(()=>document.getElementById('queryInput')?.focus(),0);
  }

  function selectIndex(i) {
    const list=currentResults();
    if (!list.length) return;
    state.selectedIndex=Math.max(0,Math.min(i,list.length-1)); render();
  }

  function setView(view) {
    state.view=view; localStorage.setItem('aic_trake_view',view); render();
  }

  async function loadNeighbors(item, frame) {
    const key=`${item.video_id}:${frame.event_id}`;
    try {
      const data=await api(`/api/neighbors/${encodeURIComponent(item.video_id)}/${encodeURIComponent(frameState(item.video_id, frame.event_id, frame).keyframe_id)}?radius=7`);
      state.neighbors[key]=data.frames || [];
      render();
    } catch {
      state.neighbors[key]=[];
    }
  }

  async function stepNeighbor(item, frame, delta) {
    const key=`${item.video_id}:${frame.event_id}`;
    if (!state.neighbors[key]) await loadNeighbors(item,frame);
    const list=state.neighbors[key] || [];
    if (!list.length) return;
    const cur=frameState(item.video_id, frame.event_id, frame);
    let idx=list.findIndex(x=>String(x.keyframe_id)===String(cur.keyframe_id));
    if(idx<0) idx=Math.floor(list.length/2);
    idx=Math.max(0,Math.min(idx+delta,list.length-1));
    state.selectedFrames[key]={...cur,...list[idx]}; render();
  }

  function setFrameInput(item,eventId,value) {
    const base=item.sequence.find(x=>x.event_id===eventId)||{};
    const cur=frameState(item.video_id,eventId,base);
    cur.frame_id=value; state.selectedFrames[`${item.video_id}:${eventId}`]=cur;
  }

  function canonicalKeyframeUrl(videoId, keyframeId, fallback='') {
    const vid=String(videoId??'').trim();
    const kid=String(keyframeId??'').trim();
    if(!vid||!kid) return fallback||'';
    // Production semantic peaks should always resolve by their canonical IDs.
    // Demo URLs are SVG endpoints, so preserve the explicit demo URL there.
    if(String(fallback||'').includes('/api/demo/keyframe/')) return String(fallback);
    return `/api/keyframe/${encodeURIComponent(vid)}/${encodeURIComponent(kid)}`;
  }

  function resolveSemanticAlternative(item,eventId,altIndex,keyframeId) {
    if(!item) return null;
    const base=item.sequence?.find(x=>String(x.event_id)===String(eventId));
    if(!base) return null;
    const list=Array.isArray(base.alternatives)?base.alternatives:[];
    const idx=Number.parseInt(String(altIndex),10);
    if(!Number.isInteger(idx)||idx<0||idx>=list.length) return null;
    const alt=list[idx];
    // Index + keyframe ID must agree. Never silently fall through to the old
    // selected frame, because that was the source of the misleading viewer.
    if(String(alt?.keyframe_id)!==String(keyframeId)) return null;
    return {base,alt,index:idx};
  }

  function syncAlternativeDom(item,eventId,cur) {
    // Single-click selection is a DOM-only update. Keeping the semantic strip
    // mounted guarantees click #2 of a double-click still targets the same
    // button. All visible fields are synchronized from ONE cur object.
    document.querySelectorAll('[data-open-inspect]').forEach(img=>{
      if(img.dataset.openInspect===String(eventId)) {
        img.src=cur.image_url||img.src;
        img.dataset.selectedKf=String(cur.keyframe_id??'');
      }
    });
    document.querySelectorAll('[data-event-meta]').forEach(el=>{
      if(el.dataset.eventMeta===String(eventId)) el.textContent=`KF ${cur.keyframe_id ?? '-'} · score ${fmt(cur.semantic_score,3)}`;
    });
    document.querySelectorAll('[data-frame-input]').forEach(el=>{
      if(el.dataset.frameInput===String(eventId)) el.value=cur.frame_id ?? '';
    });
    document.querySelectorAll('[data-alt-event]').forEach(el=>{
      if(el.dataset.altEvent!==String(eventId)) return;
      const active=String(el.dataset.altKf)===String(cur.keyframe_id);
      el.classList.toggle('active',active);
      el.setAttribute('aria-pressed',active?'true':'false');
      const status=el.querySelector('[data-alt-status]');
      if(status) status.textContent=active?'✓ SELECTED':'';
    });
    document.querySelectorAll('[data-card-video][data-card-event]').forEach(img=>{
      if(img.dataset.cardVideo===String(item.video_id) && img.dataset.cardEvent===String(eventId)) {
        img.src=cur.image_url||img.src;
        img.dataset.selectedKf=String(cur.keyframe_id??'');
        const holder=img.closest('.frame');
        const label=holder?.querySelector('.frame-kf');
        if(label) label.textContent=`KF ${cur.keyframe_id ?? '-'}`;
      }
    });
    const code=document.getElementById('submissionCodeBox');
    if(code) code.textContent=submissionCode(item);
    document.querySelectorAll('[data-selected-peak-for]').forEach(flash=>{
      if(flash.dataset.selectedPeakFor===String(eventId)) flash.textContent=`Selected KF ${cur.keyframe_id ?? '-'}${cur.frame_id!=null?` · submit frame ${cur.frame_id}`:''}`;
    });
  }

  function selectSemanticAlternative(item,eventId,altIndex,keyframeId,{syncDom=true}={}) {
    const resolved=resolveSemanticAlternative(item,eventId,altIndex,keyframeId);
    if(!resolved) return null;
    const {base,alt,index}=resolved;
    const exactImageUrl=canonicalKeyframeUrl(item.video_id,alt.keyframe_id,alt.image_url||base.image_url||'');
    const cur={...base,...alt,event_id:eventId,image_url:exactImageUrl,_alt_index:index};
    state.selectedFrames[`${item.video_id}:${eventId}`]=cur;
    if(syncDom) syncAlternativeDom(item,eventId,cur);
    return cur;
  }

  function openSemanticAlternative(item,eventId,altIndex,keyframeId) {
    const cur=selectSemanticAlternative(item,eventId,altIndex,keyframeId,{syncDom:false});
    if(!cur) return;
    // Build the viewer DIRECTLY from the clicked alternative. Do not resolve
    // through the generic event viewer here, so an older/current frame can
    // never leak into the modal.
    state.viewer={...cur,video_id:item.video_id,event_id:eventId,image_url:cur.image_url};
    state.viewerScale=1;state.viewerX=0;state.viewerY=0;
    render();
  }

  function queueCurrent() {
    const item=selected(); if(!item) return;
    const code=submissionCode(item);
    if(!code || code.startsWith('INVALID:')) return;
    if(state.queue.some(x=>x.code===code)) return;
    state.queue.push({code,video_id:item.video_id,row:structuredSubmission(item)}); render();
  }
  function removeQueue(i){state.queue.splice(i,1);render();}
  async function copyText(text){try{await navigator.clipboard.writeText(text);}catch{const ta=document.createElement('textarea');ta.value=text;document.body.appendChild(ta);ta.select();document.execCommand('copy');ta.remove();}}
  function copyQueue(){copyText(state.queue.map(x=>x.code).join('\n'));}
  function structuredSubmission(item=selected()){
    if(!item)return null;
    const frameIds=item.sequence.map(f=>{const cur=frameState(item.video_id,f.event_id,f);const v=cur.frame_id;return v==null||String(v).trim()===''?null:Number(v);});
    if(frameIds.some(v=>!Number.isInteger(v)||v<0))return null;
    return {video_id:item.video_id,frame_ids:frameIds};
  }
  function exactExportSnapshot(){
    const items=currentResults();
    const visible_rows=[];
    const invalid=[];
    items.forEach((item,index)=>{
      const row=structuredSubmission(item);
      if(row) visible_rows.push(row);
      else invalid.push({rank:index+1,video_id:item.video_id});
    });
    return {
      job_id: state.jobId,
      query: state.query,
      mode: state.mode,
      visible_rows,
      visible_video_ids: items.map(x=>x.video_id),
      invalid,
    };
  }
  window.__AIC_TRAKE_EXPORT_SNAPSHOT__=exactExportSnapshot;
  async function exportAnswers(){
    if(window.__AIC_TASK_EXPORT_LIVE__?.exportNow){
      return window.__AIC_TASK_EXPORT_LIVE__.exportNow();
    }
    let rows=state.queue.map(x=>x.row).filter(Boolean);
    if(!rows.length){const row=structuredSubmission();if(row)rows=[row];}
    if(!rows.length){alert('Queue or select a TRAKE answer with valid original frame_id values first.');return;}
    const btn=document.getElementById('exportAnswerBtn');if(btn){btn.disabled=true;btn.textContent='Exporting…';}
    try{
      const saved=localStorage.getItem('aic2026.query_id')||''; const rawId=window.prompt('Query ID (examples: p1-18 or 18)',saved); if(rawId===null)return; let queryId=String(rawId).trim().replace(/^query-/i,'').replace(/-trake(?:\.csv|\.txt)?$/i,''); const qm=queryId.match(/(?:^|[-_])(\d+)$/); const queryNo=qm?Number(qm[1]):NaN; if(!qm||!Number.isInteger(queryNo)||queryNo<1||queryNo>9999||!/^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$/.test(queryId))throw new Error('Invalid query ID'); localStorage.setItem('aic2026.query_id',queryId);
      const data=await api('/api/submission/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({task:'trake',rows,query_no:queryNo,query_id:queryId})});
      state.exportStatus=`Exported ${data.count} → ${data.relative_path}`;
    }catch(e){state.exportStatus=`Export failed: ${e.message||e}`;}
    finally{render();}
  }

  function renderEvents() {
    const events=state.result?.events||[];
    if(!events.length) return `<span class="shortcut">Search a TRAKE query to show E1 → En.</span>`;
    return events.map((e,i)=>`${i?'<span class="arrow">→</span>':''}<div class="event-chip" title="${esc(e.anchor)}"><b>${esc(e.event_id)}</b><span>${esc(e.anchor)}</span></div>`).join('');
  }

  function card(item,index) {
    const eventCount=Math.max(1,item.sequence.length);
    const cls=`result-card ${index===state.selectedIndex?'selected':''} ${state.view==='frames'?'frame-grid-card':''}`;
    const frames=item.sequence.map(f=>{const cur=frameState(item.video_id,f.event_id,f);return `<div class="frame"><img loading="lazy" src="${esc(cur.image_url||f.image_url)}" data-open-result="${index}" data-open-event="${esc(f.event_id)}" data-card-video="${esc(item.video_id)}" data-card-event="${esc(f.event_id)}" title="Double-click for full image" onerror="this.style.opacity='.15'"/><span class="frame-label">${esc(f.event_id)}</span><span class="frame-kf">KF ${esc(cur.keyframe_id||f.keyframe_id)}</span></div>`;}).join('');
    const vlm=item.vlm_score==null?'-':Number(item.vlm_score).toFixed(0);
    return `<article class="${cls}" data-select="${index}">
      <div class="card-head"><span class="rank">#${item.rank}</span><span class="video-id">${esc(item.video_id)}</span><span class="score">DANTE ${fmt(item.dante_score,3)} · VLM ${vlm}</span></div>
      <div class="sequence" style="--events:${eventCount}">${frames}</div>
      <div class="card-foot"><span class="metric good">${esc(item.coverage ?? '?')}/${eventCount} events</span><span class="metric">cand #${esc(item.candidate_rank ?? '-')}</span><div class="card-actions"><button class="icon-btn" title="Inspect" data-inspect="${index}">⌕</button><button class="icon-btn" title="Queue answer" data-queue="${index}">＋</button><button class="icon-btn" title="Copy video ID" data-copyvid="${esc(item.video_id)}">⧉</button></div></div>
    </article>`;
  }

  function inspectorHtml(item) {
    if(!item) return `<div class="empty"><b>No candidate selected</b>Run a query, then inspect the ranked sequence.</div>`;
    const code=submissionCode(item);
    const rows=item.sequence.map(f=>{
      const cur=frameState(item.video_id,f.event_id,f);
      const alternatives=(f.alternatives||[]).map((alt,ai)=>{
        const active=String(cur.keyframe_id||f.keyframe_id)===String(alt.keyframe_id);
        return `<button type="button" class="trake-alt ${active?'active':''}" data-semantic-peak="1" data-alt-event="${esc(f.event_id)}" data-alt-kf="${esc(alt.keyframe_id)}" data-alt-index="${ai}" aria-pressed="${active?'true':'false'}" title="Single-click: select this exact semantic keyframe · Double-click: open this exact image"><img loading="lazy" draggable="false" src="${esc(alt.image_url)}" alt="${esc(f.event_id)} semantic peak KF ${esc(alt.keyframe_id)}" onerror="this.style.opacity='.15'"/><span>${ai===0?'DANTE':'ALT'} · KF ${esc(alt.keyframe_id)}</span><b class="trake-alt-status" data-alt-status>${active?'✓ SELECTED':''}</b></button>`;
      }).join('');
      return `<div class="event-row"><div class="event-thumb"><img src="${esc(cur.image_url||f.image_url)}" data-open-inspect="${esc(f.event_id)}" title="Double-click for full image" onerror="this.style.opacity='.15'"/><span class="frame-label">${esc(f.event_id)}</span></div><div class="event-info"><div class="event-title">${esc(f.event_id)} <span data-event-meta="${esc(f.event_id)}">KF ${esc(cur.keyframe_id||f.keyframe_id)} · score ${fmt(cur.semantic_score??f.semantic_score,3)}</span></div><div class="frame-input-row"><button class="icon-btn" data-step="-1" data-event="${esc(f.event_id)}">‹</button><input value="${esc(cur.frame_id??'')}" data-frame-input="${esc(f.event_id)}" title="Submission frame_id"/><button class="icon-btn" data-step="1" data-event="${esc(f.event_id)}">›</button></div>${alternatives?`<div class="trake-alt-label">semantic peaks · SINGLE CLICK = SELECT · DOUBLE CLICK = OPEN</div><div class="trake-alt-selection" data-selected-peak-for="${esc(f.event_id)}">Selected KF ${esc(cur.keyframe_id||f.keyframe_id)}${(cur.frame_id??f.frame_id)!=null?` · submit frame ${esc(cur.frame_id??f.frame_id)}`:''}</div><div class="trake-alt-strip">${alternatives}</div>`:''}</div></div>`;
    }).join('');
    const reason=item.vlm_reason?`<div class="vlm-note"><b>VLM:</b> ${esc(item.vlm_reason)}</div>`:'';
    const timing=Object.entries(state.result?.timing_seconds||{}).filter(([k])=>['core_total','vlm_rerank','total_end_to_end','decomposition'].includes(k)).map(([k,v])=>`<span class="metric">${esc(k)} ${fmt(v,1)}s</span>`).join('');
    return `<div class="inspect-head"><strong>${esc(item.video_id)}</strong><span class="metric">DANTE ${fmt(item.dante_score,4)}</span><span class="rank">#${item.rank}</span></div>
      <div class="video-box"><video controls preload="metadata" src="${esc(item.video_url)}" onerror="this.outerHTML='<div class=&quot;video-fallback&quot;>Video unavailable at data/videos. Keyframes remain usable.</div>'"></video></div>
      <div class="event-editor">${rows}</div>${reason}<div class="submission-box" id="submissionCodeBox">${esc(code)}</div><div class="submit-actions"><button class="btn teal small" id="copyAnswer">Copy answer</button><button class="btn primary small" id="queueAnswer">Queue answer</button></div><div class="timing">${timing}</div>`;
  }

  function queueHtml() {
    const exportReady=state.queue.length || structuredSubmission();
    return `<div class="queue"><div class="queue-head">Selected answers <span class="count" style="margin-left:6px">${state.queue.length}</span><span class="panel-spacer"></span><button class="btn teal small" id="exportAnswerBtn" ${exportReady?'':'disabled'}>Export answers <kbd>Alt+E</kbd></button><button class="btn secondary small" id="copyQueue" ${state.queue.length?'':'disabled'}>Copy all</button></div>${state.exportStatus?`<div class="submission-export-status">${esc(state.exportStatus)}</div>`:''}<div class="queue-items">${state.queue.length?state.queue.map((x,i)=>`<div class="queue-item"><span class="queue-index">${i+1}</span><span class="queue-code" title="${esc(x.code)}">${esc(x.code)}</span><button class="icon-btn" data-remove-queue="${i}">×</button></div>`).join(''):'<div class="empty" style="padding:18px">Queue Top-k submissions here.</div>'}</div></div>`;
  }

  function historyHtml(){return `<aside class="history-drawer ${state.historyOpen?'open':''}"><div class="drawer-head">Search history<span class="panel-spacer"></span><button class="icon-btn" id="closeHistory">×</button></div><div class="history-list">${state.history.length?state.history.map((h,i)=>`<div class="history-row" data-history="${i}">${esc(h.query)}<time>${new Date(h.at).toLocaleString()} · top ${esc(h.top)}</time></div>`).join(''):'<div class="empty">No searches yet.</div>'}</div></aside>`}

  function imageViewerHtml() {
    const v=state.viewer;
    if(!v) return '';
    const meta=[v.event_id, `KF ${v.keyframe_id}`];
    if(v.frame_id!=null) meta.push(`frame ${v.frame_id}`);
    if(v.timestamp_seconds!=null) meta.push(`${fmt(v.timestamp_seconds,3)}s`);
    return `<div id="trakeImageModal" class="kis-modal kis-image-modal" role="dialog" aria-modal="true">
      <div class="kis-image-viewer-card">
        <div class="kis-modal-head kis-image-viewer-head"><strong>${esc(v.video_id)} · ${esc(v.event_id||'frame')}</strong><span class="shortcut">${esc(meta.join(' · '))}</span><div class="kis-image-tools"><button id="trakeImagePrev" class="kis-icon-action">‹</button><button id="trakeImageNext" class="kis-icon-action">›</button><button id="trakeImageMinus" class="kis-icon-action">−</button><button id="trakeImageReset" class="kis-icon-action">${Math.round(state.viewerScale*100)}%</button><button id="trakeImagePlus" class="kis-icon-action">＋</button><button id="trakeImageClose" class="kis-icon-action">×</button></div></div>
        <div id="trakeImageStage" class="kis-image-stage"><img id="trakeImageFull" draggable="false" src="${esc(v.image_url)}" alt="Full keyframe" /></div>
        <div class="kis-image-footer"><span>Double-click frame → full image · wheel zoom · drag pan · ←/→ event frame · Esc close</span></div>
      </div></div>`;
  }

  function openViewer(item, frame) {
    if(!item||!frame) return;
    const cur=frameState(item.video_id,frame.event_id,frame);
    state.viewer={...frame,...cur,video_id:item.video_id,event_id:frame.event_id,image_url:cur.image_url||frame.image_url};
    state.viewerScale=1;state.viewerX=0;state.viewerY=0;
    render();
  }
  function closeViewer(){state.viewer=null;render();}
  function viewerSequence(){const item=selected();return item?.sequence||[];}
  function stepViewer(delta){
    const item=selected(); if(!item||!state.viewer)return;
    const seq=viewerSequence(); let i=seq.findIndex(f=>f.event_id===state.viewer.event_id); if(i<0)i=0;
    i=Math.max(0,Math.min(seq.length-1,i+delta)); openViewer(item,seq[i]);
  }
  function applyViewerTransform(){
    const img=document.getElementById('trakeImageFull'); if(!img)return;
    img.style.transform=`translate(${state.viewerX}px, ${state.viewerY}px) scale(${state.viewerScale})`;
    const reset=document.getElementById('trakeImageReset');if(reset)reset.textContent=`${Math.round(state.viewerScale*100)}%`;
  }

  function render() {
    const health=state.health||{};
    const results=currentResults();
    const item=selected();
    const engineClass=health.ok?(health.engine_error?'bad':'ok'):'bad';
    const engineText=health.demo?'DEMO':health.engine_loaded?'ENGINE READY':health.engine_loading?'LOADING ENGINE':health.engine_error?'ENGINE ERROR':'SERVER READY';
    app.innerHTML=`<div class="app-shell">
      <div class="topbar"><div class="brand">AIC2026 <small>TRAKE Workstation</small></div><span class="engine"><span class="dot ${engineClass}"></span>${esc(engineText)}</span><span class="shortcut">/ query · J/K result · [/] event frame · Q queue · ${UI_BUILD}</span><div class="mode-tabs"><a class="mode-tab" href="/kis" style="text-decoration:none">KIS</a><a class="mode-tab" href="/qa" style="text-decoration:none">Q&amp;A</a><button class="mode-tab active">TRAKE</button></div></div>
      <section class="control-panel"><div class="control-grid">
        <div class="field query-field"><label>QUERY</label><input id="queryInput" class="query-input" value="${esc(state.query)}" placeholder="Describe the ordered multi-event sequence…"/></div>
        <div class="field"><label>RESULTS</label><select id="resultLimit"><option ${state.resultLimit==20?'selected':''}>20</option><option ${state.resultLimit==30?'selected':''}>30</option><option ${state.resultLimit==50?'selected':''}>50</option><option ${state.resultLimit==100?'selected':''}>100</option></select></div>
        <div class="field"><label>MODE</label><select id="trakeMode"><option value="fast" ${state.mode==='fast'?'selected':''}>FAST · no VLM</option><option value="deep" ${state.mode==='deep'?'selected':''}>DEEP · VLM verify</option></select></div>
        <div class="field"><label>INCLUDE VIDEO IDs</label><input id="includeInput" value="${esc(state.include)}" placeholder="L21_V005, …"/></div>
        <div class="field"><label>EXCLUDE VIDEO IDs</label><input id="excludeInput" value="${esc(state.exclude)}" placeholder="L29_V002, …"/></div>
        <div class="action-stack"><button class="btn primary" id="searchBtn" ${state.busy?'disabled':''}>${state.busy?'Searching…':'Search'}</button><button class="btn secondary" id="historyBtn">History</button><button class="btn teal" id="copyTopBtn" ${item?'':'disabled'}>Copy Top</button><button class="btn red" id="resetBtn">Reset</button></div>
      </div><div class="query-meta">${renderEvents()}<span class="status-line">${state.result?`${results.length} videos · ${String(state.result.mode||state.mode).toUpperCase()} · ${esc(state.result.context||'')}`:state.busy?`TRAKE ${state.mode.toUpperCase()} running…`:'Dense retrieval + temporal alignment'}</span></div></section>
      <main class="workspace"><section class="results-panel ${state.busy?'busy':''}" style="position:relative"><div class="panel-head"><span class="panel-title">Ranked video sequences</span><span class="count">${results.length}</span><span class="panel-spacer"></span><button class="view-toggle ${state.view==='sequence'?'active':''}" data-view="sequence">Sequence</button><button class="view-toggle ${state.view==='frames'?'active':''}" data-view="frames">Dense grid</button></div><div class="results-scroll"><div class="result-grid ${state.view==='frames'?'frames':''}">${results.length?results.map(card).join(''):`<div class="empty"><b>${state.busy?'Searching TRAKE…':'No results yet'}</b>${state.busy?'The backend stays responsive while the GPU/API pipeline runs.':'Enter a multi-event query above.'}</div>`}</div></div><div class="loading-overlay"><div class="loader">TRAKE is searching…</div></div></section>
      <aside class="inspector"><div class="panel-head"><span class="panel-title">Selected video / semantic frames</span><span class="panel-spacer"></span><span class="shortcut">edit before submit</span></div><div class="inspector-scroll">${inspectorHtml(item)}${queueHtml()}</div></aside></main>${historyHtml()}${imageViewerHtml()}</div>`;
    bind();
  }

  function bind() {
    const q=document.getElementById('queryInput');
    q?.addEventListener('input',e=>state.query=e.target.value);
    q?.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();runSearch();}});
    document.getElementById('resultLimit')?.addEventListener('change',e=>state.resultLimit=Number(e.target.value));
    document.getElementById('trakeMode')?.addEventListener('change',e=>{state.mode=e.target.value;localStorage.setItem('aic_trake_mode',state.mode);});
    document.getElementById('includeInput')?.addEventListener('input',e=>{state.include=e.target.value;state.selectedIndex=0;render();});
    document.getElementById('excludeInput')?.addEventListener('input',e=>{state.exclude=e.target.value;state.selectedIndex=0;render();});
    document.getElementById('searchBtn')?.addEventListener('click',runSearch);
    document.getElementById('resetBtn')?.addEventListener('click',resetSearch);
    document.getElementById('historyBtn')?.addEventListener('click',()=>{state.historyOpen=true;render();});
    document.getElementById('closeHistory')?.addEventListener('click',()=>{state.historyOpen=false;render();});
    document.getElementById('copyTopBtn')?.addEventListener('click',()=>copyText(submissionCode(selected())));
    document.getElementById('copyAnswer')?.addEventListener('click',()=>copyText(submissionCode(selected())));
    document.getElementById('queueAnswer')?.addEventListener('click',queueCurrent);
    document.getElementById('copyQueue')?.addEventListener('click',copyQueue);
    document.getElementById('exportAnswerBtn')?.addEventListener('click',exportAnswers);
    document.querySelectorAll('[data-view]').forEach(el=>el.addEventListener('click',()=>setView(el.dataset.view)));
    document.querySelectorAll('[data-select]').forEach(el=>el.addEventListener('click',e=>{if(e.target.closest('button'))return;selectIndex(Number(el.dataset.select));}));
    document.querySelectorAll('[data-inspect]').forEach(el=>el.addEventListener('click',()=>selectIndex(Number(el.dataset.inspect))));
    document.querySelectorAll('[data-queue]').forEach(el=>el.addEventListener('click',()=>{selectIndex(Number(el.dataset.queue));queueCurrent();}));
    document.querySelectorAll('[data-copyvid]').forEach(el=>el.addEventListener('click',()=>copyText(el.dataset.copyvid)));
    document.querySelectorAll('[data-step]').forEach(el=>el.addEventListener('click',()=>{const item=selected();if(!item)return;const frame=item.sequence.find(x=>x.event_id===el.dataset.event);if(frame)stepNeighbor(item,frame,Number(el.dataset.step));}));
    document.querySelectorAll('[data-frame-input]').forEach(el=>el.addEventListener('input',()=>{const item=selected();if(item)setFrameInput(item,el.dataset.frameInput,el.value);}));
    // Semantic-peak controller v5: BOTH click and double-click are bound to
    // the same BUTTON. The child <img> has no independent handler, removing
    // nested-event ambiguity. A double-click first selects the same button,
    // then opens that exact alternative by stable index + keyframe ID.
    document.querySelectorAll('[data-semantic-peak="1"]').forEach(button=>{
      button.addEventListener('click',e=>{
        e.preventDefault();e.stopPropagation();
        const item=selected();if(!item)return;
        selectSemanticAlternative(item,button.dataset.altEvent,button.dataset.altIndex,button.dataset.altKf,{syncDom:true});
      });
      button.addEventListener('dblclick',e=>{
        e.preventDefault();e.stopPropagation();
        const item=selected();if(!item)return;
        openSemanticAlternative(item,button.dataset.altEvent,button.dataset.altIndex,button.dataset.altKf);
      });
    });
    document.querySelectorAll('[data-remove-queue]').forEach(el=>el.addEventListener('click',()=>removeQueue(Number(el.dataset.removeQueue))));
    document.querySelectorAll('[data-history]').forEach(el=>el.addEventListener('click',()=>{const h=state.history[Number(el.dataset.history)];if(h){state.query=h.query;state.historyOpen=false;render();setTimeout(()=>document.getElementById('queryInput')?.focus(),0);}}));
    document.querySelectorAll('[data-open-result]').forEach(el=>el.addEventListener('dblclick',e=>{e.preventDefault();e.stopPropagation();const list=currentResults();const item=list[Number(el.dataset.openResult)];const frame=item?.sequence?.find(f=>f.event_id===el.dataset.openEvent);if(item&&frame){state.selectedIndex=Number(el.dataset.openResult);openViewer(item,frame);}}));
    document.querySelectorAll('[data-open-inspect]').forEach(el=>el.addEventListener('dblclick',e=>{e.preventDefault();const item=selected();const frame=item?.sequence?.find(f=>f.event_id===el.dataset.openInspect);if(item&&frame)openViewer(item,frame);}));
    document.getElementById('trakeImageClose')?.addEventListener('click',closeViewer);
    document.getElementById('trakeImagePrev')?.addEventListener('click',()=>stepViewer(-1));
    document.getElementById('trakeImageNext')?.addEventListener('click',()=>stepViewer(1));
    document.getElementById('trakeImageMinus')?.addEventListener('click',()=>{state.viewerScale=Math.max(.2,state.viewerScale/1.25);applyViewerTransform();});
    document.getElementById('trakeImagePlus')?.addEventListener('click',()=>{state.viewerScale=Math.min(8,state.viewerScale*1.25);applyViewerTransform();});
    document.getElementById('trakeImageReset')?.addEventListener('click',()=>{state.viewerScale=1;state.viewerX=0;state.viewerY=0;applyViewerTransform();});
    const modal=document.getElementById('trakeImageModal');modal?.addEventListener('click',e=>{if(e.target===modal)closeViewer();});
    const stage=document.getElementById('trakeImageStage');
    stage?.addEventListener('wheel',e=>{e.preventDefault();state.viewerScale=Math.max(.2,Math.min(8,state.viewerScale*(e.deltaY<0?1.14:.88)));applyViewerTransform();},{passive:false});
    stage?.addEventListener('pointerdown',e=>{if(state.viewerScale<=1)return;state.viewerDragging=true;state.viewerDragStart={x:e.clientX,y:e.clientY,ox:state.viewerX,oy:state.viewerY};stage.setPointerCapture?.(e.pointerId);stage.classList.add('dragging');});
    stage?.addEventListener('pointermove',e=>{if(!state.viewerDragging||!state.viewerDragStart)return;state.viewerX=state.viewerDragStart.ox+e.clientX-state.viewerDragStart.x;state.viewerY=state.viewerDragStart.oy+e.clientY-state.viewerDragStart.y;applyViewerTransform();});
    const stop=()=>{state.viewerDragging=false;state.viewerDragStart=null;stage?.classList.remove('dragging');};stage?.addEventListener('pointerup',stop);stage?.addEventListener('pointercancel',stop);
    applyViewerTransform();
  }

  document.addEventListener('keydown',e=>{
    if(e.altKey && e.key.toLowerCase()==='e'){e.preventDefault();exportAnswers();return;}
    if(state.viewer){
      if(e.key==='Escape'){e.preventDefault();closeViewer();return;}
      if(e.key==='ArrowLeft'){e.preventDefault();stepViewer(-1);return;}
      if(e.key==='ArrowRight'){e.preventDefault();stepViewer(1);return;}
      if(e.key==='+'||e.key==='='){e.preventDefault();state.viewerScale=Math.min(8,state.viewerScale*1.25);applyViewerTransform();return;}
      if(e.key==='-'){e.preventDefault();state.viewerScale=Math.max(.2,state.viewerScale/1.25);applyViewerTransform();return;}
    }
    if(['INPUT','TEXTAREA','SELECT'].includes(document.activeElement?.tagName)) {
      if(e.key==='Escape') document.activeElement.blur();
      return;
    }
    if(e.key==='/'){e.preventDefault();document.getElementById('queryInput')?.focus();}
    else if(e.key.toLowerCase()==='j') selectIndex(state.selectedIndex+1);
    else if(e.key.toLowerCase()==='k') selectIndex(state.selectedIndex-1);
    else if(e.key.toLowerCase()==='q') queueCurrent();
    else if(e.key==='['||e.key===']') {
      const item=selected(); const frame=item?.sequence?.[0]; if(item&&frame) stepNeighbor(item,frame,e.key==='['?-1:1);
    }
  });

  render();
  refreshHealth();
  setInterval(()=>{ if(!state.busy) refreshHealth(); }, 12000);
})();
