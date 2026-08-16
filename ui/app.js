(() => {
  const state = {
    query: '',
    include: '',
    exclude: '',
    resultLimit: 30,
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
    const frames = item.sequence.map(f => frameState(item.video_id, f.event_id, f).frame_id || f.keyframe_id);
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
        body: JSON.stringify({query, result_limit:Number(state.resultLimit) || 30})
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

  function queueCurrent() {
    const item=selected(); if(!item) return;
    const code=submissionCode(item);
    if(state.queue.some(x=>x.code===code)) return;
    state.queue.push({code,video_id:item.video_id}); render();
  }
  function removeQueue(i){state.queue.splice(i,1);render();}
  async function copyText(text){try{await navigator.clipboard.writeText(text);}catch{const ta=document.createElement('textarea');ta.value=text;document.body.appendChild(ta);ta.select();document.execCommand('copy');ta.remove();}}
  function copyQueue(){copyText(state.queue.map(x=>x.code).join('\n'));}

  function renderEvents() {
    const events=state.result?.events||[];
    if(!events.length) return `<span class="shortcut">Search a TRAKE query to show E1 → En.</span>`;
    return events.map((e,i)=>`${i?'<span class="arrow">→</span>':''}<div class="event-chip" title="${esc(e.anchor)}"><b>${esc(e.event_id)}</b><span>${esc(e.anchor)}</span></div>`).join('');
  }

  function card(item,index) {
    const eventCount=Math.max(1,item.sequence.length);
    const cls=`result-card ${index===state.selectedIndex?'selected':''} ${state.view==='frames'?'frame-grid-card':''}`;
    const frames=item.sequence.map(f=>`<div class="frame"><img loading="lazy" src="${esc(f.image_url)}" onerror="this.style.opacity='.15'"/><span class="frame-label">${esc(f.event_id)}</span><span class="frame-kf">KF ${esc(f.keyframe_id)}</span></div>`).join('');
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
      return `<div class="event-row"><div class="event-thumb"><img src="${esc(cur.image_url||f.image_url)}" onerror="this.style.opacity='.15'"/><span class="frame-label">${esc(f.event_id)}</span></div><div class="event-info"><div class="event-title">${esc(f.event_id)} <span>KF ${esc(cur.keyframe_id||f.keyframe_id)} · score ${fmt(f.semantic_score,3)}</span></div><div class="frame-input-row"><button class="icon-btn" data-step="-1" data-event="${esc(f.event_id)}">‹</button><input value="${esc(cur.frame_id||cur.keyframe_id)}" data-frame-input="${esc(f.event_id)}" title="Submission frame_id"/><button class="icon-btn" data-step="1" data-event="${esc(f.event_id)}">›</button></div></div></div>`;
    }).join('');
    const reason=item.vlm_reason?`<div class="vlm-note"><b>VLM:</b> ${esc(item.vlm_reason)}</div>`:'';
    const timing=Object.entries(state.result?.timing_seconds||{}).filter(([k])=>['core_total','vlm_rerank','total_end_to_end','decomposition'].includes(k)).map(([k,v])=>`<span class="metric">${esc(k)} ${fmt(v,1)}s</span>`).join('');
    return `<div class="inspect-head"><strong>${esc(item.video_id)}</strong><span class="metric">DANTE ${fmt(item.dante_score,4)}</span><span class="rank">#${item.rank}</span></div>
      <div class="video-box"><video controls preload="metadata" src="${esc(item.video_url)}" onerror="this.outerHTML='<div class=&quot;video-fallback&quot;>Video unavailable at data/videos. Keyframes remain usable.</div>'"></video></div>
      <div class="event-editor">${rows}</div>${reason}<div class="submission-box">${esc(code)}</div><div class="submit-actions"><button class="btn teal small" id="copyAnswer">Copy answer</button><button class="btn primary small" id="queueAnswer">Queue answer</button></div><div class="timing">${timing}</div>`;
  }

  function queueHtml() {
    return `<div class="queue"><div class="queue-head">Selected answers <span class="count" style="margin-left:6px">${state.queue.length}</span><span class="panel-spacer"></span><button class="btn secondary small" id="copyQueue" ${state.queue.length?'':'disabled'}>Copy all</button></div><div class="queue-items">${state.queue.length?state.queue.map((x,i)=>`<div class="queue-item"><span class="queue-index">${i+1}</span><span class="queue-code" title="${esc(x.code)}">${esc(x.code)}</span><button class="icon-btn" data-remove-queue="${i}">×</button></div>`).join(''):'<div class="empty" style="padding:18px">Queue Top-k submissions here.</div>'}</div></div>`;
  }

  function historyHtml(){return `<aside class="history-drawer ${state.historyOpen?'open':''}"><div class="drawer-head">Search history<span class="panel-spacer"></span><button class="icon-btn" id="closeHistory">×</button></div><div class="history-list">${state.history.length?state.history.map((h,i)=>`<div class="history-row" data-history="${i}">${esc(h.query)}<time>${new Date(h.at).toLocaleString()} · top ${esc(h.top)}</time></div>`).join(''):'<div class="empty">No searches yet.</div>'}</div></aside>`}

  function render() {
    const health=state.health||{};
    const results=currentResults();
    const item=selected();
    const engineClass=health.ok?(health.engine_error?'bad':'ok'):'bad';
    const engineText=health.demo?'DEMO':health.engine_loaded?'ENGINE READY':health.engine_loading?'LOADING ENGINE':health.engine_error?'ENGINE ERROR':'SERVER READY';
    app.innerHTML=`<div class="app-shell">
      <div class="topbar"><div class="brand">AIC2026 <small>TRAKE Workstation</small></div><span class="engine"><span class="dot ${engineClass}"></span>${esc(engineText)}</span><span class="shortcut">/ query · J/K result · [/] event frame · Q queue</span><div class="mode-tabs"><button class="mode-tab" disabled>KIS</button><button class="mode-tab" disabled>Q&A</button><button class="mode-tab active">TRAKE</button></div></div>
      <section class="control-panel"><div class="control-grid">
        <div class="field query-field"><label>QUERY</label><input id="queryInput" class="query-input" value="${esc(state.query)}" placeholder="Describe the ordered multi-event sequence…"/></div>
        <div class="field"><label>RESULTS</label><select id="resultLimit"><option ${state.resultLimit==20?'selected':''}>20</option><option ${state.resultLimit==30?'selected':''}>30</option><option ${state.resultLimit==50?'selected':''}>50</option><option ${state.resultLimit==100?'selected':''}>100</option></select></div>
        <div class="field"><label>INCLUDE VIDEO IDs</label><input id="includeInput" value="${esc(state.include)}" placeholder="L21_V005, …"/></div>
        <div class="field"><label>EXCLUDE VIDEO IDs</label><input id="excludeInput" value="${esc(state.exclude)}" placeholder="L29_V002, …"/></div>
        <div class="action-stack"><button class="btn primary" id="searchBtn" ${state.busy?'disabled':''}>${state.busy?'Searching…':'Search'}</button><button class="btn secondary" id="historyBtn">History</button><button class="btn teal" id="copyTopBtn" ${item?'':'disabled'}>Copy Top</button><button class="btn red" id="resetBtn">Reset</button></div>
      </div><div class="query-meta">${renderEvents()}<span class="status-line">${state.result?`${results.length} videos · ${esc(state.result.context||'')}`:state.busy?'TRAKE running…':'Dense retrieval + temporal alignment'}</span></div></section>
      <main class="workspace"><section class="results-panel ${state.busy?'busy':''}" style="position:relative"><div class="panel-head"><span class="panel-title">Ranked video sequences</span><span class="count">${results.length}</span><span class="panel-spacer"></span><button class="view-toggle ${state.view==='sequence'?'active':''}" data-view="sequence">Sequence</button><button class="view-toggle ${state.view==='frames'?'active':''}" data-view="frames">Dense grid</button></div><div class="results-scroll"><div class="result-grid ${state.view==='frames'?'frames':''}">${results.length?results.map(card).join(''):`<div class="empty"><b>${state.busy?'Searching TRAKE…':'No results yet'}</b>${state.busy?'The backend stays responsive while the GPU/API pipeline runs.':'Enter a multi-event query above.'}</div>`}</div></div><div class="loading-overlay"><div class="loader">TRAKE is searching…</div></div></section>
      <aside class="inspector"><div class="panel-head"><span class="panel-title">Selected video / semantic frames</span><span class="panel-spacer"></span><span class="shortcut">edit before submit</span></div><div class="inspector-scroll">${inspectorHtml(item)}${queueHtml()}</div></aside></main>${historyHtml()}</div>`;
    bind();
  }

  function bind() {
    const q=document.getElementById('queryInput');
    q?.addEventListener('input',e=>state.query=e.target.value);
    q?.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();runSearch();}});
    document.getElementById('resultLimit')?.addEventListener('change',e=>state.resultLimit=Number(e.target.value));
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
    document.querySelectorAll('[data-view]').forEach(el=>el.addEventListener('click',()=>setView(el.dataset.view)));
    document.querySelectorAll('[data-select]').forEach(el=>el.addEventListener('click',e=>{if(e.target.closest('button'))return;selectIndex(Number(el.dataset.select));}));
    document.querySelectorAll('[data-inspect]').forEach(el=>el.addEventListener('click',()=>selectIndex(Number(el.dataset.inspect))));
    document.querySelectorAll('[data-queue]').forEach(el=>el.addEventListener('click',()=>{selectIndex(Number(el.dataset.queue));queueCurrent();}));
    document.querySelectorAll('[data-copyvid]').forEach(el=>el.addEventListener('click',()=>copyText(el.dataset.copyvid)));
    document.querySelectorAll('[data-step]').forEach(el=>el.addEventListener('click',()=>{const item=selected();if(!item)return;const frame=item.sequence.find(x=>x.event_id===el.dataset.event);if(frame)stepNeighbor(item,frame,Number(el.dataset.step));}));
    document.querySelectorAll('[data-frame-input]').forEach(el=>el.addEventListener('input',()=>{const item=selected();if(item)setFrameInput(item,el.dataset.frameInput,el.value);}));
    document.querySelectorAll('[data-remove-queue]').forEach(el=>el.addEventListener('click',()=>removeQueue(Number(el.dataset.removeQueue))));
    document.querySelectorAll('[data-history]').forEach(el=>el.addEventListener('click',()=>{const h=state.history[Number(el.dataset.history)];if(h){state.query=h.query;state.historyOpen=false;render();setTimeout(()=>document.getElementById('queryInput')?.focus(),0);}}));
  }

  document.addEventListener('keydown',e=>{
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
