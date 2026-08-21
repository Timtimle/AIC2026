(() => {
  const $ = (id) => document.getElementById(id);
  const state = {
    results: [], text: [], candidateVideos: [], selected: 0, busy: false,
    viewer: null, scale: 1, x: 0, y: 0, dragging: false, drag: null,
    queue: [], aiAnswer: '', searchGeneration: 0,
  };
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const SUBMISSION_EXPORT_BUILD = 'aic2026-gpt56-explicit-events-v10-20260820';
  document.documentElement.dataset.submissionExportBuild = SUBMISSION_EXPORT_BUILD;

  function ensureQaExportControl(){
    let btn=$('qa-export');
    if(btn)return btn;
    const top=document.querySelector('.kis-vbs-topbar') || document.querySelector('.kis-topbar') || document.body;
    btn=document.createElement('button');
    btn.id='qa-export';
    btn.type='button';
    btn.className='btn task-export-btn qa-export-topbar';
    btn.title='Export queued Q&A answers to answer/ (Alt+E)';
    btn.innerHTML='Export Q&A <kbd>Alt+E</kbd>';
    const engine=$('qa-engine');
    if(engine && engine.parentElement===top) top.insertBefore(btn,engine); else top.appendChild(btn);
    return btn;
  }
  const fmtTime = (v) => { const n=Number(v); if(!Number.isFinite(n)) return '—'; const m=Math.floor(n/60), s=n-m*60; return `${m}:${s.toFixed(1).padStart(4,'0')}`; };
  const toast = (msg) => { const el=$('qa-toast'); el.textContent=msg; el.classList.remove('hidden'); setTimeout(()=>el.classList.add('hidden'),2000); };
  const selected = () => state.results[state.selected] || null;
  const answerText = () => $('qa-manual-answer').value;

  function setBusy(busy, label='Retrieving event + answer moment…') {
    state.busy=busy;
    $('qa-loading').classList.toggle('hidden',!busy);
    $('qa-loading-text').textContent=label;
    $('qa-search').disabled=busy;
    $('qa-answer').disabled=busy || !state.results.length;
    updateSubmission();
  }

  function resultMeta(r){ return `${r.video_id} · KF ${r.keyframe_id} · frame ${r.frame_id ?? '—'} · ${fmtTime(r.timestamp_seconds)}`; }
  function submissionCode(r=selected(), answer=answerText()){
    if(!r || r.frame_id==null || !String(answer||'').trim()) return '';
    return `${r.video_id},${r.frame_id},${String(answer)}`;
  }

  function renderResults(){
    const host=$('qa-results'); host.innerHTML=''; $('qa-count').textContent=String(state.results.length);
    state.results.forEach((r,i)=>{
      const card=document.createElement('article');
      card.className=`kis-result-card qa-result-card ${i===state.selected?'selected':''}`;
      card.dataset.index=String(i);
      const mods=(r.modalities||[]).join('+')||'visual';
      card.innerHTML=`<div class="kis-thumb-wrap"><img loading="lazy" src="${esc(r.image_url)}" alt="${esc(r.video_id)} ${esc(r.keyframe_id)}"/><span class="kis-rank">#${i+1}</span></div><div class="kis-card-body"><strong>${esc(r.video_id)}</strong><span>KF ${esc(r.keyframe_id)} · F ${esc(r.frame_id ?? '—')}</span><span>${fmtTime(r.timestamp_seconds)} · ${esc(mods)}</span></div>`;
      card.onclick=()=>{state.selected=i;renderResults();updateSubmission();};
      card.ondblclick=(e)=>{e.preventDefault();openViewer(i);};
      host.appendChild(card);
    });
  }

  function renderText(){
    const host=$('qa-text-evidence'); $('qa-text-count').textContent=String(state.text.length);
    if(!state.text.length){host.innerHTML='<div class="empty"><b>No matching OCR/ASR</b>The answer may be primarily visual.</div>';return;}
    host.innerHTML=state.text.map((r,i)=>`<article class="qa-text-row" data-text-index="${i}"><div><span class="qa-modality ${esc(r.modality)}">${esc(String(r.modality||'text').toUpperCase())}</span><b>#${i+1}</b><span>${esc(r.video_id||'')} · ${fmtTime(r.timestamp_seconds)}</span><span class="qa-source-chip">${esc(r.query_source||'')}</span></div><p>${esc(r.text||'')}</p><small>KF ${esc(r.keyframe_id||'—')} · ${r.start_sec!=null?`${Number(r.start_sec).toFixed(1)}–${Number(r.end_sec).toFixed(1)}s`:''}</small></article>`).join('');
    host.querySelectorAll('[data-text-index]').forEach(el=>el.addEventListener('dblclick',()=>{
      const r=state.text[Number(el.dataset.textIndex)];
      const idx=state.results.findIndex(x=>x.video_id===r.video_id && x.keyframe_id===r.keyframe_id);
      if(idx>=0) openViewer(idx); else toast('That text hit is not in the localized visual top-k.');
    }));
  }

  function renderCandidateVideos(){
    const host=$('qa-video-chips');
    host.innerHTML=(state.candidateVideos||[]).slice(0,8).map(v=>`<span class="kis-route-chip" title="event video rank ${esc(v.video_rank)} · first frame rank ${esc(v.first_rank)}">#${esc(v.video_rank)} ${esc(v.video_id)}</span>`).join('');
  }

  function renderQueue(){
    const host=$('qa-queue');
    $('qa-queue-count').textContent=String(state.queue.length);
    $('qa-copy-queue').disabled=!state.queue.length || state.busy; { const b=ensureQaExportControl(); if(b) b.disabled=state.busy || (!state.queue.length && !submissionCode()); }
    if(!state.queue.length){host.innerHTML='';return;}
    host.innerHTML=state.queue.map((x,i)=>`<div class="qa-queue-item"><b>${i+1}</b><code>${esc(x.code)}</code><button class="icon-btn" data-remove-qa="${i}">×</button></div>`).join('');
    host.querySelectorAll('[data-remove-qa]').forEach(btn=>btn.onclick=()=>{state.queue.splice(Number(btn.dataset.removeQa),1);renderQueue();});
  }

  function updateSubmission(){
    const r=selected(); const code=submissionCode(r);
    $('qa-selected-submission').textContent = r ? `${r.video_id}, ${r.frame_id ?? 'NO_FRAME_MAPPING'}, ${answerText()||'<answer>'}` : 'Select a frame to build <video_id, frame_id, answer>.';
    const ready=!!code && !state.busy;
    $('qa-copy-submission').disabled=!ready;
    $('qa-queue-submission').disabled=!ready;
    renderQueue();
  }

  async function search(){
    const eventDescription=$('qa-event').value.trim();
    const question=$('qa-question').value.trim();
    if(!eventDescription){toast('Paste the EVENT description first. AIC2026 Q&A retrieval needs it.');$('qa-event').focus();return;}
    if(!question){toast('Enter the QUESTION about that event.');$('qa-question').focus();return;}
    if(state.busy)return;
    const generation=++state.searchGeneration;
    setBusy(true);
    $('qa-status').innerHTML='<b>Stage 1:</b> retrieve event videos · <b>Stage 2:</b> localize answer moment';
    $('qa-answer-output').innerHTML='<b>No AI answer requested.</b><span>Inspect the newly localized evidence first.</span>';
    $('qa-answer-model').textContent='manual evidence first';
    state.aiAnswer=''; $('qa-manual-answer').value=''; state.queue=[]; renderQueue();
    try{
      const res=await fetch('/api/qa/evidence',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({event_description:eventDescription,question,result_limit:Number($('qa-limit').value),mode:$('qa-mode').value})});
      const data=await res.json(); if(!res.ok)throw new Error(data.detail||'Evidence search failed');
      if(generation!==state.searchGeneration)return;
      state.results=data.results||[]; state.text=data.text_evidence||[]; state.candidateVideos=data.candidate_videos||[]; state.selected=0;
      renderResults();renderText();renderCandidateVideos();updateSubmission();
      const t=data.timing_seconds||{};
      $('qa-timing').textContent=`total ${Number(t.qa_total??t.total??0).toFixed(2)}s · event ${Number(t.total||0).toFixed(2)}s · localize ${Number(t.qa_localization||0).toFixed(2)}s · text ${Number(t.qa_text_evidence||0).toFixed(2)}s`;
      $('qa-status').innerHTML=`<b>${state.candidateVideos.length} candidate videos</b> → ${state.results.length} question-localized frames · ${state.text.length} OCR/ASR hits`;
    }catch(err){if(generation!==state.searchGeneration)return;toast(err.message);$('qa-status').innerHTML=`<b>Error:</b> ${esc(err.message)}`;} finally{if(generation===state.searchGeneration)setBusy(false);}
  }

  async function askAI(){
    const eventDescription=$('qa-event').value.trim(), question=$('qa-question').value.trim();
    if(!eventDescription||!question||!state.results.length||state.busy)return;
    setBusy(true,'VLM: answer + choose the proving frame…');
    $('qa-answer-output').innerHTML='<b>Checking localized evidence…</b><span>The VLM must choose a frame that actually proves the answer.</span>';
    try{
      const candidates=state.results.slice(0,16).map(r=>({video_id:r.video_id,keyframe_id:r.keyframe_id,frame_id:r.frame_id,timestamp_seconds:r.timestamp_seconds,score:r.score,modalities:r.modalities}));
      const res=await fetch('/api/qa/answer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({event_description:eventDescription,question,candidates,text_evidence:state.text})});
      const data=await res.json(); if(!res.ok)throw new Error(data.detail||'Q&A failed');
      const ev=(data.evidence||[]).map(x=>`<span class="kis-route-chip">${esc(x)}</span>`).join('');
      const sub=data.submission;
      const subText=sub?`${esc(sub.video_id)}, ${esc(sub.frame_id ?? '—')}, ${esc(data.answer||'')}`:'No supporting frame selected';
      $('qa-answer-output').innerHTML=`<div class="qa-answer-main">${esc(data.answer||'Insufficient evidence.')}</div><div class="qa-answer-confidence">confidence ${Math.round(Number(data.confidence||0)*100)}%</div><p>${esc(data.justification||'')}</p><div class="kis-route-chips">${ev}</div><div class="qa-ai-submission"><b>AI submission:</b> ${subText}</div>`;
      $('qa-answer-model').textContent=`${data.model||'VLM'} · ${data.visual_candidates_sent||0} images · ${data.text_evidence_sent||0} text hits`;
      state.aiAnswer=String(data.answer||'');
      if(state.aiAnswer && !/^insufficient evidence\.?$/i.test(state.aiAnswer)) $('qa-manual-answer').value=state.aiAnswer;
      if(sub){const idx=state.results.findIndex(x=>x.video_id===sub.video_id && String(x.frame_id)===String(sub.frame_id));if(idx>=0){state.selected=idx;renderResults();}}
      updateSubmission();
    }catch(err){$('qa-answer-output').innerHTML=`<b>AI answer unavailable.</b><span>${esc(err.message)}</span><span>Manual localized evidence remains available.</span>`;}finally{setBusy(false);}
  }

  async function copyText(text){try{await navigator.clipboard.writeText(text);}catch{const ta=document.createElement('textarea');ta.value=text;document.body.appendChild(ta);ta.select();document.execCommand('copy');ta.remove();}}
  async function copySubmission(){const code=submissionCode();if(!code)return;await copyText(code);toast('Submission copied');}
  function queueSubmission(){const code=submissionCode();const r=selected();if(!code||!r)return;if(state.queue.some(x=>x.code===code)){toast('Already queued');return;}state.queue.push({code,video_id:r.video_id,frame_id:r.frame_id,answer:answerText()});renderQueue();toast(`Queued #${state.queue.length}`);}
  async function copyQueue(){if(!state.queue.length)return;await copyText(state.queue.map(x=>x.code).join('\n'));toast('Queue copied');}
  function promptQueryId(task='qa'){
    const saved=localStorage.getItem('aic2026.query_id')||'';
    const raw=window.prompt(`Query ID for ${task.toUpperCase()} (examples: p1-19 or 19)`,saved);
    if(raw===null)return null;
    let token=String(raw).trim().replace(/^query-/i,'');
    token=token.replace(new RegExp(`-${task}(?:\\.csv|\\.txt)?$`,'i'),'');
    const m=token.match(/(?:^|[-_])(\d+)$/);
    if(!m||!/^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$/.test(token))throw new Error('Query ID must look like p1-19 or 19');
    localStorage.setItem('aic2026.query_id',token);
    return {query_id:token,query_no:Number(m[1])};
  }

  async function exportAnswers(){
    if(state.busy)return;
    let rows=state.queue.map(x=>({video_id:x.video_id,frame_id:x.frame_id,answer:x.answer}));
    if(!rows.length){const r=selected(), answer=answerText(); if(r && r.frame_id!=null && answer) rows=[{video_id:r.video_id,frame_id:r.frame_id,answer}];}
    if(!rows.length){toast('Queue or select a complete Q&A answer first');return;}
    const btn=ensureQaExportControl(); if(btn){btn.disabled=true;btn.textContent='Exporting…';}
    try{
      const qid=promptQueryId('qa'); if(!qid)return;
      const res=await fetch('/api/submission/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({task:'qa',rows,...qid})});
      const data=await res.json(); if(!res.ok)throw new Error(data.detail||'Export failed');
      toast(`Exported ${data.count} → ${data.relative_path}`);
      $('qa-status').innerHTML=`<b>Exported ${esc(data.count)}</b> → ${esc(data.relative_path)}`;
    }catch(err){toast(err.message||'Export failed');}
    finally{if(btn){btn.innerHTML='Export Q&A <kbd>Alt+E</kbd>';btn.disabled=false;}updateSubmission();}
  }

  function applyTransform(){const img=$('qa-image-full');img.style.transform=`translate(${state.x}px,${state.y}px) scale(${state.scale})`;$('qa-image-reset').textContent=`${Math.round(state.scale*100)}%`;}
  function resetTransform(){state.scale=1;state.x=0;state.y=0;applyTransform();}
  function openViewer(i){if(!state.results.length)return;state.selected=(i+state.results.length)%state.results.length;const r=state.results[state.selected];state.viewer=r;resetTransform();$('qa-image-title').textContent=`#${state.selected+1} ${r.video_id}`;$('qa-image-meta').textContent=resultMeta(r);$('qa-image-full').src=r.image_url;$('qa-image-modal').classList.remove('hidden');renderResults();updateSubmission();const next=state.results[(state.selected+1)%state.results.length];if(next){const im=new Image();im.src=next.image_url;}}
  function closeViewer(){$('qa-image-modal').classList.add('hidden');$('qa-image-full').removeAttribute('src');state.viewer=null;}
  function moveViewer(d){openViewer(state.selected+d);}

  $('qa-search').onclick=search;$('qa-answer').onclick=askAI;
  $('qa-question').addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();search();}});
  $('qa-event').addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();search();}});
  $('qa-manual-answer').addEventListener('input',updateSubmission);
  $('qa-copy-submission').onclick=copySubmission;$('qa-queue-submission').onclick=queueSubmission;$('qa-copy-queue').onclick=copyQueue;ensureQaExportControl().onclick=exportAnswers;
  $('qa-image-close').onclick=closeViewer;$('qa-image-prev').onclick=()=>moveViewer(-1);$('qa-image-next').onclick=()=>moveViewer(1);$('qa-image-minus').onclick=()=>{state.scale=Math.max(.2,state.scale/1.25);applyTransform();};$('qa-image-plus').onclick=()=>{state.scale=Math.min(8,state.scale*1.25);applyTransform();};$('qa-image-reset').onclick=resetTransform;
  const stage=$('qa-image-stage');stage.addEventListener('wheel',e=>{e.preventDefault();state.scale=Math.max(.2,Math.min(8,state.scale*(e.deltaY<0?1.14:.88)));applyTransform();},{passive:false});stage.addEventListener('pointerdown',e=>{if(state.scale<=1)return;state.dragging=true;state.drag={x:e.clientX,y:e.clientY,ox:state.x,oy:state.y};stage.setPointerCapture?.(e.pointerId);stage.classList.add('dragging');});stage.addEventListener('pointermove',e=>{if(!state.dragging||!state.drag)return;state.x=state.drag.ox+e.clientX-state.drag.x;state.y=state.drag.oy+e.clientY-state.drag.y;applyTransform();});const stop=()=>{state.dragging=false;state.drag=null;stage.classList.remove('dragging');};stage.addEventListener('pointerup',stop);stage.addEventListener('pointercancel',stop);
  document.addEventListener('keydown',e=>{
    if(e.altKey && e.key.toLowerCase()==='e'){e.preventDefault();exportAnswers();return;}
    const typing=['INPUT','TEXTAREA','SELECT'].includes(document.activeElement?.tagName);
    if(state.viewer){if(e.key==='Escape'){e.preventDefault();closeViewer();return;}if(e.key==='ArrowLeft'){e.preventDefault();moveViewer(-1);return;}if(e.key==='ArrowRight'){e.preventDefault();moveViewer(1);return;}}
    if(typing)return;
    if(e.key==='/'){e.preventDefault();$('qa-event').focus();return;}
    if((e.key==='a'||e.key==='A')&&state.results.length){e.preventDefault();askAI();return;}
    if((e.key==='c'||e.key==='C')&&submissionCode()){e.preventDefault();copySubmission();return;}
    if(e.key==='j'||e.key==='J'||e.key==='ArrowDown'){e.preventDefault();state.selected=Math.min(state.results.length-1,state.selected+1);renderResults();updateSubmission();return;}
    if(e.key==='k'||e.key==='K'||e.key==='ArrowUp'){e.preventDefault();state.selected=Math.max(0,state.selected-1);renderResults();updateSubmission();}
  });
  $('qa-image-modal').addEventListener('mousedown',e=>{if(e.target===$('qa-image-modal'))closeViewer();});

  async function health(){try{const r=await fetch('/api/health',{cache:'no-store'});const d=await r.json();const el=$('qa-engine');const ok=d.demo||d.kis_loaded;el.innerHTML=`<span class="dot ${ok?'ready':''}"></span><span>${d.demo?'demo':ok?'warm':d.kis_loading?'warming':'standby'}</span>`;if(d.submission_export_build&&d.submission_export_build!==SUBMISSION_EXPORT_BUILD)el.title=`Export build mismatch: ${SUBMISSION_EXPORT_BUILD} vs ${d.submission_export_build}`;}catch{}}
  ensureQaExportControl();renderResults();renderText();renderQueue();updateSubmission();health();setInterval(health,12000);
})();
