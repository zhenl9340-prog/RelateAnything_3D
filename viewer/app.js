import {keyOf, classifyPair, summarize, buildPairs, scoreGap} from './core.mjs';
import {tripletStatus} from './objects-core.mjs';
import {hasObjects,nodeName,objectCards,renderObjectTable} from './objects-ui.mjs';
const $=id=>document.getElementById(id), colors={A:'#51768b',B:'#4675df',C:'#b47732',GT:'#4da994'};
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=x=>x==null?'—':`${(100*x).toFixed(1)}%`;
const state={index:null,scene:null,cloud:[],frame:0,pair:null,threshold:.5,layer:'C',yaw:.45,pitch:-.18,zoom:2.8,loadToken:0};
const statusNames={correct:'正确',wrong:'谓词错误','false-positive':'误报',miss:'低于阈值',uncovered:'未覆盖',background:'背景',unknown:'未知 / 不计分'};
async function getJSON(path){const r=await fetch(path);if(!r.ok)throw Error(`${path} · HTTP ${r.status}`);return r.json();}
function fail(e){$('error').hidden=false;$('error').textContent=`读取结果失败：${e.message}。请检查本地 SSH 转发与远端网页服务。`;console.error(e);}
function node(id){return state.nodes.get(Number(id));}
function nodeHTML(id){const n=node(id);return `<span class="instance"><i style="background:rgb(${n?.color??[150,160,170]})"></i>${esc(nodeName(state.scene,id))} <span class="muted">#${id}</span></span>`;}
function pairText(pair){const [s,o]=pair.split(':');return `${nodeName(state.scene,s)} #${s} → ${nodeName(state.scene,o)} #${o}`;}
function currentTruth(){return state.truth;}
function predictionMaps(){return state.predictions;}

async function loadScene(id){
  const token=++state.loadToken,entry=state.index.scenes.find(s=>s.id===id);
  delete document.documentElement.dataset.sceneReady;
  $('cloudStatus').textContent='读取点云…';
  const scene=await getJSON(entry.file);if(token!==state.loadToken)return;
  state.scene=scene;state.nodes=new Map(scene.nodes.map(n=>[n.pred_id,n]));
  state.truth=Object.fromEntries(scene.relationships.filter(r=>r[2]!=='none').map(([s,o,p])=>[keyOf(s,o),p]));
  state.known=scene.known_pairs?new Set(scene.known_pairs.map(([s,o])=>keyOf(s,o))):null;
  state.predictions=Object.fromEntries(['A','B','C'].map(m=>[m,Object.fromEntries(scene.models[m].predictions.map(p=>[keyOf(p.subject_id,p.object_id),p]))]));
  state.pairs=buildPairs(state.truth,Object.values(state.predictions));state.pair=null;state.frame=0;state.cloud=[];
  state.yaw=.45;state.pitch=-.18;state.zoom=2.8;
  const lo=[0,1,2].map(i=>Math.min(...scene.nodes.map(n=>n.bbox3d[0][i]))),hi=[0,1,2].map(i=>Math.max(...scene.nodes.map(n=>n.bbox3d[1][i])));
  state.center=lo.map((v,i)=>(v+hi[i])/2);state.scale=Math.max(Math.hypot(...hi.map((v,i)=>v-lo[i]))/2,1e-6);
  $('sceneMeta').textContent=`${scene.nodes.length} 个输入实例 · ${scene.frames.length} 帧 · ${Object.keys(state.truth).length} 条参考正关系`;
  const source=scene.input_provenance||{};
  $('inputSources').innerHTML=`<div><b>图像朝向</b><span>${esc(source.orientation)}</span></div><div><b>输入框来源</b><span>${esc(source.boxes)}</span></div><div><b>标注来源</b><span>${esc(source.labels)}</span></div><div><b>标注性质</b><span>${esc(source.annotation_status)}</span></div><div><b>输入实例口径</b><span>${esc(source.selection)}</span></div><div><b>评分规则</b><span>相同有向实例对，多帧 logits 平均后取 8 词最高分；主召回不设阈值，缺候选算未命中。未知关系不计正负例。${scene.visibility?.full_gt_coview_ceiling!=null?`当前整场景 GT 可达上限 ${scene.visibility.full_gt_coview_reachable_facts}/${scene.visibility.full_gt_semantic_facts}。`:''}</span></div>`;
  $('objectSelect').innerHTML='<option value="all">全部实例</option>'+scene.nodes.map(n=>`<option value="${n.pred_id}">${esc(nodeName(scene,n.pred_id))} #${n.pred_id}${scene.split==='external_diagnostic'?'':` → GT #${n.gt_id}`}</option>`).join('');
  $('filterSelect').value='positive';$('search').value='';$('hideParts').checked=true;
  renderCards();renderFrame();renderTable();renderDetail();drawCloud();
  renderObjectTable(scene);
  if(hasObjects(scene))$('inputSources').insertAdjacentHTML('beforeend','<div><b>类别来源</b><span>GT类别继承上方参考标注；预测类别来自各模型既有物体对齐投影，统一20类、多帧融合。未输入逐实例GT类别；无预测不以GT填充。实机参考类别的确认程度沿用已有标注文件。</span></div>');
  $('pointCount').textContent=`${scene.point_count.toLocaleString()} 个采样点 / ${(scene.source_point_count/1e6).toFixed(2)} M`;
  const cloud=await getJSON(`data/${scene.cloud}`);if(token!==state.loadToken)return;
  state.cloud=cloud;drawCloud();document.documentElement.dataset.sceneReady=id;
}

function renderCards(){
  const count=c=>!c||!c.total?'—（0 条标注）':`${c.hit}/${c.total} · ${pct(c.recall)}`;
  $('modelCards').innerHTML=state.index.models.map(m=>{
    const c=state.scene.models[m.id].counts,s=summarize(state.truth,state.predictions[m.id],state.threshold,state.known);
    return `<article class="model-card ${m.id.toLowerCase()}"><div class="model-card-title"><span class="model-letter ${m.id.toLowerCase()}">${m.id}</span>${m.title}</div><div class="description">${m.detail}</div><div class="big-number"><b>${pct(c.semantic.recall)}</b><span>语义正关系 Top-1 · 排除 same part</span></div><div class="count-main">命中 <b>${c.semantic.hit}</b> / 标注 <b>${c.semantic.total}</b> 条</div><div class="metric-line"><span>same part 单列 <b>${count(c.same_part)}</b></span></div><div class="metric-line"><span>合计（含 same part） <b>${count(c.combined)}</b></span></div><div class="metric-line"><span>候选覆盖 <b>${c.combined.covered}/${c.combined.total}</b></span><span>整场景 GT 去重 <b>${count(c.full_gt)}</b></span></div>${c.user_approved?`<div class="metric-line"><span>用户确认语义子集 <b>${count(c.user_approved.semantic)}</b></span></div>`:''}<div class="metric-line"><span>当前阈值精确率 <b>${s.hits}/${s.accepted} · ${pct(s.precision)}</b></span><span>召回 <b>${s.hits}/${s.positives} · ${pct(s.recall)}</b></span></div><div class="description">阈值统计仅含可评分对；以上 Top-1 指标不随阈值变化。</div></article>`;
  }).join('');
  if(hasObjects(state.scene))for(const m of ['A','B','C'])document.querySelector(`.model-card.${m.toLowerCase()}`).insertAdjacentHTML('beforeend',objectCards(state.scene.models[m].object_metrics));
}

function renderFrame(){
  const f=state.scene.frames[state.frame];$('frameImage').src=`data/${f.image}`;$('maskImage').src=`data/${f.mask}`;$('maskImage').hidden=!$('showMask').checked;
  $('frameTitle').textContent=`帧 ${f.id} · ${state.frame+1} / ${state.scene.frames.length} · ${state.scene.rgb_clockwise_degrees?'已顺时针转正90°':'原方向'}`;
  const svg=$('boxOverlay');svg.setAttribute('viewBox',`0 0 ${f.width} ${f.height}`);
  // Preserve the same image aspect ratio as SVG, including on narrow screens.
  $('frameView').style.aspectRatio=`${f.width}/${f.height}`;
  const selected=state.pair?state.pair.split(':').map(Number):[],focus=$('objectSelect').value;
  svg.innerHTML=f.boxes.map(r=>{
    const n=node(r.pred_id);if(!n)return '';
    const [x1,y1,x2,y2]=r.box,hit=selected.includes(r.pred_id)||focus===String(r.pred_id),rgb=`rgb(${n.color})`;
    const label=`#${r.pred_id} ${nodeName(state.scene,r.pred_id,state.layer)}`,tw=Math.min(f.width-6,label.length*5.5+9),lx=Math.max(0,Math.min(x1,f.width-tw)),ly=Math.max(14,y1);
    return `<g data-node="${r.pred_id}" opacity="${selected.length&&!hit?.45:1}"><rect x="${x1}" y="${y1}" width="${x2-x1}" height="${y2-y1}" fill="${hit?rgb:'transparent'}" fill-opacity=".08" stroke="${rgb}" stroke-width="${hit?3:1.3}"/><rect x="${lx}" y="${ly-14}" width="${tw}" height="14" rx="2" fill="${rgb}"/><text x="${lx+4}" y="${ly-4}" font-size="9" font-family="Segoe UI,sans-serif" fill="white">${esc(label)}</text></g>`;
  }).join('');
  let evidence=[];if(state.pair&&state.layer!=='GT')evidence=state.predictions[state.layer][state.pair]?.evidence_view_ids??[];
  $('frameStrip').innerHTML=state.scene.frames.map((frame,i)=>`<button data-frame="${i}" class="${i===state.frame?'active ':''}${evidence.includes(frame.id)?'evidence':''}" aria-label="查看原始帧${frame.id}" aria-pressed="${i===state.frame}">${frame.id}</button>`).join('');
  const visible=new Set(f.boxes.map(r=>r.pred_id));
  $('frameNote').textContent=state.pair?`${pairText(state.pair)} · ${selected.every(id=>visible.has(id))?'当前帧两个实例共视':'当前帧未同时观察到两个实例'}；表格显示多视图融合结果`:(hasObjects(state.scene)?`编号为IGGT实例ID；框内显示${state.layer==='GT'?'GT参考类别':state.layer+'模型预测类别'}，切换左侧图层可对照。`:'点击实例框筛选对象对；编号为 IGGT 实例 ID，类别为 GT 元数据');
}

function renderTable(){
  const filter=$('filterSelect').value,obj=$('objectSelect').value,query=$('search').value.toLowerCase().trim();
  const pairs=state.pairs.filter(key=>{
    const [s,o]=key.split(':');if(obj!=='all'&&s!==obj&&o!==obj)return false;
    const gt=state.truth[key],preds=['A','B','C'].map(m=>state.predictions[m][key]);
    if($('hideParts').checked&&gt==='same part')return false;
    if(filter==='positive'&&!gt)return false;
    if(filter==='different'&&new Set(preds.map(p=>!p?'uncovered':p.score>=state.threshold?p.predicate:'none')).size<2)return false;
    if(filter==='bc-label'&&preds[1]?.predicate===preds[2]?.predicate)return false;
    if(filter==='error'&&['correct','background','unknown'].includes(classifyPair(gt,preds[2],state.threshold,state.known?.has(key)??true)))return false;
    return !query||[pairText(key),gt,...preds.map(p=>p?.predicate)].join(' ').toLowerCase().includes(query);
  });
  if(filter==='bc-scores')pairs.sort((a,b)=>(scoreGap(state.predictions.B[b],state.predictions.C[b])??-1)-(scoreGap(state.predictions.B[a],state.predictions.C[a])??-1));
  $('rowCount').textContent=`${pairs.length} / ${state.pairs.length} 对`;
  $('relations').innerHTML=pairs.length?pairs.map(key=>{
    const [s,o]=key.split(':'),gt=state.truth[key];
    const cells=['A','B','C'].map(m=>{
      const p=state.predictions[m][key],status=classifyPair(gt,p,state.threshold,state.known?.has(key)??true);
      let extra='';
      if(hasObjects(state.scene)){const sp=state.scene.models[m].objects[s]?.pred_label,op=state.scene.models[m].objects[o]?.pred_label,t=tripletStatus(node(s)?.gt_label,gt,node(o)?.gt_label,sp,p?.predicate,op);extra=`<div class="pred-triple">${esc(sp??'未覆盖')} → ${esc(op??'未覆盖')}</div><div class="triplet-status status ${t}">${({correct:'三元组正确',wrong:'三元组错误',unknown:'三元组不计分',uncovered:'三元组未覆盖'})[t]} · Top-1</div>`;}
      return `<td><div class="pred-name ${p?'':'muted'}">${p?esc(p.predicate):'— 无候选'}</div><div class="cell-meta"><span class="status ${status}">${statusNames[status]}</span>${p?`<span>${p.score.toFixed(3)}</span><span>${p.evidence_view_ids.length} 帧</span>`:''}</div>${extra}</td>`;
    }).join('');
    return `<tr data-pair="${key}" tabindex="0" aria-label="${esc(pairText(key))}" aria-selected="${state.pair===key}" class="${state.pair===key?'selected':''}"><td>${nodeHTML(s)}<span class="pair-arrow">→</span>${nodeHTML(o)}</td><td>${gt?esc(gt):`<span class="muted">${state.known&&!state.known.has(key)?'未知 / 未标注，不计分':'none / 背景'}</span>`}</td>${cells}</tr>`;
  }).join(''):'<tr><td colspan="5" class="empty">没有符合当前条件的对象对</td></tr>';
}

function selectPair(key){state.pair=key;renderTable();renderFrame();renderDetail();drawCloud();}
function renderDetail(){
  if(!state.pair){$('pairTitle').textContent='选择上方对象对，查看八种关系的分数。';$('pairDetail').innerHTML='<div class="empty">点击关系表中的一行</div>';return;}
  $('pairTitle').textContent=`${pairText(state.pair)} · 参考：${state.truth[state.pair]??(state.known&&!state.known.has(state.pair)?'未知 / 不计分':'none / 背景')}`;
  const header='<div class="score-row"><span>谓词分数</span><b class="a">A 发布权重</b><b class="b">B 二维微调</b><b class="c">C 三维适配</b></div>';
  const rows=state.scene.predicates.map(name=>`<div class="score-row"><span>${esc(name)}</span>${['A','B','C'].map(m=>{
    const value=state.predictions[m][state.pair]?.predicate_scores[name];
    return `<div class="score-cell ${m.toLowerCase()}"><div class="score-track"><i style="width:${value==null?0:Math.max(0,Math.min(100,value*100))}%"></i></div><span>${value==null?'—':value.toFixed(3)}</span></div>`;
  }).join('')}</div>`).join('');
  const evidence=['A','B','C'].map(m=>`<div class="evidence-row"><b class="${m.toLowerCase()}">${m}</b><span>证据帧</span>${(state.predictions[m][state.pair]?.evidence_view_ids??[]).map(id=>`<button data-evidence="${id}">${id}</button>`).join('')||'<span>未覆盖</span>'}</div>`).join('');
  $('pairDetail').innerHTML=header+rows+`<div class="evidence-list">${evidence}</div>`;
}

function drawLoss(){
  const w=620,h=225,pad={l:38,r:15,t:12,b:28},all=Object.values(state.index.loss).flat(),max=Math.ceil(Math.max(...all.map(x=>x.loss_total))),steps=Math.max(...all.map(x=>x.step));
  const x=v=>pad.l+(w-pad.l-pad.r)*(v-1)/(steps-1),y=v=>h-pad.b-(h-pad.t-pad.b)*v/max;
  let svg=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="二维与三维微调的${steps}步总损失曲线">`;
  for(let i=0;i<=4;i++){const v=max*i/4;svg+=`<line x1="${pad.l}" x2="${w-pad.r}" y1="${y(v)}" y2="${y(v)}" stroke="#e8edf0"/><text x="${pad.l-9}" y="${y(v)+3}" text-anchor="end" font-size="10" fill="#8c9ba5">${v.toFixed(1)}</text>`;}
  for(const step of [1,...[.25,.5,.75,1].map(v=>Math.round(steps*v))])svg+=`<text x="${x(step)}" y="${h-7}" text-anchor="middle" font-size="10" fill="#8c9ba5">${step}</text>`;
  for(const m of ['B','C']){const values=state.index.loss[m],path=values.map((p,i)=>`${i?'L':'M'}${x(p.step).toFixed(1)},${y(p.loss_total).toFixed(1)}`).join(' ');svg+=`<path d="${path}" fill="none" stroke="${colors[m]}" stroke-width="1.6" opacity=".85"/>`;}
  $('lossChart').innerHTML=svg+'</svg>';
}

function drawCloud(){
  if(!state.scene)return;
  const canvas=$('cloud'),rect=canvas.getBoundingClientRect(),w=rect.width,h=rect.height,dpr=Math.min(devicePixelRatio||1,2);canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);
  const bg=ctx.createLinearGradient(0,0,w,h);bg.addColorStop(0,'#1c2c39');bg.addColorStop(1,'#101d29');ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);
  const cy=Math.cos(state.yaw),sy=Math.sin(state.yaw),cp=Math.cos(state.pitch),sp=Math.sin(state.pitch);
  const project=p=>{const q=p.map((v,i)=>(v-state.center[i])/state.scale);const xx=q[0]*cy+q[2]*sy,zz=-q[0]*sy+q[2]*cy,yy=q[1]*cp-zz*sp,z=q[1]*sp+zz*cp;if(z<-3.7)return null;const f=Math.min(w,h)*.9*state.zoom/(z+3.5);return [w/2+xx*f,h/2+yy*f,z,f];};
  const selected=state.pair?state.pair.split(':').map(Number):[],object=$('objectSelect').value;
  const points=state.cloud.map(p=>({p,q:project(p.slice(0,3))})).filter(x=>x.q&&x.q[0]>-5&&x.q[0]<w+5&&x.q[1]>-5&&x.q[1]<h+5).sort((a,b)=>b.q[2]-a.q[2]);
  for(const {p,q} of points){const n=node(p[6]),hit=selected.includes(p[6])||String(p[6])===object,c=$('rgbCloud').checked?p.slice(3,6):(n?.color??[70,86,98]);ctx.globalAlpha=selected.length?(hit?1:.19):(n?.9:.3);ctx.fillStyle=`rgb(${c})`;const size=hit?2.3:n?1.6:1.2;ctx.fillRect(q[0],q[1],size,size);}
  ctx.globalAlpha=1;
  const centers=new Map(state.scene.nodes.map(n=>[n.pred_id,project(n.bbox3d[0].map((v,i)=>(v+n.bbox3d[1][i])/2))]));
  if($('showBoxes').checked||selected.length){for(const n of state.scene.nodes){if(!$('showBoxes').checked&&!selected.includes(n.pred_id))continue;const corners=[];for(let i=0;i<8;i++)corners.push(project([n.bbox3d[i&1?1:0][0],n.bbox3d[i&2?1:0][1],n.bbox3d[i&4?1:0][2]]));ctx.strokeStyle=`rgba(${n.color},${selected.includes(n.pred_id)?.85:.22})`;ctx.lineWidth=selected.includes(n.pred_id)?1.2:.6;for(let i=0;i<8;i++)for(const bit of [1,2,4])if(!(i&bit)&&corners[i]&&corners[i|bit]){ctx.beginPath();ctx.moveTo(...corners[i].slice(0,2));ctx.lineTo(...corners[i|bit].slice(0,2));ctx.stroke();}}}
  let edges=state.layer==='GT'?Object.entries(state.truth).map(([key,predicate])=>({key,predicate})):Object.entries(state.predictions[state.layer]).filter(([,p])=>p.score>=state.threshold).map(([key,p])=>({key,predicate:p.predicate}));
  if(state.pair)edges=edges.filter(e=>e.key===state.pair);
  for(const e of edges){const [s,o]=e.key.split(':').map(Number),a=centers.get(s),b=centers.get(o);if(!a||!b)continue;const angle=Math.atan2(b[1]-a[1],b[0]-a[0]),tx=b[0]-9*Math.cos(angle),ty=b[1]-9*Math.sin(angle);ctx.strokeStyle=colors[state.layer];ctx.fillStyle=colors[state.layer];ctx.globalAlpha=state.pair?1:.5;ctx.lineWidth=state.pair?2.2:1.2;ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(tx,ty);ctx.stroke();ctx.beginPath();ctx.moveTo(tx,ty);ctx.lineTo(tx-7*Math.cos(angle-.45),ty-7*Math.sin(angle-.45));ctx.lineTo(tx-7*Math.cos(angle+.45),ty-7*Math.sin(angle+.45));ctx.fill();if(state.pair){ctx.globalAlpha=1;ctx.font='11px Segoe UI';ctx.fillText(e.predicate,(a[0]+b[0])/2+7,(a[1]+b[1])/2-8);}}
  ctx.globalAlpha=1;
  for(const n of state.scene.nodes){const q=centers.get(n.pred_id);if(!q)continue;const hit=selected.includes(n.pred_id);ctx.fillStyle=`rgb(${n.color})`;ctx.beginPath();ctx.arc(q[0],q[1],hit?5:3,0,Math.PI*2);ctx.fill();if(hit){ctx.strokeStyle='#e7f2fa';ctx.lineWidth=1.5;ctx.stroke();}if($('showLabels').checked||hit){ctx.font=hit?'bold 11px Segoe UI':'10px Segoe UI';const text=`#${n.pred_id} ${nodeName(state.scene,n.pred_id,state.layer)}`,tw=ctx.measureText(text).width;ctx.fillStyle='#14232bd9';ctx.fillRect(q[0]+5,q[1]-16,tw+7,16);ctx.fillStyle=hit?'#fff':'#c7d5de';ctx.fillText(text,q[0]+8,q[1]-4);}}
  $('cloudStatus').textContent=state.cloud.length?`${state.layer==='GT'?'GT 实例子图':state.layer+' 预测'} · ${edges.length} 条${state.pair?'选中':'显示'}关系`:'点云加载中 · 关系已载入';
}

function refreshThreshold(){state.threshold=Number($('threshold').value);$('thresholdValue').textContent=state.threshold.toFixed(2);renderCards();renderTable();drawCloud();}
function bind(){
  $('sceneSelect').addEventListener('change',e=>loadScene(e.target.value).catch(fail));
  $('layerSelect').addEventListener('change',e=>{state.layer=e.target.value;drawCloud();renderFrame();});
  for(const id of ['rgbCloud','showBoxes','showLabels'])$(id).addEventListener('change',drawCloud);
  $('showMask').addEventListener('change',renderFrame);$('threshold').addEventListener('input',refreshThreshold);
  for(const id of ['filterSelect','objectSelect','hideParts'])$(id).addEventListener('change',()=>{renderTable();renderFrame();drawCloud();});
  $('search').addEventListener('input',renderTable);
  $('clearSelection').addEventListener('click',()=>{state.pair=null;$('objectSelect').value='all';renderTable();renderFrame();renderDetail();drawCloud();});
  $('relations').addEventListener('click',e=>{const tr=e.target.closest('[data-pair]');if(tr)selectPair(tr.dataset.pair);});
  $('relations').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){const tr=e.target.closest('[data-pair]');if(tr){e.preventDefault();selectPair(tr.dataset.pair);}}});
  $('boxOverlay').addEventListener('click',e=>{const g=e.target.closest('[data-node]');if(g){$('objectSelect').value=g.dataset.node;renderTable();renderFrame();drawCloud();}});
  $('frameStrip').addEventListener('click',e=>{const b=e.target.closest('[data-frame]');if(b){state.frame=Number(b.dataset.frame);renderFrame();}});
  $('pairDetail').addEventListener('click',e=>{const b=e.target.closest('[data-evidence]');if(b){const index=state.scene.frames.findIndex(f=>String(f.id)===b.dataset.evidence);if(index>=0){state.frame=index;renderFrame();}}});
  $('resetCamera').addEventListener('click',()=>{state.yaw=.45;state.pitch=-.18;state.zoom=2.8;drawCloud();});
  const canvas=$('cloud');let drag=null,queued=false;
  const drawSoon=()=>{if(!queued){queued=true;requestAnimationFrame(()=>{queued=false;drawCloud();});}};
  canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);});
  canvas.addEventListener('pointermove',e=>{if(!drag)return;state.yaw+=(e.clientX-drag[0])*.008;state.pitch+=(e.clientY-drag[1])*.008;drag=[e.clientX,e.clientY];drawSoon();});
  for(const event of ['pointerup','pointercancel'])canvas.addEventListener(event,()=>drag=null);
  canvas.addEventListener('wheel',e=>{e.preventDefault();state.zoom=Math.max(.3,Math.min(6,state.zoom*Math.exp(-e.deltaY*.001)));drawSoon();},{passive:false});
  canvas.addEventListener('keydown',e=>{const steps={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,-.1],ArrowDown:[0,.1]};if(steps[e.key]){e.preventDefault();state.yaw+=steps[e.key][0];state.pitch+=steps[e.key][1];drawSoon();}if(['+','=','-'].includes(e.key)){e.preventDefault();state.zoom=Math.max(.3,Math.min(6,state.zoom*(e.key==='-'?.9:1.1)));drawSoon();}});
  new ResizeObserver(drawSoon).observe(canvas);
}

async function main(){
  state.index=await getJSON('data/index.json');
  if(!state.index.protocol.fixed_orientation)$('experimentScope').textContent='历史运行导出：每个场景的实际朝向、输入与标签来源见下方。主指标排除 same part，其余计数独立列出。';
  else if(state.index.protocol.train_scenes){const p=state.index.protocol;$('experimentScope').textContent=`3RScan 顺时针转正90°；MetaCam原方向。B/C仅用 ${p.train_scenes} 个公开训练场景训练 ${state.index.checks.steps} 步，${p.validation_scenes} 个固定公开验证场景及 ${p.external_scenes} 个实机场景仅评估。最终步检查点，不按验证结果选模。主指标排除 same part；8词候选保持不变。`;}
  if(state.index.summary?.validation){
    const summary=document.createElement('section');summary.className='input-sources';summary.id='validationSummary';
    summary.innerHTML='<h3>固定独立验证集汇总</h3><p>micro：合并关系条数；macro：各有标注场景召回的平均值。下面逐场景卡片显示当前选中的场景。</p>'+['A','B','C'].map(k=>{const s=state.index.summary.validation[k],m=s.semantic,part=s.same_part;const pct=x=>x==null?'—':(x*100).toFixed(1)+'%';return `<p><b>${k}</b> 语义关系：${m.hit}/${m.total} · micro ${pct(m.micro)} · macro ${pct(m.macro)}（${m.scored_scenes} 场景）；same part：${part.hit}/${part.total} · ${pct(part.micro)}</p>`;}).join('');
    $('experimentScope').after(summary);
  }
  if(state.index.object_decoder){const panel=document.createElement('section');panel.id='objectSummary';panel.className='input-sources';panel.innerHTML='<h3>固定验证集：物体分类与完整三元组</h3><p>复用原物体对齐投影的新增类别解码；未重训。完整三元组要求两端类别及关系均正确，固定实例ID匹配。</p>'+['A','B','C'].map(k=>{const s=state.index.summary.validation[k],o=s.objects,t=s.triplet_semantic;return `<p><b>${k}</b> 物体：${o.hit}/${o.total} · ${pct(o.micro)}（场景平均 ${pct(o.macro)}）；完整语义三元组：${t.hit}/${t.total} · ${pct(t.micro)}（场景平均 ${pct(t.macro)}）</p>`;}).join('');$('validationSummary').after(panel);}
  $('sceneSelect').innerHTML=state.index.scenes.map(s=>`<option value="${s.id}">${s.split==='external_diagnostic'?'实机外部评估':s.split==='validation'?'公开验证':'公开训练'} · ${s.id.startsWith('metacam_')?s.id.replace('metacam_',''):s.id.slice(0,8)}</option>`).join('');
  const checks=state.index.checks;
  $('verified').textContent=Object.entries(checks).filter(([k])=>k.startsWith('matched')||k==='both_reload_verified').every(([,v])=>v===true)?'✓ 同数据 · 同初值 · 同采样 · 重载验证通过':'对照条件尚未全部通过';
  $('methodContent').innerHTML=`<p><b>A</b>：发布权重直接推理，接入相同的数据与多视图聚合。<b>B</b>：原二维模型微调。<b>C</b>：同一模型加 17 维三维几何残差后微调。B/C 都是 ${checks.steps} 步，seed=${checks.seed}，关系部分 lr=${state.index.protocol.lr}，C 几何分支 lr=${state.index.protocol.geometry_lr}；DINO 冻结，保留原逐图损失。训练前重置随机数，校验共同参数初值和每一步选帧顺序。</p><p><b>主指标：语义正关系 Top-1</b>：排除 same part 后，在已标注正关系中最高分谓词正确的条数 / 全部此类标注条数；缺候选也在分母中。没有分数阈值，不是官方 SGDet R@K。<b>same part</b>单独统计，同一8词集合内取最高分，没有移除该候选词；含same part合计仅作兼容参考。<b>完整 GT 命中</b>：碎片映射回 GT 后按事实去重，任一碎片命中即可；不是官方 SGDet R@K。<b>当前阈值精确率</b>是命中条数 / 达阈值的可评分预测条数；召回分母为全部正关系（含same part）。实机未标注/未知对被排除。表格状态按显示阈值，主Top-1指标固定。</p><p>${esc(state.index.protocol.scope)}。${esc(state.index.protocol.coordinates)}。点云仅为显示采样，不改推理输入；所有模型共用实例、RGB、几何与 GT。${esc(state.index.protocol.score)}。单场景微调结果不代表整个 3DSSG 的泛化表现。</p><p>结果目录：<code>${esc(state.index.comparison_directory)}</code><br>训练仅使用转正后的公开训练场景，MetaCam标签仅用于外部评估。<br><b>词表核查</b>：same part 是 SceneGraphFusion/MonoSSG 官方处理的碎片关联扩展，不是原始物体间支持关系。RA默认35词及本地发布包19103项关系表均无该精确词条，但开放词表支持文本编码；B/C本轮使用原8词监督，不代表A已有可靠零样本能力。<br><a href="https://github.com/ShunChengWu/3DSSG/blob/main/data_processing/gen_data.py" target="_blank" rel="noreferrer">官方片段关系生成代码</a> · <a href="https://github.com/Maelic/RelateAnything/blob/main/relsgg/vocabulary.py" target="_blank" rel="noreferrer">RA官方默认词表</a></p>`;
  if(!state.index.protocol.fixed_orientation)$('methodContent').innerHTML=$('methodContent').innerHTML.replace('训练仅使用转正后的公开训练场景，MetaCam标签仅用于外部评估。','历史运行的训练与验证集合以结果目录中的 provenance.json 为准。');
  if(state.index.protocol.train_scenes>1)$('methodContent').innerHTML=$('methodContent').innerHTML.replace('单场景微调结果不代表整个 3DSSG 的泛化表现。','固定公开子集结果，不代表整个3DSSG基准；与旧实验相比，场景数量与预先规定的训练步数均有增加。训练与验证按官方房间/重扫描组隔离。');
  if(state.index.object_decoder)$('methodContent').insertAdjacentHTML('beforeend','<p><b>新增物体类别解码</b>：官方核心推理只输出关系，物体文本对齐用于训练。本适配复用既有subject/object投影，与同一20类文本做余弦/原温度评分，平均两个投影及实例可见帧logits后取最高类；无新增可学习参数，没有重训。对象使用既有关系流程的共视帧。未知GT不计分，词表外GT计未命中且单列；无预测不回填GT。完整三元组匹配固定实例ID并要求两端类别和关系均正确；same part单列，不是官方SGDet。GT和预测类别在节点表、图层与三元组列明确区分。</p>');
  bind();drawLoss();const first=state.index.scenes.find(s=>s.split==='validation')??state.index.scenes[0];$('sceneSelect').value=first.id;await loadScene(first.id);
  document.documentElement.dataset.ready='true';
}
main().catch(fail);
