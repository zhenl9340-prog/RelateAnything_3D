const $=id=>document.getElementById(id), angles=[0,90,-90];
const names=['原始方向','顺时针 90°','逆时针 90°'];
const pct=x=>x==null?'—':`${(100*x).toFixed(1)}%`;
const label=s=>s.scene_id.startsWith('metacam_')?s.scene_id.replace('metacam_','MetaCam · '):`3RScan · ${s.split==='train'?'原训练场景':'原验证场景'} · ${s.scene_id.slice(0,8)}`;
let data, scene, selected=null, image=null, imageGeneration=0;
function el(tag,text,cls){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e;}
function stat(title,value,detail){const n=el('div',null,'stat');n.append(el('span',title),el('strong',value),el('small',detail));return n;}
function predictionMaps(){return angles.map(a=>new Map(scene.angles[a].candidate_edges.map(r=>[`${r.subject_id}/${r.object_id}`,r])));}
function renderTable(){
 const maps=predictionMaps(), truths=new Map(scene.relationships.map(([s,o,p])=>[`${s}/${o}`,p]));
 const keys=new Set([...truths.keys(),...maps.flatMap(m=>[...m.keys()])]);
 const nodeNames=new Map(scene.nodes.map(n=>[n.pred_id,n.display_label||n.label]));
 const rows=[...keys].filter(k=>$('filter').value==='positive'?truths.has(k)&&truths.get(k)!=='none':$('filter').value==='changed'?new Set(maps.map(m=>m.get(k)?.predicate||'缺失')).size>1:true);
 $('pairs').replaceChildren();
 for(const k of rows){const [s,o]=k.split('/').map(Number), truth=truths.get(k), tr=el('tr');tr.dataset.pair=k;if(selected===k)tr.className='selected';
  tr.append(el('td',`#${s} ${nodeNames.get(s)||'无标注'} → #${o} ${nodeNames.get(o)||'无标注'}`),el('td',truth??'未知 / 未标注'));
  maps.forEach(m=>{const p=m.get(k);tr.append(el('td',p?`${p.predicate} · ${p.score.toFixed(3)}`:'未覆盖',!p?'missing':truth&&truth!=='none'?(p.predicate===truth?'correct':'incorrect'):''));});
  const evidence=[...new Set(maps.flatMap(m=>m.get(k)?.evidence_view_ids||[]))],td=el('td'),button=el('button',evidence.length?`查看证据 (${evidence.length})`:'无共视候选');button.disabled=!evidence.length;
  button.onclick=e=>{e.stopPropagation();selected=k;const i=scene.frames.findIndex(f=>evidence.includes(f.view_id));if(i>=0){$('frame').value=String(i);loadImage();}renderTable();draw();};td.append(button);tr.append(td);
  tr.onclick=()=>{selected=k;renderTable();draw();};$('pairs').append(tr);
 }
 $('count').textContent=`显示 ${rows.length} 对；预测是否变化包含候选缺失变化。分数为全部证据帧融合，不是当前单帧得分。`;
}
function draw(){if(!image)return;const frame=scene.frames[+$('frame').value];if(!frame)return;
 angles.forEach((a,i)=>{const canvas=$(`canvas${i}`),ctx=canvas.getContext('2d'),size=448;ctx.clearRect(0,0,size,size);ctx.save();ctx.translate(size/2,size/2);ctx.rotate(a*Math.PI/180);ctx.drawImage(image,-size/2,-size/2,size,size);ctx.restore();
 frame.ids.forEach((id,j)=>{if(!$('allBoxes').checked&&!(selected||'').split('/').map(Number).includes(id))return;let [cx,cy,w,h]=frame.boxes[j];if(a===90)[cx,cy,w,h]=[1-cy,cx,h,w];if(a===-90)[cx,cy,w,h]=[cy,1-cx,h,w];
 const x=(cx-w/2)*size,y=(cy-h/2)*size;ctx.strokeStyle=id===Number(selected?.split('/')[0])?'#ffbd69':'#63e4d1';ctx.lineWidth=2;ctx.strokeRect(x,y,w*size,h*size);ctx.font='bold 13px sans-serif';ctx.fillStyle='#102328';ctx.fillRect(x,Math.max(0,y-19),35,19);ctx.fillStyle='#fff';ctx.fillText(`#${id}`,x+3,Math.max(14,y-5));});
 });document.documentElement.dataset.frameReady=String($('frame').value);
}
function loadImage(){const generation=++imageGeneration;image=null;document.documentElement.dataset.frameReady='loading';const im=new Image();im.onload=()=>{if(generation===imageGeneration){image=im;draw();}};im.onerror=()=>{$('error').textContent='读取输入图像失败';};im.src=`${scene.scene_id}/frames/${scene.frames[+$('frame').value].image}`;}
function renderScene(){scene=data.scenes[+$('scene').value];selected=null;const v=scene.visibility, real=!!scene.annotation;
 $('scope').textContent=real?'外部实机诊断 · 沿用保存的 IGGT 重建与选帧；只对显式标签评分。辅助视觉草稿与用户确认子集分开报告。':'公开数据复现 · 沿用先前 GT 筛选后的实例子图；0° 已核验与之前 A 的分数一致。';
 $('coverage').replaceChildren(stat('有效输入帧 / 实例',`${v.views} / ${v.input_nodes}`,'不是完整房间所有物体的数量'),stat('正关系共同可见率',pct(v.positive_coview_coverage),`${v.positive_pairs} 对已标注正关系；共视不保证接触可见`),stat(real?'触及画面边界的框':'当前整场景 GT 可达上限',real?pct(v.edge_touching_fraction):pct(v.full_gt_coview_ceiling),real?'边界截断风险代理，不等于真实遮挡率':`${v.full_gt_coview_reachable_facts} / ${v.full_gt_semantic_facts} 条 GT 语义事实；限制来自当前实例和共视`),stat('面积小于画面 1% 的框',pct(v.tiny_roi_fraction),`${v.roi_count} 个实例-帧框；触边比例 ${pct(v.edge_touching_fraction)}`));
 $('angles').replaceChildren();angles.forEach((a,i)=>{const m=scene.angles[a].metrics,main=real?m.reviewed:m,card=el('article',null,'angle');card.append(el('h2',names[i]),el('span',pct(main.positive_R_at_1),'recall'),el('div',`正关系 R@1${real?` · ${main.top1_hits}/${main.positive_pairs}`:''}`,'metricline'));const canvas=el('canvas');canvas.id=`canvas${i}`;canvas.width=canvas.height=448;canvas.setAttribute('aria-label',`${names[i]}模型输入与实例框`);card.append(canvas);
 card.append(el('div',real?`用户确认子集：${m.user_approved.positive_pairs?`${pct(m.user_approved.positive_R_at_1)}（${m.user_approved.top1_hits}/${m.user_approved.positive_pairs}）`:'无已确认正关系，当前为草稿诊断'}`:`排除 same part：${pct(m.semantic_R_at_1)}；完整 GT：${pct(m.unique_GT_semantic_any_fragment_recall)}`,'metricline'),el('div',`候选正关系覆盖：${pct(main.candidate_positive_recall)} · 候选对 ${scene.angles[a].candidate_edges.length}`,'metricline'));$('angles').append(card);});
 $('frame').replaceChildren(...scene.frames.map((f,i)=>{const o=el('option',`${i+1} · ${f.view_id}`);o.value=i;return o;}));$('frame').value='0';
 $('provenance').textContent=JSON.stringify({model:data.model,checkpoint:data.checkpoint,rotation:data.rotation,predicates:data.predicates,candidate_budgets:data.candidate_budgets,input_scope:scene.input_scope,candidate_sets_identical_across_angles:scene.candidate_sets_identical_across_angles,baseline_max_score_delta:scene.baseline_max_score_delta,annotation_source:real?'RGB2SSG/metacam_sg_comparison/multiscene_20261026/dataset_v1/'+scene.scene_id.replace('metacam_','')+'/annotation.json':null},null,2);
 renderTable();loadImage();document.documentElement.dataset.sceneReady=scene.scene_id;
}
try{const response=await fetch('data.json');if(!response.ok)throw Error(`HTTP ${response.status}`);data=await response.json();$('scene').replaceChildren(...data.scenes.map((s,i)=>{const o=el('option',label(s));o.value=i;return o;}));$('scene').onchange=renderScene;$('frame').onchange=loadImage;$('allBoxes').onchange=draw;$('filter').onchange=renderTable;renderScene();document.documentElement.dataset.ready='true';}catch(e){$('error').textContent=`诊断数据加载失败：${e.message}`;throw e;}
