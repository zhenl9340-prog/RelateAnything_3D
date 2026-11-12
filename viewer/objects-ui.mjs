const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=x=>x==null?'—':(100*x).toFixed(1)+'%';
export const hasObjects=scene=>!!scene?.models?.A?.objects;
export function nodeName(scene,id,model='GT'){
 const n=scene.nodes.find(n=>n.pred_id===Number(id));
 if(!hasObjects(scene))return n?.label??'instance';
 return model==='GT'?`GT:${n?.gt_label??'未知'}`:`${model}预测:${scene.models[model].objects[id]?.pred_label??'未覆盖'}`;
}
export function objectCards(metrics){
 if(!metrics)return '';
 const o=metrics.objects,t=metrics.triplet_semantic;
 return `<div class="object-count">物体分类：<b>${o.hit}/${o.total} · ${pct(o.recall)}</b><small>未知GT ${o.unknown_gt} 个不计分；词表外 ${o.oov_gt} 个计未命中</small></div><div class="triplet-count">完整语义三元组：<b>${t.hit}/${t.total} · ${pct(t.recall)}</b><small>两端类别和关系均正确；未知端点排除 ${t.excluded_unknown_gt} 条</small></div><div class="metric-line">same part 三元组：${metrics.triplet_same_part.hit}/${metrics.triplet_same_part.total} · ${pct(metrics.triplet_same_part.recall)}</div><div class="metric-line">完整GT三元组去重：${metrics.full_gt_triplet.hit}/${metrics.full_gt_triplet.total} · ${pct(metrics.full_gt_triplet.recall)}</div>`;
}
export function renderObjectTable(scene){
 let panel=document.getElementById('objectPanel');
 if(!hasObjects(scene)){if(panel)panel.hidden=true;return;}
 if(!panel){panel=document.createElement('section');panel.id='objectPanel';panel.className='panel object-panel';document.getElementById('modelCards').after(panel);}
 panel.hidden=false;
 panel.innerHTML='<div class="panel-head"><div><h2>物体类别：预测与参考标注</h2><p>IGGT实例ID固定；GT是参考标注，A/B/C为模型预测。分数为20类内相对分数，未校准。</p></div></div><div class="table-scroll"><table><thead><tr><th>实例ID</th><th>GT类别 / 参考标注</th><th>A预测</th><th>B预测</th><th>C预测</th></tr></thead><tbody>'+scene.nodes.map(n=>`<tr data-object="${n.pred_id}"><td>#${n.pred_id}</td><td>${esc(n.gt_label??'未知 / 不计分')}${n.gt_label&&!scene.object_classes.includes(n.gt_label)?' <small>（词表外）</small>':''}</td>${['A','B','C'].map(k=>{const p=scene.models[k].objects[n.pred_id],status=n.gt_label==null?'unknown':p?.pred_label===n.gt_label?'correct':'wrong';return `<td data-object-model="${k}"><b>${esc(p?.pred_label??'未覆盖')}</b><div class="cell-meta"><span class="status ${status}">${n.gt_label==null?'GT未知':status==='correct'?'类别正确':'类别错误'}</span>${p?`<span>${p.score.toFixed(3)}</span><span>${p.evidence_view_ids.length}帧</span>`:''}</div></td>`;}).join('')}</tr>`).join('')+'</tbody></table></div>';
}
