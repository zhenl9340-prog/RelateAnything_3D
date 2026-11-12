const {chromium}=require('C:/Users/lingzhen/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
(async()=>{
 const out=path.resolve(__dirname,'../reports/objects-20261030-01');fs.mkdirSync(out,{recursive:true});
 const browser=await chromium.launch({headless:true,channel:'msedge'});
 try{
  const page=await browser.newPage({viewport:{width:1560,height:1100}}),errors=[],checks=[],val={A:[],B:[],C:[]};
  page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  const base='http://127.0.0.1:18787/objects/';
  assert.equal((await page.goto(base,{waitUntil:'networkidle'})).status(),200);await page.waitForSelector('html[data-ready="true"]');
  const index=await (await page.request.get(base+'data/index.json')).json();assert.equal(index.scenes.length,46);
  assert.equal(index.protocol.train_scenes,32);assert.equal(index.protocol.validation_scenes,10);
  for(const entry of index.scenes){
   const scene=await (await page.request.get(base+entry.file)).json();
   const previous=await (await page.request.get('http://127.0.0.1:18787/multiscene/'+entry.file)).json();
   await page.locator('#sceneSelect').selectOption(entry.id);await page.waitForSelector(`html[data-scene-ready="${entry.id}"]`);
   assert.equal(await page.locator('#objectPanel tbody tr').count(),scene.nodes.length);
   const gt=new Map(scene.nodes.map(n=>[n.pred_id,n.gt_label]));
   for(const [i,k] of ['A','B','C'].entries()){
    const data=scene.models[k],pred=data.objects;
    assert.deepEqual(data.predictions,previous.models[k].predictions);assert.deepEqual(data.counts,previous.models[k].counts);
    for(const [id,p] of Object.entries(pred)){
     assert.equal(p.pred_label,scene.object_classes[p.logits.indexOf(Math.max(...p.logits))]);
     const label=await page.locator(`#objectPanel tr[data-object="${id}"] td[data-object-model="${k}"] b`).textContent();assert.equal(label,p.pred_label);
    }
    const known=scene.nodes.filter(n=>n.gt_label!=null),oh=known.filter(n=>pred[n.pred_id]?.pred_label===n.gt_label).length;
    assert.equal(data.object_metrics.objects.hit,oh);assert.equal(data.object_metrics.objects.total,known.length);
    assert.ok((await page.locator('.object-count').nth(i).textContent()).includes(`${oh}/${known.length}`));
    const truth=scene.relationships.filter(([s,o,p])=>p!=='none'&&p!=='same part'&&p!=null&&gt.get(s)!=null&&gt.get(o)!=null);
    const edges=new Map(data.predictions.map(e=>[`${e.subject_id}:${e.object_id}`,e.predicate]));
    const th=truth.filter(([s,o,p])=>edges.get(`${s}:${o}`)===p&&pred[s]?.pred_label===gt.get(s)&&pred[o]?.pred_label===gt.get(o)).length;
    assert.equal(data.object_metrics.triplet_semantic.hit,th);assert.equal(data.object_metrics.triplet_semantic.total,truth.length);
    assert.ok((await page.locator('.triplet-count').nth(i).textContent()).includes(`${th}/${truth.length}`));
    if(entry.split==='validation')val[k].push({objects:{hit:oh,total:known.length},triplet_semantic:{hit:th,total:truth.length}});
   }
   for(const model of ['A','GT','C']){await page.locator('#layerSelect').selectOption(model);const text=await page.locator('#boxOverlay').textContent();assert.ok(text.includes(model==='GT'?'GT:':model+'预测:'));}
   const before=await page.locator('.object-count,.triplet-count').allTextContents();
   await page.locator('#threshold').evaluate(e=>{e.value='.1';e.dispatchEvent(new Event('input',{bubbles:true}))});
   assert.deepEqual(await page.locator('.object-count,.triplet-count').allTextContents(),before);
   await page.waitForFunction(()=>document.querySelector('#frameImage').complete&&document.querySelector('#frameImage').naturalWidth>0);
   if(entry.id.startsWith('0ad2d386'))await page.screenshot({path:path.join(out,'validation.png'),fullPage:true});
   if(entry.id==='metacam_meeting'){assert.ok((await page.locator('#objectPanel').textContent()).includes('词表外'));await page.screenshot({path:path.join(out,'metacam.png'),fullPage:true});}
   checks.push(entry.id+': independent object/triplet counts, unchanged relations, GT/predicted labels, layer switch');
  }
  for(const k of ['A','B','C'])for(const metric of ['objects','triplet_semantic']){
   const rows=val[k].map(v=>v[metric]),hit=rows.reduce((a,r)=>a+r.hit,0),total=rows.reduce((a,r)=>a+r.total,0),scored=rows.filter(r=>r.total),s=index.summary.validation[k][metric];
   assert.equal(s.hit,hit);assert.equal(s.total,total);assert.equal(s.micro,hit/total);assert.ok(Math.abs(s.macro-scored.reduce((a,r)=>a+r.hit/r.total,0)/scored.length)<1e-12);
   assert.ok((await page.locator('#objectSummary').textContent()).includes(`${hit}/${total}`));
  }
  await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(out,'mobile.png'),fullPage:true});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));assert.deepEqual(errors,[]);
  checks.push('micro/macro independently recomputed; mobile and browser errors');
  fs.writeFileSync(path.join(out,'browser-check.json'),JSON.stringify({passed:true,checks,errors},null,2));console.log(JSON.stringify({passed:true,scenes:index.scenes.length,checks:checks.length}));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
