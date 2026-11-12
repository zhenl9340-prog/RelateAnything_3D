const {chromium}=require('C:/Users/lingzhen/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
(async()=>{
 const out=path.resolve(__dirname,'../reports/multiscene-20261030-01');fs.mkdirSync(out,{recursive:true});
 const browser=await chromium.launch({headless:true,channel:'msedge'});
 try{
  const page=await browser.newPage({viewport:{width:1560,height:1150}}),errors=[],checks=[],validation={A:[],B:[],C:[]};
  page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  const base='http://127.0.0.1:18787/multiscene/';
  assert.equal((await page.goto(base,{waitUntil:'networkidle'})).status(),200);
  await page.waitForSelector('html[data-ready="true"]');
  const index=await (await page.request.get(base+'data/index.json')).json();assert.equal(index.scenes.length,46);assert.equal(index.protocol.fixed_orientation,true);
  assert.ok(!(await page.locator('#experimentScope').textContent()).includes('历史运行导出'));assert.equal(index.protocol.train_scenes,32);assert.equal(index.protocol.validation_scenes,10);assert.ok((await page.locator('#experimentScope').textContent()).includes('1600'));assert.ok((await page.locator('#validationSummary').textContent()).includes('micro'));assert.ok((await page.locator('#lossChart svg').getAttribute('aria-label')).includes('1600'));
  for(const entry of index.scenes){
   const scene=await (await page.request.get(base+entry.file)).json();
   await page.locator('#sceneSelect').selectOption(entry.id);await page.waitForSelector(`html[data-scene-ready="${entry.id}"]`);
   await page.waitForFunction(()=>document.querySelector('#frameImage').complete&&document.querySelector('#frameImage').naturalWidth>0);
   assert.equal(await page.locator('.model-card').count(),3);
   for(const [i,k] of ['A','B','C'].entries()){
    const predictions=new Map(scene.models[k].predictions.map(r=>[`${r.subject_id}:${r.object_id}`,r.predicate]));
    const truth=scene.relationships.filter(r=>r[2]!=='none'&&r[2]!=='same part');
    const hit=truth.filter(([s,o,p])=>predictions.get(`${s}:${o}`)===p).length;
    const text=await page.locator('.count-main').nth(i).textContent();assert.match(text,new RegExp(`命中 ${hit} / 标注 ${truth.length} 条`));
    if(entry.split==='validation')validation[k].push({hit,total:truth.length});
   }
   assert.ok((await page.locator('#inputSources').textContent()).includes('IGGT'));
   const dimensions=await page.locator('#frameImage').evaluate(e=>[e.naturalWidth,e.naturalHeight]);
   assert.deepEqual(dimensions,[scene.frames[0].width,scene.frames[0].height]);
   if(entry.split!=='external_diagnostic'){assert.ok(dimensions[0]<dimensions[1]);assert.ok((await page.locator('#frameTitle').textContent()).includes('已顺时针转正90'))}
   else{assert.equal(dimensions[0],dimensions[1]);assert.ok((await page.locator('#frameTitle').textContent()).includes('原方向'));}
   const metricBefore=await page.locator('.big-number b').allTextContents();
   await page.locator('#threshold').evaluate(e=>{e.value='.2';e.dispatchEvent(new Event('input',{bubbles:true}))});
   assert.deepEqual(await page.locator('.big-number b').allTextContents(),metricBefore);
   if(await page.locator('#relations tr[data-pair]').count()){await page.locator('#relations tr[data-pair]').first().click();assert.equal(await page.locator('.score-row').count(),9);}
   const button=page.locator('[data-evidence]').last();
   if(await button.count()){const id=await button.getAttribute('data-evidence');await button.click();assert.ok((await page.locator('#frameTitle').textContent()).includes(id));}
   await page.locator('#showMask').check();assert.equal(await page.locator('#maskImage').isVisible(),true);
   if(entry.id==='metacam_meeting'){
    assert.ok((await page.locator('#inputSources').textContent()).includes('8条用户确认'));
    await page.locator('#filterSelect').selectOption('all');await page.locator('#hideParts').uncheck();
    assert.ok(await page.locator('.status.unknown').count()>0);
    await page.screenshot({path:path.join(out,'metacam.png'),fullPage:true});
   }
   if(entry.id.startsWith('0ad2d386'))await page.screenshot({path:path.join(out,'validation.png'),fullPage:true});
   checks.push(entry.id+': counts/source/orientation/threshold/evidence/masks');
  }
  for(const k of ['A','B','C']){const rows=validation[k],hit=rows.reduce((n,r)=>n+r.hit,0),total=rows.reduce((n,r)=>n+r.total,0),scored=rows.filter(r=>r.total);const result=index.summary.validation[k].semantic;assert.equal(result.hit,hit);assert.equal(result.total,total);assert.equal(result.micro,hit/total);assert.ok(Math.abs(result.macro-scored.reduce((n,r)=>n+r.hit/r.total,0)/scored.length)<1e-12);assert.ok((await page.locator('#validationSummary').textContent()).includes(`${hit}/${total}`));}
  checks.push('independent validation micro/macro recomputation');
  await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(out,'mobile.png'),fullPage:true});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);checks.push('mobile width / no browser errors');
  fs.writeFileSync(path.join(out,'browser-check.json'),JSON.stringify({passed:true,checks,errors},null,2));console.log(JSON.stringify({passed:true,checks}));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
