const {chromium}=require('C:/Users/lingzhen/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
(async()=>{
 const out=path.resolve(__dirname,'../reports/orientation-20261029-01');fs.mkdirSync(out,{recursive:true});
 const browser=await chromium.launch({headless:true,channel:'msedge'});
 try{
  const page=await browser.newPage({viewport:{width:1500,height:1150}}),errors=[];
  page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  assert.equal((await page.goto('http://127.0.0.1:18787/orientation/',{waitUntil:'networkidle'})).status(),200);
  await page.waitForSelector('html[data-ready="true"][data-frame-ready="0"]');
  assert.equal(await page.locator('#scene option').count(),6);assert.equal(await page.locator('.angle canvas').count(),3);
  assert.equal(await page.locator('#pairs tr').count(),10);
  await page.locator('#allBoxes').check();await page.screenshot({path:path.join(out,'public-val.png'),fullPage:true});
  await page.locator('#pairs tr').first().click();assert.equal(await page.locator('#pairs tr.selected').count(),1);
  await page.locator('#pairs tr.selected button').click();await page.waitForFunction(()=>document.documentElement.dataset.frameReady!=='loading');
  await page.locator('#filter').selectOption('all');assert.ok(await page.locator('#pairs tr').count()>=40);
  await page.locator('#scene').selectOption('1');await page.waitForSelector('html[data-scene-ready^="0cac"][data-frame-ready="0"]');
  await page.screenshot({path:path.join(out,'public-train.png'),fullPage:true});
  await page.locator('#scene').selectOption('2');await page.waitForSelector('html[data-scene-ready="metacam_meeting"][data-frame-ready="0"]');
  await page.locator('#filter').selectOption('positive');assert.equal(await page.locator('#pairs tr').count(),11);
  assert.ok((await page.locator('.angle').first().textContent()).includes('/8'));
  const metrics=await page.locator('.recall').allTextContents();await page.locator('#frame').selectOption('7');
  await page.waitForSelector('html[data-frame-ready="7"]');assert.deepEqual(await page.locator('.recall').allTextContents(),metrics);
  await page.screenshot({path:path.join(out,'metacam-meeting.png'),fullPage:true});
  for(const [index,name] of [[3,'conference_a'],[4,'conference_b'],[5,'robot_lobby']]){
   await page.locator('#scene').selectOption(String(index));await page.waitForSelector(`html[data-scene-ready="metacam_${name}"][data-frame-ready="0"]`);
   assert.ok((await page.locator('.angle').first().textContent()).includes('无已确认正关系'));
  }
  await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(out,'mobile.png'),fullPage:true});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));assert.deepEqual(errors,[]);
  await page.goto('http://127.0.0.1:18787');assert.equal(await page.locator('a[href="orientation/"]').count(),1);
  fs.writeFileSync(path.join(out,'browser-check.json'),JSON.stringify({passed:true,errors},null,2));console.log('Diagnostic browser checks passed');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
