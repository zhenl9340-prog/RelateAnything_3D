import test from 'node:test';
import assert from 'node:assert/strict';
import {tripletStatus} from './objects-core.mjs';
test('correct predicate is insufficient when either object class is wrong',()=>{
 assert.equal(tripletStatus('chair','on','table','chair','on','chair'),'wrong');
 assert.equal(tripletStatus('chair','on','table','chair','on','table'),'correct');
 assert.equal(tripletStatus(null,'on','table','chair','on','table'),'unknown');
 assert.equal(tripletStatus('chair','on','table',null,'on','table'),'uncovered');
 assert.equal(tripletStatus('chair',null,'table','chair','on','table'),'unknown');
});
