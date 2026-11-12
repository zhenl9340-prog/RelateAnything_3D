import test from 'node:test';
import assert from 'node:assert/strict';
import { classifyPair, summarize, buildPairs, scoreGap } from './core.mjs';

test('unknown annotation pairs never count as false positives or precision negatives',()=>{
  const predictions={'1:2':{predicate:'standing on',score:.9},'2:1':{predicate:'standing on',score:.9},'8:9':{predicate:'standing on',score:.9}};
  const result=summarize({'1:2':'standing on'},predictions,.5,new Set(['1:2','2:1']));
  assert.equal(result.precision,.5);
  assert.equal(result.accepted,2);
  assert.equal(classifyPair(null,predictions['8:9'],.5,false),'unknown');
});

test('thresholded false negatives differ from uncovered candidates', () => {
  const p={predicate:'standing on',score:.4};
  assert.equal(classifyPair('standing on',p,.5),'miss');
  assert.equal(classifyPair('standing on',undefined,.5),'uncovered');
  assert.equal(classifyPair(null,undefined,.5),'uncovered');
  assert.equal(classifyPair('standing on',p,.3),'correct');
  assert.equal(classifyPair(null,p,.3),'false-positive');
  assert.equal(classifyPair('same part',p,.3),'wrong');
});
test('score difference uses all predicates and does not invent missing scores', () => {
  assert.equal(scoreGap(undefined,{predicate_scores:{a:.5}}),null);
  assert.equal(scoreGap({predicate_scores:{a:.25,b:.5}},{predicate_scores:{a:.5,b:.5}}),.25);
});
test('top1 recall remains independent of display threshold', () => {
  const truth={'7:42':'standing on','42:7':'same part'};
  const predictions={'7:42':{predicate:'standing on',score:.4}};
  assert.equal(summarize(truth,predictions,.5).top1Recall,.5);
  assert.equal(summarize(truth,predictions,.3).top1Recall,.5);
  assert.equal(summarize(truth,predictions,.5).recall,0);
  assert.equal(summarize(truth,predictions,.3).recall,.5);
  assert.deepEqual(buildPairs(truth,[predictions,{'99:7':{}}]),['7:42','42:7','99:7']);
});
