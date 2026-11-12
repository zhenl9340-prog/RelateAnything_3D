export const keyOf = (s, o) => `${s}:${o}`;
export function scoreGap(a, b) {
  if (!a || !b) return null;
  return Math.max(0, ...Object.keys(a.predicate_scores).map(p=>Math.abs(a.predicate_scores[p]-b.predicate_scores[p])));
}
export function classifyPair(gt, prediction, threshold, known=true) {
  if (!known) return 'unknown';
  if (!prediction) return 'uncovered';
  if (prediction.score < threshold) return gt ? 'miss' : 'background';
  if (!gt) return 'false-positive';
  return gt === prediction.predicate ? 'correct' : 'wrong';
}
export function summarize(truth, predictions, threshold, knownPairs=null) {
  const positives=Object.keys(truth).length;
  let top1=0, hits=0, accepted=0;
  for (const [key,p] of Object.entries(predictions)) {
    if (knownPairs && !knownPairs.has(key)) continue;
    const hit=truth[key] === p.predicate;
    if (hit) top1++;
    if (p.score >= threshold) { accepted++; if (hit) hits++; }
  }
  return {top1Recall: positives ? top1/positives : null,
    recall: positives ? hits/positives : null, precision: accepted ? hits/accepted : null,
    accepted, hits, positives};
}
export function buildPairs(truth, predictions) {
  return [...new Set([...Object.keys(truth), ...predictions.flatMap(p=>Object.keys(p))])]
    .sort((a,b)=>{const [as,ao]=a.split(':').map(Number),[bs,bo]=b.split(':').map(Number); return as-bs||ao-bo;});
}
