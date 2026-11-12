export function tripletStatus(subjectGT,predicateGT,objectGT,subjectPred,predicatePred,objectPred){
 if(subjectGT==null||objectGT==null||predicateGT==null)return 'unknown';
 if(subjectPred==null||objectPred==null||predicatePred==null)return 'uncovered';
 return subjectGT===subjectPred&&predicateGT===predicatePred&&objectGT===objectPred?'correct':'wrong';
}
