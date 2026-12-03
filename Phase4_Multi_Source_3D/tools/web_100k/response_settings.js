// Viewer-only strengths: no dataset writes, no source-coordinate input.
export function validStrengths(values,k){return Array.isArray(values)&&values.length===k&&values.every(v=>typeof v==='number'&&Number.isFinite(v)&&v>0&&v<1);}
export function demoStrengths(sceneId,k,seed=0){
  return Array.from({length:k},(_,j)=>{
    let h=2166136261;for(const c of String(seed)+'|'+sceneId+'|'+j){h=Math.imul(h^c.charCodeAt(0),16777619)>>>0;}
    h^=h>>>16;h=Math.imul(h,0x7feb352d)>>>0;h^=h>>>15;
    return ((h>>>0)%999+1)/1000;
  });
}
function key(root,sceneId){return 'rind3d.viewer.strengths.v1:'+root+':'+sceneId;}
export function readStrengths(storage,root,sceneId,k,seed=0){
  try{const values=JSON.parse(storage.getItem(key(root,sceneId)));if(validStrengths(values,k))return values;}catch{}
  return demoStrengths(sceneId,k,seed);
}
export function saveStrengths(storage,root,sceneId,values){
  if(!validStrengths(values,values.length))throw new Error('每源强度必须严格在 0 与 1 之间');
  try{storage.setItem(key(root,sceneId),JSON.stringify(values));return true;}catch{return false;}
}
