import * as THREE from 'three';
import { OrbitControls } from '/vendor/OrbitControls.js';
import { validStrengths, demoStrengths, readStrengths, saveStrengths } from '/response_settings.js';

const $ = id => document.getElementById(id);
const state = {catalog:null, info:null, posterior:null, posteriors:[], posteriorKey:null, strengths:[], components:null, componentToken:0, volume:null, token:0, sliceTokens:{}, timers:{}};
let storage={getItem:()=>null,setItem:()=>{}};try{storage=window.localStorage;}catch{}
const planes = ['xy','xz','yz'];
const initialLocation=new URLSearchParams(window.location.search);
const status = (message, error=false) => { $('status').textContent=message; $('status').className=error?'error':''; };
async function api(path, params={}) {
  const response=await fetch('/api/'+path+'?'+new URLSearchParams(params));
  const data=await response.json();
  if(!response.ok) throw new Error(data.error || response.statusText);
  return data;
}
function option(select,value,text) {const item=document.createElement('option');item.value=value;item.textContent=text;select.append(item);}
function empty(group) {
  for(const child of [...group.children]){
    child.traverse(item=>{item.geometry?.dispose();const m=item.material;(Array.isArray(m)?m:[m]).forEach(x=>{x?.map?.dispose();x?.dispose();});});
    group.remove(child);
  }
}
const objects=new THREE.Group(), sources=new THREE.Group(), windows=new THREE.Group(), probability=new THREE.Group();
const localBlocks=new THREE.Group(), localAxes=new THREE.Group();
const clipPlane=new THREE.Plane(new THREE.Vector3(0,0,-1),1);
let fullView, localView;
function createView(id, background, dark=false) {
  const host=$(id), renderer=new THREE.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setClearColor(background);renderer.localClippingEnabled=true;
  host.append(renderer.domElement);
  const world=new THREE.Scene(), camera=new THREE.PerspectiveCamera(42,1,.0005,30);
  camera.up.set(0,0,1);
  const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;controls.minDistance=.012;
  const view={renderer,world,camera,controls,queued:false};
  view.draw=()=>{if(view.queued)return;view.queued=true;requestAnimationFrame(()=>{view.queued=false;controls.update();renderer.render(world,camera);});};
  controls.addEventListener('change',view.draw);
  const cube=new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1,1,1)),new THREE.LineBasicMaterial({color:dark?0x39b7cc:0xa7b9c7}));
  cube.position.set(.5,.5,.5);world.add(cube,new THREE.AxesHelper(1.08));
  const grid=new THREE.GridHelper(1,10,dark?0x425b70:0xb8c8d4,dark?0x253747:0xdae3eb);
  grid.rotation.x=Math.PI/2;grid.position.set(.5,.5,0);world.add(grid);
  view.reset=()=>{camera.position.set(1.9,-1.8,1.5);controls.target.set(.5,.5,.5);controls.update();view.draw();};
  new ResizeObserver(()=>{const rect=host.getBoundingClientRect();if(!rect.width||!rect.height)return;renderer.setSize(rect.width,rect.height);camera.aspect=rect.width/rect.height;camera.updateProjectionMatrix();view.draw();}).observe(host);
  view.reset();return view;
}
function init3d() {
  fullView=createView('viewport',0xf1f5f8);
  fullView.world.add(objects,sources,windows,probability);
  fullView.world.add(new THREE.HemisphereLight(0xffffff,0x8b9aab,2.7));
  const lamp=new THREE.DirectionalLight(0xffffff,2);lamp.position.set(2,-3,4);fullView.world.add(lamp);
}
function initLocal3d() {
  localView=createView('local-viewport',0x111b2b,true);localView.world.add(localBlocks,localAxes);
  localView.world.add(new THREE.HemisphereLight(0xffffff,0x7e96b0,2));
  const lamp=new THREE.DirectionalLight(0xffffff,2);lamp.position.set(2,-3,4);localView.world.add(lamp);
}
function drawViews(){fullView?.draw();localView?.draw();}
function sourceColor(j){return new THREE.Color().setHSL((j*.22+.03)%1,.8,.52);}
function responseParams(){return $('response-mode').value==='weighted'?{strengths:state.strengths.join(',')}:{};}
function activeStrengths(){return $('response-mode').value==='weighted'?state.strengths:Array(state.info.k).fill(1);}
function updateSourceNames(){
  if(!state.info)return;const weights=activeStrengths();
  for(const item of $('source').options){const j=Number(item.value);item.textContent=j<0?($('response-mode').value==='weighted'?'总响应 Σ aⱼVⱼ':'总响应（可见源数量）'):'源 '+(j+1)+' · '+($('response-mode').value==='weighted'?'a=':'单位强度 ')+weights[j];}
  $('response-note').textContent=$('response-mode').value==='weighted'?'加权响应：y=Σ aⱼVⱼ。强度为本浏览器设置，不是数据集真值；所有视窗共享，障碍物单独屏蔽。':'原始二值通道：Vⱼ∈{0,1}；单位强度总和表示可见源数量。';
}
function paintStrengths(){
  $('strength-inputs').replaceChildren();const enabled=$('response-mode').value==='weighted';
  state.strengths.forEach((value,j)=>{
    const row=document.createElement('label');row.className='strength-row';const name=document.createElement('span');name.textContent='源 '+(j+1);name.style.color=sourceColor(j).multiplyScalar(.45).getStyle();
    const input=document.createElement('input');input.type='number';input.min='0';input.max='1';input.step='any';input.value=enabled?value:1;input.disabled=!enabled;input.setAttribute('aria-label','源 '+(j+1)+' 强度');
    input.oninput=()=>{const values=[...$('strength-inputs').querySelectorAll('input')].map(x=>Number(x.value));
      if(!validStrengths(values,state.info.k)){$('strength-note').classList.add('error-note');$('strength-note').textContent='每个强度必须严格在 0 和 1 之间。';return;}
      $('strength-note').classList.remove('error-note');$('strength-note').textContent='当前为可视化设置，不是数据集真值。同一场景所有视窗共用，保存在本浏览器。';
      state.strengths=values;saveStrengths(storage,state.catalog.root,state.info.scene_id,values);updateSourceNames();
      clearTimeout(state.timers.strengths);++state.token;state.timers.strengths=setTimeout(()=>loadObservation(false).catch(e=>status(e.message,true)),300);
    };row.append(name,input);$('strength-inputs').append(row);
  });updateSourceNames();
}
function renderScene(info) {
  empty(objects);empty(sources);empty(windows);empty(probability);
  const N=info.resolution;
  for(const body of info.obstacles){
    const vertices=new Float32Array(body.faces.flatMap(face=>face.flatMap(i=>body.vertices[i].map(v=>v/N))));
    const geom=new THREE.BufferGeometry();geom.setAttribute('position',new THREE.BufferAttribute(vertices,3));geom.computeVertexNormals();
    objects.add(new THREE.Mesh(geom,new THREE.MeshStandardMaterial({color:0x728ca3,transparent:true,opacity:.20,side:THREE.DoubleSide,depthWrite:false})));
    objects.add(new THREE.LineSegments(new THREE.EdgesGeometry(geom,15),new THREE.LineBasicMaterial({color:0x607d94,transparent:true,opacity:.40})));
  }
  info.sources.forEach((point,i)=>{
    const color=new THREE.Color().setHSL((i*.22+.03)%1,.8,.52);
    const marker=new THREE.Mesh(new THREE.SphereGeometry(.008,12,8),new THREE.MeshBasicMaterial({color,depthTest:false}));
    marker.position.set(...point.map(v=>v/N));marker.renderOrder=5;sources.add(marker);
    const cross=[];for(let axis=0;axis<3;axis++){const a=point.map(v=>v/N),b=[...a];a[axis]-=.018;b[axis]+=.018;cross.push(...a,...b);}
    const geom=new THREE.BufferGeometry();geom.setAttribute('position',new THREE.Float32BufferAttribute(cross,3));
    const lines=new THREE.LineSegments(geom,new THREE.LineBasicMaterial({color,depthTest:false}));lines.renderOrder=5;sources.add(lines);
  });
  applyVisibility();
}
function renderWindow(){
  empty(windows);if(!state.info)return;
  const window=state.info.windows.find(row=>row.window===Number($('window').value)),N=state.info.resolution;
  const box=new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(window.L/N,window.L/N,window.L/N)),new THREE.LineBasicMaterial({color:0x04afbe,depthTest:false}));
  box.position.set(...window.origin.map(v=>(v+window.L/2)/N));box.renderOrder=4;windows.add(box);drawViews();
}
function applyVisibility(){objects.visible=$('obstacles').checked;sources.visible=$('truth').checked;probability.visible=$('points').checked;drawViews();}
const stops=[[0,[5,3,22]],[.25,[80,41,126]],[.5,[206,64,116]],[.75,[254,159,70]],[1,[252,247,181]]];
function heatColor(t){t=Math.max(0,Math.min(1,t));let i=1;while(i<stops.length-1&&t>stops[i][0])i++;const [a,c]=stops[i-1],[b,d]=stops[i];const f=(t-a)/(b-a);return c.map((v,j)=>Math.round(v+(d[j]-v)*f));}
function color3(rgb){return new THREE.Color().setRGB(...rgb.map(v=>v/255),THREE.SRGBColorSpace);}
function legend(id,high,label=''){
  $(id).replaceChildren();const low=document.createElement('span');low.textContent='0';const strip=document.createElement('i');const text=document.createElement('span');text.textContent=high+label;$(id).append(low,strip,text);
}
function canvasMap(canvas,data,vmax,kind='heat',marker=null,origin=[0,0],extent=1){
  const rows=data.length,cols=data[0].length;canvas.width=cols;canvas.height=rows;
  const ctx=canvas.getContext('2d'),image=ctx.createImageData(cols,rows);
  for(let y=0;y<rows;y++)for(let x=0;x<cols;x++){
    const v=data[rows-1-y][x];let rgb;
    if(v<0)rgb=[46,124,233];else if(kind==='binary')rgb=v?[255,255,255]:[5,3,16];else rgb=heatColor(v/Math.max(vmax,1e-30));
    image.data.set([...rgb,255],(y*cols+x)*4);
  }ctx.putImageData(image,0,0);
  if(marker){const x=(marker[0]-origin[0])/extent*cols,y=rows-(marker[1]-origin[1])/extent*rows;ctx.strokeStyle='#1df8a9';ctx.lineWidth=Math.max(.7,rows/240);const size=Math.max(2,rows/50);ctx.beginPath();ctx.moveTo(x-size,y);ctx.lineTo(x+size,y);ctx.moveTo(x,y-size);ctx.lineTo(x,y+size);ctx.stroke();}
}
function makeMaps(){
  for(const axis of planes){
    const container=document.createElement('div');container.className='map';
    container.innerHTML='<h3 id="title-'+axis+'">'+axis.toUpperCase()+'</h3><canvas id="slice-'+axis+'"></canvas><div class="coords"><span id="coord-'+axis+'"></span><span>'+axis[1].toUpperCase()+' ↑　'+axis[0].toUpperCase()+' →</span></div><input id="slider-'+axis+'" type="range" min="0" value="0" aria-label="'+axis.toUpperCase()+' 切片位置">';
    $('slices').append(container);
    $('slider-'+axis).addEventListener('input',()=>{clearTimeout(state.timers[axis]);state.sliceTokens[axis]=(state.sliceTokens[axis]||0)+1;state.timers[axis]=setTimeout(()=>Promise.all([loadSlice(axis,state.token),axis==='xy'?loadComponents(state.token):Promise.resolve()]).catch(e=>status(e.message,true)),100);});
    const map=document.createElement('div');map.className='map';map.innerHTML='<h3>'+axis.toUpperCase()+' · 对 '+({xy:'Z',xz:'Y',yz:'X'})[axis]+' 求和</h3><canvas id="prob-'+axis+'"></canvas><div class="coords"><span>0</span><span>'+axis[1].toUpperCase()+' ↑　'+axis[0].toUpperCase()+' → <b id="extent-'+axis+'"></b></span></div>';
    $('projections').append(map);
  }
}
function fillScenes(){
  $('scene').replaceChildren();
  for(const row of state.catalog.scenes){if($('family').value&&row.family!==$('family').value)continue;option($('scene'),row.slot,'#'+row.slot+' · K='+row.k+' · '+row.family+(row.labels_available?'':' · 无标签'));}
  const requested=initialLocation.get('scene');if(requested!=null&&[...$('scene').options].some(option=>option.value===requested)){$('scene').value=requested;initialLocation.delete('scene');}
  if($('scene').options.length)loadScene().catch(e=>status(e.message,true));
}
async function loadScene(){
  const token=++state.token;status('正在读取几何与场景…');empty(probability);empty(localBlocks);state.posterior=null;state.posteriors=[];state.posteriorKey=null;state.components=null;state.volume=null;drawViews();
  const info=await api('scene',{slot:$('scene').value});if(token!==state.token)return;
  state.info=info;renderScene(info);
  $('window').replaceChildren();for(const row of info.windows)option($('window'),row.window,'#'+row.window+' · '+row.L+'³ · ('+row.origin.join(', ')+')');
  const requestedWindow=initialLocation.get('window');if(requestedWindow!=null&&[...$('window').options].some(option=>option.value===requestedWindow)){$('window').value=requestedWindow;initialLocation.delete('window');}
  $('source').replaceChildren();$('teacher-source').replaceChildren();for(let j=0;j<info.k;j++){option($('source'),j,'源通道 '+(j+1));option($('teacher-source'),j,'源 '+(j+1));}option($('source'),-1,'总响应');
  $('source').value=info.k>1?'-1':'0';$('field-all').disabled=info.k===1;$('field-all').checked=info.k>1;
  state.strengths=readStrengths(storage,state.catalog.root,info.scene_id,info.k,Number($('strength-seed').value));
  saveStrengths(storage,state.catalog.root,info.scene_id,state.strengths);paintStrengths();
  $('metadata').textContent='场景 #'+info.slot+' · '+info.resolution+'³ · '+info.k+' 个源 · '+info.obstacles.length+' 个障碍物';
  await loadObservation();
}
async function loadSlice(axis,token){
  const seq=(state.sliceTokens[axis]||0)+1;state.sliceTokens[axis]=seq;
  const result=await api('slice',{slot:state.info.slot,window:$('window').value,source:$('source').value,axis,index:$('slider-'+axis).value,...responseParams()});
  if(token!==state.token||seq!==state.sliceTokens[axis])return;
  canvasMap($('slice-'+axis),result.values,result.vmax,result.binary_channel?'binary':'heat');
  if(result.binary_channel)$('response-legend').textContent='黑＝0　白＝'+result.vmax+'　蓝＝障碍物';
  else legend('response-legend',String(result.vmax),' / 总响应');
  const fixed=({xy:'Z',xz:'Y',yz:'X'})[axis];
  $('title-'+axis).textContent=axis.toUpperCase()+' · '+fixed+'='+result.fixed_coordinate.toFixed(1);
  $('coord-'+axis).textContent=result.labels[0]+': '+result.origin[0]+'–'+(result.origin[0]+result.L);
}
function clearPosterior(message){
  state.posterior=null;empty(probability);$('posterior-stats').textContent=message;$('prob-legend').textContent='';$('field-legend').textContent='';$('field-source-legend').replaceChildren();
  $('points-note').textContent='青色线框＝当前视窗；彩色十字＝真源（仅评估）。';
  for(const axis of planes){const canvas=$('prob-'+axis);canvas.width=128;canvas.height=128;const ctx=canvas.getContext('2d');ctx.fillStyle='#edf2f6';ctx.fillRect(0,0,128,128);$('extent-'+axis).textContent=state.info?.resolution||'';}
  drawViews();
}
function renderProbability(){
  empty(probability);$('field-source-legend').replaceChildren();
  const selected=Number($('teacher-source').value),all=$('field-all').checked&&state.info?.k>1;
  const layers=(all?state.posteriors.map((data,source)=>({data,source})):[{data:state.posterior,source:selected}]).filter(row=>row.data?.q?.length);
  if(!layers.length){drawViews();return;}
  const N=state.info.resolution,opacity=Number($('field-opacity').value)/100;
  for(const {data,source} of layers){
    const vmax=data.q.reduce((a,b)=>Math.max(a,b),0);
    const color=q=>all?new THREE.Color().setHSL((source*.22+.03)%1,.80,.18+.55*q/vmax):color3(heatColor(q/vmax));
    if($('field-mode').value==='voxels'){
      const mesh=new THREE.InstancedMesh(new THREE.BoxGeometry(.96/data.grid,.96/data.grid,.96/data.grid),new THREE.MeshBasicMaterial({transparent:opacity<1,opacity,depthWrite:opacity===1}),data.q.length);
      const matrix=new THREE.Matrix4();
      data.points.forEach((point,i)=>{matrix.makeTranslation(...point.map(v=>v/N));mesh.setMatrixAt(i,matrix);mesh.setColorAt(i,color(data.q[i]));});
      mesh.instanceMatrix.needsUpdate=true;if(mesh.instanceColor)mesh.instanceColor.needsUpdate=true;probability.add(mesh);
    }else{
      const positions=new Float32Array(data.points.flat().map(v=>v/N)),colors=new Float32Array(data.q.length*3);
      data.q.forEach((q,i)=>color(q).toArray(colors,i*3));
      const geom=new THREE.BufferGeometry();geom.setAttribute('position',new THREE.BufferAttribute(positions,3));geom.setAttribute('color',new THREE.BufferAttribute(colors,3));
      probability.add(new THREE.Points(geom,new THREE.PointsMaterial({size:1/data.grid,vertexColors:true,transparent:true,opacity,depthWrite:false})));
    }
    const chip=document.createElement('span');chip.className='source-chip';chip.style.borderLeftColor=sourceColor(source).getStyle();
    chip.textContent='源 '+(source+1)+' · '+data.q.length.toLocaleString()+' 格 · 质量 '+(data.displayed_mass*100).toFixed(2)+'%';$('field-source-legend').append(chip);
  }
  if(all){
    $('field-legend').textContent='颜色区分源，亮度表示各源内部的相对概率；每个源的原始概率独立保留。';
    $('points-note').textContent='分色叠加 '+layers.length+'/'+state.info.k+' 个可用源概率场；没有将它们相加、平均或相乘。下方投影与右侧统计对应所选源 '+(selected+1)+'。';
  }else{
    const data=layers[0].data,vmax=data.q.reduce((a,b)=>Math.max(a,b),0);
    legend('field-legend',vmax.toExponential(3),' / 原始网格质量');
    $('points-note').textContent='源 '+(selected+1)+'：显示 '+data.q.length.toLocaleString()+' 个网格，实际覆盖 '+(data.displayed_mass*100).toFixed(2)+'% 概率质量（目标 '+(data.requested_mass*100).toFixed(0)+'%，上限 '+data.point_limit.toLocaleString()+'）；投影保留 100% 质量。';
  }
  applyVisibility();
}
function renderPosterior(data){
  const rows=[['当前概率场','源 '+(Number($('teacher-source').value)+1)],['标签状态',data.status],['有效支持网格',data.support_cells.toLocaleString()],['教师熵',data.entropy.toFixed(4)+' nats'],['TV 上界',String(data.tv_bound??'—')],['标签耗时',data.wall_s==null?'—':data.wall_s.toFixed(3)+' 秒']];
  const stats=$('posterior-stats');stats.replaceChildren();for(const [name,value] of rows){const row=document.createElement('div');row.className='stat';const label=document.createElement('span');label.textContent=name;const strong=document.createElement('b');strong.textContent=value;row.append(label,strong);stats.append(row);}
  if(!data.certified){const warn=document.createElement('p');warn.className='warn';warn.textContent='该标签未通过当前认证标准；以下仅作诊断显示。';stats.append(warn);}
  drawProjections();renderProbability();
}
function drawProjections(){
  const data=state.posterior;if(!data?.projections)return;
  let max=0;for(const axis of planes)for(const row of data.projections[axis])for(const value of row)max=Math.max(max,value);
  const source=state.info.sources[Number($('teacher-source').value)];
  for(const axis of planes){const marker=$('truth').checked&&source?[source['xyz'.indexOf(axis[0])],source['xyz'.indexOf(axis[1])]]:null;canvasMap($('prob-'+axis),data.projections[axis],max,'heat',marker,[0,0],state.info.resolution);$('extent-'+axis).textContent=state.info.resolution;}
  legend('prob-legend',max.toExponential(3),' / 投影网格');
}
function axisLabel(text,position){
  const canvas=document.createElement('canvas');canvas.width=320;canvas.height=72;
  const ctx=canvas.getContext('2d');ctx.font='500 28px sans-serif';ctx.fillStyle='#d3e8f7';ctx.textAlign='center';ctx.fillText(text,160,45);
  const sprite=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(canvas),depthTest:false}));
  sprite.position.set(...position);sprite.scale.set(.38,.086,1);sprite.renderOrder=6;localAxes.add(sprite);
}
function volumeNote(){
  const data=state.volume;if(!data)return;
  const cut=data.origin[2]+data.L*Number($('volume-clip').value)/100;
  $('volume-note').textContent='显示网格 '+data.grid_shape_zyx.join(' × ')+'（每块最多 '+data.step+'³ 原始体素）；原始 '+data.L+'³。自由体素 '+data.counts.free.toLocaleString()+'，亮区 '+data.counts.lit.toLocaleString()+'，暗区 '+data.counts.dark.toLocaleString()+'。当前保留 Z ≤ '+cut.toFixed(1)+'。'+data.display_note;
}
function renderVolume(){
  empty(localBlocks);empty(localAxes);const data=state.volume;if(!data){drawViews();return;}
  const [nz,ny,nx]=data.grid_shape_zyx,L=data.L,groups={lit:[],dark:[],solid:[]};
  const showLit=$('volume-lit').checked,showDark=$('volume-dark').checked,showSolid=$('volume-solid').checked;
  for(let i=0;i<data.mean_response.length;i++){
    const solid=data.solid_fraction[i]>=.5;
    if(solid){if(!showSolid)continue;}else{
      const lit=data.lit_fraction[i];
      if(!(showLit&&lit>0||showDark&&lit<1))continue;
    }
    const x=i%nx,y=Math.floor(i/nx)%ny,z=Math.floor(i/(nx*ny));
    const indices=[x,y,z],edges=[data.edges.x,data.edges.y,data.edges.z],position=[],size=[];
    for(let axis=0;axis<3;axis++){const j=indices[axis],start=edges[axis][j],end=edges[axis][j+1];position.push(((start+end)/2-data.origin[axis])/L);size.push((end-start)/L);}
    const value=data.mean_response[i],kind=solid?'solid':value>0?'lit':'dark';
    const rgb=solid?[46,124,233]:data.binary_channel?[0,0,0].map((_,j)=>Math.round([5,3,16][j]+([255,255,255][j]-[5,3,16][j])*value/data.vmax)):heatColor(value/data.vmax);
    groups[kind].push({position,size,rgb});
  }
  const voxels=$('volume-mode').value==='voxels';
  const matrix=new THREE.Matrix4(),rotation=new THREE.Quaternion();
  for(const [kind,rows] of Object.entries(groups)){
    if(!rows.length)continue;
    const opacity=kind==='dark'?.16:kind==='solid'?.88:1;
    if(voxels){
      const mesh=new THREE.InstancedMesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshLambertMaterial({transparent:opacity<1,opacity,depthWrite:kind!=='dark',clippingPlanes:[clipPlane]}),rows.length);
      rows.forEach((row,i)=>{matrix.compose(new THREE.Vector3(...row.position),rotation,new THREE.Vector3(...row.size.map(v=>v*.98)));mesh.setMatrixAt(i,matrix);mesh.setColorAt(i,color3(row.rgb));});
      mesh.instanceMatrix.needsUpdate=true;if(mesh.instanceColor)mesh.instanceColor.needsUpdate=true;localBlocks.add(mesh);
    }else{
      const positions=new Float32Array(rows.length*3),colors=new Float32Array(rows.length*3);
      rows.forEach((row,i)=>{positions.set(row.position,i*3);color3(row.rgb).toArray(colors,i*3);});
      const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(positions,3));geometry.setAttribute('color',new THREE.BufferAttribute(colors,3));
      localBlocks.add(new THREE.Points(geometry,new THREE.PointsMaterial({size:data.step/L*.9,vertexColors:true,transparent:true,opacity,depthWrite:false,clippingPlanes:[clipPlane]})));
    }
  }
  axisLabel('X '+data.origin[0]+' → '+(data.origin[0]+L),[1.04,-.10,0]);
  axisLabel('Y '+data.origin[1]+' → '+(data.origin[1]+L),[-.10,1.04,0]);
  axisLabel('Z '+data.origin[2]+' → '+(data.origin[2]+L),[-.08,0,1.08]);
  $('volume-coordinates').textContent='世界原点 ('+data.origin.join(', ')+') · 边长 '+L;
  if(data.binary_channel){$('volume-legend').textContent='黑＝0　白＝'+data.vmax+'　蓝＝障碍物；灰色＝块内明暗混合。';}
  else{legend('volume-legend',String(data.vmax),data.weighted?' / 总响应（蓝＝障碍物）':' 个可见源（蓝＝障碍物）');}
  clipPlane.constant=Number($('volume-clip').value)/100;volumeNote();drawViews();
}
function showTeacher(){
  const j=Number($('teacher-source').value),data=state.posteriors[j];
  state.posterior=data;
  if(data?.projections)renderPosterior(data);
  else{clearPosterior('源 '+(j+1)+' · '+(data?.status||'unavailable')+'：'+(data?.note||'没有可用标签'));if($('field-all').checked)renderProbability();}
}
function renderComponents(){
  const data=state.components;if(!data)return;
  const host=$('component-cards');host.replaceChildren();
  for(let j=0;j<=data.components.length;j++){
    const total=j===data.components.length,row=total?null:data.components[j],q=state.posteriors[j];
    const card=document.createElement('div');card.className='component-card';
    const title=document.createElement('h3');title.textContent=total?'总响应 Σ aⱼVⱼ':'源 '+(j+1)+' · a='+row.strength;
    const canvas=document.createElement('canvas');canvasMap(canvas,total?data.total:row.values,data.vmax);
    const text=document.createElement('p');text.textContent=total?'由各源独立响应乘强度后相加。':(q?.status||'读取中')+(q?.support_cells!=null?' · 支持 '+q.support_cells.toLocaleString()+' 格':' · '+(q?.note||'概率标签按独立 Vⱼ 查看'));
    const button=document.createElement('button');button.textContent=total?'查看总响应三维':'查看此源响应与概率场';
    button.onclick=()=>{$('source').value=total?'-1':String(j);if(!total)$('teacher-source').value=String(j);loadObservation(false).catch(e=>status(e.message,true));};
    card.append(title,canvas,text,button);host.append(card);
  }
  legend('component-legend',String(data.vmax),' / 所有分量共用响应色标');
}
async function loadComponents(token){
  const seq=++state.componentToken;
  const data=await api('components',{slot:state.info.slot,window:$('window').value,index:$('slider-xy').value,...responseParams()});
  if(token!==state.token||seq!==state.componentToken)return;
  state.components=data;renderComponents();
}
async function loadObservation(resetSlices=true){
  if(!state.info)return;clearTimeout(state.timers.strengths);
  const token=++state.token;status('正在读取独立响应、加权总响应及各源概率标签…');
  clearPosterior('正在读取教师标签…');state.volume=null;state.components=null;empty(localBlocks);empty(localAxes);$('component-cards').replaceChildren();
  $('volume-note').textContent='正在解码保存的响应体素…';renderWindow();
  const row=state.info.windows.find(r=>r.window===Number($('window').value)),source=Number($('source').value);
  for(const axis of planes){$('slider-'+axis).max=row.L-1;if(resetSlices)$('slider-'+axis).value=Math.floor(row.L/2);}
  const params={slot:state.info.slot,window:row.window,source,...responseParams()};
  const key=JSON.stringify([state.info.slot,row.window,$('field-limit').value,$('field-mass').value]);
  const labels=key===state.posteriorKey?Promise.resolve(state.posteriors):Promise.all(Array.from({length:state.info.k},(_,j)=>api('posterior',{slot:state.info.slot,window:row.window,source:j,max_points:$('field-limit').value,mass:$('field-mass').value}).catch(error=>({status:'error',source:j,note:error.message}))));
  const [posteriors,volume,components]=await Promise.all([
    labels,api('volume',{...params,max_side:$('volume-quality').value}),
    api('components',{slot:state.info.slot,window:row.window,index:$('slider-xy').value,...responseParams()}),
    Promise.all(planes.map(axis=>loadSlice(axis,token)))
  ]);
  if(token!==state.token)return;
  state.posteriors=posteriors;state.posteriorKey=posteriors.some(q=>q.status==='error')?null:key;state.volume=volume;state.components=components;
  if(resetSlices&&!posteriors[Number($('teacher-source').value)]?.projections){const first=posteriors.findIndex(q=>q.projections);if(first>=0)$('teacher-source').value=String(first);}
  showTeacher();renderVolume();renderComponents();
  const raw={scene_id:state.info.scene_id,slot:state.info.slot,window:row,response_source:source,
    strength_origin:$('response-mode').value==='weighted'?'viewer_override_not_dataset_truth':'unit',
    strengths:activeStrengths(),selected_teacher_source:Number($('teacher-source').value),
    teachers:posteriors.map(data=>Object.fromEntries(Object.entries(data).filter(([key])=>!['points','q','projections'].includes(key)))),
    volume:{counts:volume.counts,step:volume.step,grid_shape_zyx:volume.grid_shape_zyx}};
  $('raw').textContent=JSON.stringify(raw,null,2);
  const warnings=state.info.warnings.join(' ');
  status(warnings||'场景 #'+state.info.slot+' / 视窗 #'+row.window+' / '+(source<0?'总响应':'响应源 '+(source+1))+' · 概率场按每个源独立显示',!!warnings);
}
makeMaps();
try{init3d();}catch(error){status('全场三维不可用：'+error.message,true);}
try{initLocal3d();}catch(error){$('volume-note').textContent='局部三维不可用：'+error.message;}
$('reset').onclick=()=>{fullView?.reset();localView?.reset();};
for(const id of ['truth','obstacles','points'])$(id).onchange=()=>{applyVisibility();drawProjections();};
$('family').onchange=fillScenes;$('scene').onchange=()=>loadScene().catch(e=>status(e.message,true));
$('window').onchange=()=>loadObservation().catch(e=>status(e.message,true));
for(const id of ['source','field-limit','field-mass','volume-quality'])$(id).onchange=()=>loadObservation(false).catch(e=>status(e.message,true));
$('teacher-source').onchange=showTeacher;
$('field-all').onchange=renderProbability;
$('response-mode').onchange=()=>{paintStrengths();loadObservation(false).catch(e=>status(e.message,true));};
$('random-strengths').onclick=()=>{
  const seed=Number($('strength-seed').value);if(!Number.isSafeInteger(seed)||seed<0){status('示例种子须为非负整数',true);return;}
  $('response-mode').value='weighted';state.strengths=demoStrengths(state.info.scene_id,state.info.k,seed);
  saveStrengths(storage,state.catalog.root,state.info.scene_id,state.strengths);paintStrengths();loadObservation(false).catch(e=>status(e.message,true));
};
$('field-mode').onchange=renderProbability;
$('focus-field').onclick=()=>{
  const layers=$('field-all').checked?state.posteriors:[state.posterior],points=layers.flatMap(data=>data?.points||[]);
  if(!fullView||!points.length)return;
  const box=new THREE.Box3().setFromPoints(points.map(p=>new THREE.Vector3(...p.map(v=>v/state.info.resolution))));
  const center=box.getCenter(new THREE.Vector3()),size=box.getSize(new THREE.Vector3());
  const distance=Math.max(size.length()*1.9,5/128);
  fullView.controls.target.copy(center);fullView.camera.position.copy(center).add(new THREE.Vector3(1,-1,.8).normalize().multiplyScalar(distance));
  fullView.controls.update();fullView.draw();
};
$('field-opacity').oninput=()=>{const opacity=Number($('field-opacity').value)/100;probability.traverse(item=>{if(item.material){item.material.opacity=opacity;item.material.transparent=opacity<1;item.material.depthWrite=opacity===1;item.material.needsUpdate=true;}});drawViews();};
for(const id of ['volume-mode','volume-lit','volume-dark','volume-solid'])$(id).onchange=renderVolume;
$('volume-clip').oninput=()=>{clipPlane.constant=Number($('volume-clip').value)/100;volumeNote();localView?.draw();};
try{
  state.catalog=await api('catalog');const rows=state.catalog.scenes;
  $('counts').textContent=rows.length+' 场景 · '+rows.reduce((sum,row)=>sum+row.windows,0)+' 局部视窗 · '+rows.filter(row=>row.labels_available).length+' 场景有标签';
  for(const family of [...new Set(rows.map(row=>row.family))].sort())option($('family'),family,family);
  if(state.catalog.timing)$('timing').textContent=JSON.stringify(state.catalog.timing,null,2);
  fillScenes();
}catch(error){status(error.message,true);}

