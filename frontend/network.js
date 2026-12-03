import {$,esc,opt,f,sign,pct,icon,readouts,lossChart,drawPixels} from './ui.js';
import {weightCount} from './model.js';
const xs=[184,454,710,977],labels=['Input','Hidden 1','Hidden 2','Output'];
const text=(x,y,v,attr='')=>'<text x="'+x+'" y="'+y+'" fill="#c0c7d6" font-size="13" '+attr+'>'+esc(v)+'</text>';
export function name(ds,l,i){return l===0?ds.features[i]:l===3?ds.labels[i]:'H'+l+' · '+(i+1)}
export function inspector(s,ds,run,layers,old,pred){
 const {l,i,j}=s.sel;let title,fields,detail;
 if(j!==undefined){
  const width=run.shape[l+1],ix=i*width+j,w=layers[l].weights[ix],o=old[l].weights[ix],a=pred.a[l][i];
  title='Connection inspector';fields=[['Weight',sign(w)],['Previous',sign(o)],['Δ weight',sign(w-o)],['Contribution',sign(w*a)]];detail=name(ds,l,i)+' → '+name(ds,l+1,j)+' · '+sign(a)+' × '+sign(w)+' = '+sign(a*w);
 }else if(!l){
  title='Input inspector';fields=[['Raw value',f(ds.valid[s.sample][i],2)],['Network input',sign(pred.a[0][i])],['Center',f(ds.mean[i],2)],['Scale',f(ds.scale[i],2)]];detail=name(ds,0,i)+' · standardized input = (raw − center) / scale.';
 }else{
  const b=layers[l-1].bias[i],z=pred.z[l-1][i];title=l===3?'Output inspector':'Neuron inspector';fields=[['Weighted input',sign(z-b)],['Bias',sign(b)],['Sum + bias',sign(z)],[l===3?'Probability':'ReLU output',l===3?pct(pred.p[i]):f(pred.a[l][i])]];detail=name(ds,l,i)+(l===3?' · Softmax normalizes all output scores.':' · ReLU(z) = max(0, z).');
 }
 return {title,body:readouts(fields)+'<p class="subtext">'+esc(detail)+'</p>'};
}
export function networkGraph(s,ds,run,layers,old,pred){
 const {shape}=run,edges=[],nodes=[],caps=[],{sel}=s;
 const layerIds=shape.map((n,l)=>{const start=Math.min(s.pages[l]*16,Math.floor((n-1)/16)*16);return Array.from({length:Math.min(16,n-start)},(_,i)=>i+start)});
 const y=(l,i)=>{const ids=layerIds[l];return ids.length===1?175:38+ids.indexOf(i)*274/(ids.length-1)};
 for(let l=0;l<3;l++)for(const i of layerIds[l])for(const j of layerIds[l+1]){
  const pinned=sel.j!==undefined?l===sel.l&&i===sel.i&&j===sel.j:(l===sel.l&&i===sel.i)||(l+1===sel.l&&j===sel.i);
  if(s.focus&&!pinned)continue;
  const ix=i*shape[l+1]+j,w=layers[l].weights[ix],v=s.delta?w-old[l].weights[ix]:w,mag=Math.min(1,Math.abs(v)/(s.delta?.04:1.1));
  const x=xs[l],next=xs[l+1],from=y(l,i),to=y(l+1,j),bend=(next-x)*.38;
  const path='M'+x+' '+from+'C'+(x+bend)+' '+from+' '+(next-bend)+' '+to+' '+next+' '+to;
  const color=v>0?'#82b0ff':v<0?'#ed8594':'#758093';
  edges.push({pinned,mag,svg:'<path class="edge" data-edge="'+[l,i,j]+'" d="'+path+'" fill="none" stroke="'+color+'" opacity="'+(pinned?.6+.36*mag:.055+.35*mag)+'" stroke-width="'+((pinned?1.1:.55)+2.4*mag)+'"><title>'+esc(name(ds,l,i)+' → '+name(ds,l+1,j)+' · '+sign(v))+'</title></path>'});

 }
 const best=pred.p.indexOf(Math.max(...pred.p));
 for(let l=0;l<4;l++){
  const vals=pred.a[l],peak=l===3?1:Math.max(.001,...vals.map(Math.abs));
  for(const i of layerIds[l]){
   const a=Math.min(1,Math.abs(vals[i])/peak),on=sel.j===undefined?(sel.l===l&&sel.i===i):((sel.l===l&&sel.i===i)||(sel.l+1===l&&sel.j===i));
   const rgb=[35,42,58].map((n,k)=>Math.round(n+a*([142,174,255][k]-n))),cx=xs[l],cy=y(l,i),r=layerIds[l].length>12?5.4:7.5;
   nodes.push('<g class="node" data-node="'+[l,i]+'"><title>'+esc(name(ds,l,i)+' · '+f(vals[i]))+'</title>'+(on?'<circle cx="'+cx+'" cy="'+cy+'" r="'+(r+3.7)+'" fill="none" stroke="#cfbbff" stroke-width="1.7"/>':'')+'<circle cx="'+cx+'" cy="'+cy+'" r="'+r+'" fill="rgb('+rgb+')" stroke="'+(on?'#dacdff':'#8294b9')+'" stroke-width="'+(on?2:1.2)+'"/>'+(l===0?text(cx-17,cy+4,name(ds,l,i),'text-anchor="end"'):l===3?text(cx+19,cy+4,ds.labels[i],'font-weight="'+(i===best?700:400)+'"')+text(1177,cy+4,pct(vals[i]),'text-anchor="end"'): '')+'</g>');
  }
  caps.push(text(xs[l],351,labels[l]+' · '+shape[l],'text-anchor="middle" font-weight="bold"')+(shape[l]>16?text(xs[l],370,(layerIds[l][0]+1)+'–'+(layerIds[l].at(-1)+1)+' shown','font-size="10" text-anchor="middle"'):''));
 }
 return edges.sort((a,b)=>a.pinned-b.pinned||a.mag-b.mag).map(x=>x.svg).join('')+nodes.join('')+caps.join('');
}
export function networkPage(ctx){
 const {s,ds,run,layers,old,pred,change,go,metrics}=ctx,view=$('view'),ins=inspector(s,ds,run,layers,old,pred),n=run.frames.length-1;
 const unitOptions=run.shape.map((w,l)=>'<optgroup label="'+labels[l]+'">'+Array.from({length:w},(_,i)=>opt(l+','+i,name(ds,l,i))).join('')+'</optgroup>').join('');
 view.innerHTML=metrics+'<section class="card stage"><div class="row sectionhead stagehead" style="margin:0"><h2><span class="headingicon">'+icon('network')+'</span> Network topology</h2><div class="legend"><span><i style="background:var(--blue)"></i>'+(s.delta?'Increase':'Positive')+'</span><span><i style="background:var(--red)"></i>'+(s.delta?'Decrease':'Negative')+'</span></div></div>'+
 (ds.image?'<div class="digitrow"><canvas class="pixelpic digit" id="pixel" aria-label="Select an input pixel"></canvas><span>Click a pixel to trace it through the network.</span></div>':'')+
 '<div class="graphscroll"><svg class="graphsvg" viewBox="0 0 1200 385" role="img" aria-label="Selectable dense network with signed connection weights">'+networkGraph(s,ds,run,layers,old,pred)+'</svg></div><div class="toolrow"><div class="controls"><button class="replay" id="play">'+(s.playing?'Ⅱ Pause':'▷ Replay')+'</button><span class="epoch">Epoch '+s.epoch+' / '+n+'</span><button data-step="-1" aria-label="Previous epoch">‹</button><input id="epoch" type="range" aria-label="Checkpoint epoch" max="'+n+'" value="'+s.epoch+'"><button data-step="1" aria-label="Next epoch">›</button></div><div class="controls"><select id="mode" aria-label="Edge coloring"><option value="w">Weight values</option><option value="d">Weight changes</option></select><select id="focus" aria-label="Edge visibility"><option value="all">All edges</option><option value="one">Selected path</option></select></div></div></section>'+
 '<div class="grid2"><section class="card pad"><div class="sectionhead"><h2>'+ins.title+'</h2><select id="unit" aria-label="Inspect a neuron"><option value="">Selected edge</option>'+unitOptions+'</select></div>'+ins.body+'</section><section class="card pad"><div class="sectionhead"><h2>Loss trajectory</h2><span class="small">Cross-entropy</span></div>'+lossChart(run,s.epoch)+'</section></div>'+
 '<div class="card pad sectiongap"><div class="sectionhead"><div><h2>Sample trace</h2><p class="subtext">Keep the epoch fixed to isolate the effect of changing the input.</p></div><div class="controls"><label for="sample">Validation sample</label><select id="sample">'+ds.valid.map((_,i)=>opt(i,'#'+String(i+1).padStart(3,'0')+' · '+ds.labels[ds.vy[i]])).join('')+'</select><button id="lab">Open in prediction lab</button></div></div><div class="row"><span class="mono">True '+esc(ds.labels[ds.vy[s.sample]])+'　·　Predicted '+esc(ds.labels[pred.p.indexOf(Math.max(...pred.p))])+'</span><span class="small">Node brightness = activation magnitude within layer</span></div></div>'+
 '<details class="card" id="allEdges" '+(s.tableOpen?'open':'')+'><summary>Explore all '+weightCount(run.shape).toLocaleString()+' connections</summary><div class="pad"><div class="sectionhead"><select id="pair" aria-label="Layer pair">'+[0,1,2].map(l=>opt(l,labels[l]+' → '+labels[l+1])).join('')+'</select><select id="sort" aria-label="Sort connections">'+[['index','Neuron index'],['weight','Largest weight magnitude'],['delta','Largest change'],['contrib','Largest contribution']].map(x=>opt(...x)).join('')+'</select></div><div id="edgesTable" class="tablewrap"></div></div></details>';
 const select=(l,i,j)=>{s.sel={l,i,j};s.pages[l]=Math.floor(i/16);if(j!==undefined)s.pages[l+1]=Math.floor(j/16);change()};
 view.querySelector('.graphsvg').onclick=ev=>{let node=ev.target.closest('[data-node]'),edge=ev.target.closest('[data-edge]');if(node)select(...node.dataset.node.split(',').map(Number));else if(edge)select(...edge.dataset.edge.split(',').map(Number))};
 $('unit').value=s.sel.j!==undefined?'':s.sel.l+','+s.sel.i;$('unit').onchange=()=>{if($('unit').value)select(...$('unit').value.split(',').map(Number))};
 $('mode').value=s.delta?'d':'w';$('mode').onchange=()=>{s.delta=$('mode').value==='d';change()};
 $('focus').value=s.focus?'one':'all';$('focus').onchange=()=>{s.focus=$('focus').value==='one';change()};
 $('sample').value=s.sample;$('sample').onchange=()=>{s.sample=+$('sample').value;change()};
 $('lab').onclick=()=>{s.raw=ds.valid[s.sample].slice();go('predict')};
 $('play').onclick=ctx.play;const epoch=$('epoch');epoch.onchange=()=>ctx.setEpoch(+epoch.value);epoch.oninput=()=>{view.querySelector('.epoch').textContent='Epoch '+epoch.value+' / '+n};
 view.querySelectorAll('[data-step]').forEach(btn=>btn.onclick=()=>ctx.setEpoch(s.epoch+Number(btn.dataset.step)));
 if(ds.image){drawPixels($('pixel'),ds.valid[s.sample]);$('pixel').onclick=ev=>{let b=ev.target.getBoundingClientRect();select(0,Math.min(7,Math.floor((ev.clientY-b.top)*8/b.height))*8+Math.min(7,Math.floor((ev.clientX-b.left)*8/b.width)))}}
 function fill(){if(!$('allEdges').open)return;const l=s.pair,width=run.shape[l+1],lines=[];layers[l].weights.forEach((w,k)=>{const i=Math.floor(k/width),j=k%width,o=old[l].weights[k];lines.push({i,j,weight:w,old:o,delta:w-o,contrib:w*pred.a[l][i]})});if(s.sort!=='index')lines.sort((a,b)=>Math.abs(b[s.sort])-Math.abs(a[s.sort]));
 $('edgesTable').innerHTML='<table><thead><tr><th>Connection</th><th>Weight</th><th>Previous</th><th>Δ</th><th>Source × weight</th><th></th></tr></thead><tbody>'+lines.map(q=>'<tr><td>'+esc(name(ds,l,q.i)+' → '+name(ds,l+1,q.j))+'</td>'+[q.weight,q.old,q.delta,q.contrib].map(v=>'<td class="numeric">'+sign(v)+'</td>').join('')+'<td><button class="tablebtn" data-pick="'+[l,q.i,q.j]+'">Inspect</button></td></tr>').join('')+'</tbody></table>'}
 $('edgesTable').onclick=ev=>{const b=ev.target.closest('[data-pick]');if(b){select(...b.dataset.pick.split(',').map(Number));view.querySelector('.grid2').scrollIntoView({block:'center'})}};
 const allEdges=$('allEdges');allEdges.ontoggle=()=>{if(!allEdges.isConnected)return;s.tableOpen=allEdges.open;if(s.tableOpen)fill()};$('pair').value=s.pair;$('sort').value=s.sort;$('pair').onchange=()=>{s.pair=+$('pair').value;fill()};$('sort').onchange=()=>{s.sort=$('sort').value;fill()};fill();
}
