import {$,esc,opt,f,sign,pct,icon,readouts,lossChart,drawPixels} from './ui.js';
import {weightCount} from './model.js';
import {circuit,signalPanel,wirePlayback} from './circuit.js';
const labels=['Input','Hidden 1','Hidden 2','Output'];
export function name(ds,l,i){return l===0?ds.features[i]:l===3?ds.labels[i]:'H'+l+' · '+(i+1)}
export function inspector(s,ds,run,layers,old,pred){
 const {l,i,j}=s.sel;let title,fields,detail;
 if(j!==undefined){
  const width=run.shape[l+1],ix=i*width+j,w=layers[l].weights[ix],o=old[l].weights[ix],a=pred.a[l][i];
  title='Connection inspector';fields=[['Weight',sign(w)],['Previous',sign(o)],['Δ weight',sign(w-o)],['Contribution',sign(w*a)]];detail=name(ds,l,i)+' → '+name(ds,l+1,j)+' · '+sign(a)+' × '+sign(w)+' = '+sign(a*w);
 }else if(!l){
  title='Input inspector';fields=[['Raw value',f((s.customTrace||ds.valid[s.sample])[i],2)],['Network input',sign(pred.a[0][i])],['Center',f(ds.mean[i],2)],['Scale',f(ds.scale[i],2)]];detail=name(ds,0,i)+' · standardized input = (raw − center) / scale.';
 }else{
  const b=layers[l-1].bias[i],z=pred.z[l-1][i];title=l===3?'Output inspector':'Neuron inspector';fields=[['Weighted input',sign(z-b)],['Bias',sign(b)],['Sum + bias',sign(z)],[l===3?'Probability':'ReLU output',l===3?pct(pred.p[i]):f(pred.a[l][i])]];detail=name(ds,l,i)+(l===3?' · Softmax normalizes all output scores.':' · ReLU(z) = max(0, z).');
 }
 return {title,body:readouts(fields)+'<p class="subtext">'+esc(detail)+'</p>'};
}
export function networkPage(ctx){
 const {s,ds,run,layers,old,pred,change,go,metrics}=ctx,view=$('view'),n=run.frames.length-1;
 const c=circuit(ctx);
 if(!s.tracePinned)s.sel={l:3,i:c.target};
 const ins=inspector(s,ds,run,layers,old,pred);
 if(c.back){
   const {l,i,j}=s.sel;
   const gradient=j===undefined?c.gradients[l][i]:pred.a[l][i]*c.gradients[l+1][j];
   const explanation=j===undefined?(l===0?'Loss derivative with respect to this standardized input.':'Loss derivative with respect to this neuron’s pre-activation.'):'Weight gradient = source activation × destination error = '+f(pred.a[l][i],5)+' × '+f(c.gradients[l+1][j],5)+'.';
   if(j!==undefined){
     const w=layers[l].weights[i*run.shape[l+1]+j],err=c.gradients[l+1][j];
     ins.body+='<p class="gradient-read">Error sent toward source: '+f(w,4)+' × '+f(err,4)+' = <b>'+f(w*err,6)+'</b>.</p>';
   }
   ins.body+='<p class="gradient-read"><b>'+f(gradient,6)+'</b> '+esc(explanation)+'</p>';
 }
 const activationRows=[1,2].map(l=>{
   const values=pred.a[l],highest=Math.max(.00001,...values),active=values.filter(v=>v>0).length;
   return '<div class="neuron-row"><div><strong>'+labels[l]+'</strong><small>'+active+' / '+values.length+' active</small></div><div class="neuron-bank">'+values.map((v,i)=>'<button class="neuron-key '+(v?'awake':'sleep')+'" style="--level:'+(v/highest)+'" data-unit="'+[l,i]+'" aria-label="'+labels[l]+' neuron '+(i+1)+', activation '+f(v,4)+'" title="Neuron '+(i+1)+' · '+f(v,4)+'">'+(i+1)+'</button>').join('')+'</div></div>';
 }).join('');
 const unitOptions=run.shape.map((w,l)=>'<optgroup label="'+labels[l]+'">'+Array.from({length:w},(_,i)=>opt(l+','+i,name(ds,l,i))).join('')+'</optgroup>').join('');
 view.innerHTML=signalPanel(ctx,c)+
 '<div class="epoch-strip"><div><strong>Training checkpoints</strong><small>Weights after each epoch</small></div><div class="controls"><button id="play">'+(s.playing?'Pause epochs':'Replay epochs')+'</button><button data-step="-1" aria-label="Previous epoch">‹</button><input id="epoch" type="range" aria-label="Checkpoint epoch" max="'+n+'" value="'+s.epoch+'"><button data-step="1" aria-label="Next epoch">›</button><span class="epoch">Epoch '+s.epoch+' / '+n+'</span></div></div>'+
 '<section class="ledger"><div class="sectionhead"><div><h2>Which neurons fired?</h2><p class="subtext">Bright cells fired for this input. Outlined cells returned zero. Select a neuron to inspect its sum and bias.</p></div></div>'+activationRows+'</section>'+
 '<div class="grid2"><section class="card pad"><div class="sectionhead"><h2>'+ins.title+'</h2><select id="unit" aria-label="Inspect a neuron"><option value="">Selected edge</option>'+unitOptions+'</select></div>'+ins.body+'</section><section class="card pad"><div class="sectionhead"><h2>Loss trajectory</h2><span class="small">Cross-entropy</span></div>'+lossChart(run,s.epoch)+'</section></div>'+
 metrics+
 '<details class="card" id="allEdges" '+(s.tableOpen?'open':'')+'><summary>Explore all '+weightCount(run.shape).toLocaleString()+' connections</summary><div class="pad"><div class="sectionhead"><select id="pair" aria-label="Layer pair">'+[0,1,2].map(l=>opt(l,labels[l]+' → '+labels[l+1])).join('')+'</select><select id="sort" aria-label="Sort connections">'+[['index','Neuron index'],['weight','Largest weight magnitude'],['delta','Largest change'],['contrib','Largest contribution']].map(x=>opt(...x)).join('')+'</select></div><div id="edgesTable" class="tablewrap"></div></div></details>';
 const select=(l,i,j)=>{s.tracePinned=true;s.sel={l,i,j};s.pages[l]=Math.floor(i/16);if(j!==undefined)s.pages[l+1]=Math.floor(j/16);change()};
 const pick=ev=>{
   const item=ev.target.closest('[data-node],[data-edge],[data-unit]');if(!item)return;
   const key=item.dataset.node||item.dataset.edge||item.dataset.unit;
   select(...key.split(',').map(Number));
   const restored=view.querySelector('[data-'+(item.dataset.edge?'edge':item.dataset.unit?'unit':'node')+'="'+key+'"]');
   if(ev.detail===0&&restored)restored.focus({preventScroll:true});
 };
 view.querySelectorAll('.signal-map').forEach(svg=>{svg.onclick=pick;svg.onkeydown=ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();pick(ev)}}});
 view.querySelector('.ledger').onclick=pick;
 if($('traceTarget'))$('traceTarget').onchange=e=>{s.traceTarget=+e.target.value;s.lastSignal=null;change()};
 wirePlayback(ctx,c);
 $('unit').value=s.sel.j!==undefined?'':s.sel.l+','+s.sel.i;$('unit').onchange=()=>{if($('unit').value)select(...$('unit').value.split(',').map(Number))};
 $('sample').value=s.customTrace?'custom':s.sample;$('sample').onchange=()=>{s.sample=+$('sample').value;s.customTrace=null;s.tracePinned=false;s.raw=null;change()};
 $('lab').onclick=()=>{s.raw=(s.customTrace||ds.valid[s.sample]).slice();go('predict')};
 $('play').onclick=ctx.play;const epoch=$('epoch');epoch.onchange=()=>ctx.setEpoch(+epoch.value);epoch.oninput=()=>{view.querySelector('.epoch').textContent='Epoch '+epoch.value+' / '+n};
 view.querySelectorAll('[data-step]').forEach(btn=>btn.onclick=()=>ctx.setEpoch(s.epoch+Number(btn.dataset.step)));
 if(ds.image){drawPixels($('pixel'),s.customTrace||ds.valid[s.sample]);$('pixel').onclick=ev=>{let b=ev.target.getBoundingClientRect();select(0,Math.min(7,Math.floor((ev.clientY-b.top)*8/b.height))*8+Math.min(7,Math.floor((ev.clientX-b.left)*8/b.width)))}}
 function fill(){if(!$('allEdges').open)return;const l=s.pair,width=run.shape[l+1],lines=[];layers[l].weights.forEach((w,k)=>{const i=Math.floor(k/width),j=k%width,o=old[l].weights[k];lines.push({i,j,weight:w,old:o,delta:w-o,contrib:w*pred.a[l][i]})});if(s.sort!=='index')lines.sort((a,b)=>Math.abs(b[s.sort])-Math.abs(a[s.sort]));
 $('edgesTable').innerHTML='<table><thead><tr><th>Connection</th><th>Weight</th><th>Previous</th><th>Δ</th><th>Source × weight</th><th></th></tr></thead><tbody>'+lines.map(q=>'<tr><td>'+esc(name(ds,l,q.i)+' → '+name(ds,l+1,q.j))+'</td>'+[q.weight,q.old,q.delta,q.contrib].map(v=>'<td class="numeric">'+sign(v)+'</td>').join('')+'<td><button class="tablebtn" data-pick="'+[l,q.i,q.j]+'">Inspect</button></td></tr>').join('')+'</tbody></table>'}
 $('edgesTable').onclick=ev=>{const b=ev.target.closest('[data-pick]');if(b){select(...b.dataset.pick.split(',').map(Number));view.querySelector('.grid2').scrollIntoView({block:'center'})}};
 const allEdges=$('allEdges');allEdges.ontoggle=()=>{if(!allEdges.isConnected)return;s.tableOpen=allEdges.open;if(s.tableOpen)fill()};$('pair').value=s.pair;$('sort').value=s.sort;$('pair').onchange=()=>{s.pair=+$('pair').value;fill()};$('sort').onchange=()=>{s.sort=$('sort').value;fill()};fill();
}
