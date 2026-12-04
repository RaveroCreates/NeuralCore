import {esc, f, pct, sign} from './ui.js';

const axes=['Input','Hidden 1','Hidden 2','Output'];
const maximumIndex=values=>values.indexOf(Math.max(...values));
export function unitName(ds,l,i){
  return l===0?ds.features[i]:l===3?ds.labels[i]:'Neuron '+String(i+1).padStart(2,'0');
}
export function backward(pred,layers,truth){
  const gradients=Array(4);
  gradients[3]=pred.p.map((p,i)=>p-Number(i===truth));
  for(let l=2;l>=0;l--){
    const {weights}=layers[l],next=gradients[l+1];
    gradients[l]=pred.a[l].map((_,i)=>{
      let sum=0;
      for(let j=0;j<next.length;j++)sum+=weights[i*next.length+j]*next[j];
      return l&&pred.z[l-1][i]<=0?0:sum;
    });
  }
  return gradients;
}
export function circuit(ctx){
  const {s,ds,run,layers,pred}=ctx,shape=run.shape,back=s.direction==='back',truth=s.customTrace?s.traceTarget:ds.vy[s.sample];
  const gradients=backward(pred,layers,truth);
  const units=shape.map(()=>new Set()), wires=new Map(),winner=maximumIndex(pred.p);
  const value=(l,i,j)=>back?layers[l].weights[i*shape[l+1]+j]*gradients[l+1][j]:pred.a[l][i]*layers[l].weights[i*shape[l+1]+j];
  function add(l,i,j){
    units[l].add(i);units[l+1].add(j);
    const key=[l,i,j].join(',');
    wires.set(key,{l,i,j,v:value(l,i,j),key});
  }
  function strongest(size,score,n){
    return Array.from({length:size},(_,i)=>({i,m:Math.abs(score(i))})).filter(x=>x.m>0).sort((a,b)=>b.m-a.m||a.i-b.i).slice(0,n);
  }
  // Expand a small, connected tree of local contributions into the output.
  const target=back?truth:winner;
  units[3].add(target);
  for(let l=2;l>=0;l--){
    for(const j of units[l+1]){
      for(const {i} of strongest(shape[l],i=>value(l,i,j),l===0?1:2))add(l,i,j);
    }
  }
  const sel=s.sel;
  if(s.tracePinned){
    units[sel.l].add(sel.i);
    if(sel.j!==undefined)add(sel.l,sel.i,sel.j);
    if(sel.l>0)for(const {i} of strongest(shape[sel.l-1],i=>value(sel.l-1,i,sel.i),1))add(sel.l-1,i,sel.i);
    if(sel.l<3&&sel.j===undefined)for(const {i:j} of strongest(shape[sel.l+1],j=>value(sel.l,sel.i,j),1))add(sel.l,sel.i,j);
  }
  return {units:units.map(set=>[...set].sort((a,b)=>a-b)),wires:[...wires.values()],gradients,target,truth,winner,back};
}
function pointLists(units,vertical){
  return units.map((ids,l)=>new Map(ids.map((i,k)=>{
    const fraction=(k+1)/(ids.length+1);
    return [i,vertical?[28+fraction*304,80+l*131]:[105+l*273,57+fraction*278]];
  })));
}
const col=v=>v>0?'#7dbbff':v<0?'#ff9c94':'#839094';
function wiring(ctx,c,vertical){
  const {s,ds,pred}=ctx,points=pointLists(c.units,vertical);
  const lineData=[],nodeData=[];
  const maxima=[0,1,2].map(l=>Math.max(.00000001,...c.wires.filter(w=>w.l===l).map(w=>Math.abs(w.v))));
  for(const {l,i,j,v,key} of c.wires){
    const [x,y]=points[l].get(i),[u,t]=points[l+1].get(j);
    const d=vertical?'M'+x+' '+y+'C'+x+' '+(y+70)+' '+u+' '+(t-70)+' '+u+' '+t:'M'+x+' '+y+'C'+(x+121)+' '+y+' '+(u-121)+' '+t+' '+u+' '+t;
    const width=1.15+Math.sqrt(Math.abs(v)/maxima[l])*3.0,stage=c.back?2-l:l;
    const active=s.tracePinned&&s.sel.l===l&&s.sel.i===i&&s.sel.j===j;
    lineData.push('<g class="wire'+(active?' selected':'')+'" data-edge="'+key+'" role="button" tabindex="0" aria-label="'+esc(axes[l]+' '+unitName(ds,l,i)+' to '+axes[l+1]+' '+unitName(ds,l+1,j)+' '+sign(v))+'" style="--wire:'+col(v)+';--phase:'+stage+'"><title>'+esc(unitName(ds,l,i)+' → '+unitName(ds,l+1,j)+' · '+sign(v))+'</title><path class="hit" d="'+d+'"/><path class="filament" stroke-width="'+width+'" d="'+d+'"/>'+(v?'<path class="packet" pathLength="1" d="'+d+'"/>':'')+'</g>');
  }
  for(let l=0;l<4;l++){
    const peak=Math.max(.00001,...pred.a[l].map(Math.abs));
    for(const i of c.units[l]){
      const [x,y]=points[l].get(i),a=pred.a[l][i],mag=Math.abs(a)/peak;
      const active=s.tracePinned&&s.sel.l===l&&s.sel.i===i&&s.sel.j===undefined;
      const desc=unitName(ds,l,i),short=desc.length>18?desc.slice(0,16)+'…':desc;
      const label=vertical?(l===1||l===2?'N'+(i+1):short.slice(0,9)):short;
      const labelY=vertical?29:4, tx=vertical?0:24, anchor=vertical?'middle':'start';
      const vizValue=c.back?'δ '+f(c.gradients[l][i],3):l===3?pct(a):f(a,2);
      nodeData.push('<g class="junction'+(a?' on':'')+(active?' selected':'')+'" transform="translate('+x+' '+y+')" data-node="'+[l,i]+'" tabindex="0" role="button" aria-label="'+esc(axes[l]+' '+desc+', '+vizValue)+'" style="--phase:'+(c.back?3-l:l)+'"><title>'+esc(axes[l]+' · '+desc+' · '+vizValue)+'</title><circle class="nodepad" r="19"/><circle class="ring" r="13"/><circle class="core" r="'+(a?3.5+5.5*Math.sqrt(mag):2.7)+'"/><text class="node-label" x="'+tx+'" y="'+labelY+'" text-anchor="'+anchor+'">'+esc(label)+'</text><text class="node-val" x="'+tx+'" y="'+(labelY+15)+'" text-anchor="'+anchor+'">'+esc(vizValue)+'</text></g>');
    }
  }
  const headers=axes.map((label,l)=>'<text class="axisname" x="'+(vertical?13:105+l*273)+'" y="'+(vertical?25+131*l:31)+'">'+label+' <tspan> / '+ctx.run.shape[l]+'</tspan></text>').join('');
  return '<svg class="signal-map '+(vertical?'narrow':'wide')+'" viewBox="0 0 '+(vertical?'360 532':'1130 350')+'" role="group" aria-label="Interactive '+(c.back?'backward':'forward')+' pass">'+headers+lineData.join('')+nodeData.join('')+'</svg>';
}
function legend(back){
  return '<div class="scope-legend"><span><i class="poswire"></i>'+ (back?'Adds to upstream error':'Adds to next sum')+'</span><span><i class="negwire"></i>'+(back?'Subtracts from upstream error':'Subtracts from next sum')+'</span><span><i class="bead"></i>Neuron activation</span></div>';
}
function narration(ctx,c,step){
  const {pred,ds,s}=ctx;
  if(step===null)return c.back?'Tracing the loss for the labeled class '+ds.labels[c.truth]+'. Select a wire to inspect its weight gradient.':'Tracing the strongest contributions into '+ds.labels[c.winner]+'. Select a wire to see its calculation.';
  const l=c.back?3-step:step;
  if(c.back){
    if(l===3)return 'Output error for '+ds.labels[c.truth]+' is probability minus target: '+f(pred.p[c.truth],4)+' − 1 = '+f(c.gradients[3][c.truth],4)+'.';
    if(l===0)return 'The input gradient gives the local change in loss per unit of standardized input. Inputs stay fixed during training.';
    return axes[l]+': '+c.gradients[l].filter(v=>v!==0).length+' of '+c.gradients[l].length+' neurons pass a nonzero loss gradient through ReLU.';
  }
  if(!l)return (s.customTrace?'Your input':'Sample '+(s.sample+1))+' supplies '+pred.a[0].length+' standardized inputs.';
  if(l===3)return 'Softmax assigns '+pct(pred.p[c.winner])+' to '+ds.labels[c.winner]+'. '+(s.customTrace?'Selected training target: ':'Dataset label: ')+ds.labels[c.truth]+'.';
  return axes[l]+': '+pred.a[l].filter(x=>x>0).length+' of '+pred.a[l].length+' neurons fire. ReLU sets the others to zero.';
}
export function signalPanel(ctx,c){
  const {s,ds,pred,run,layers}=ctx;
  let detail='';
  if(s.tracePinned){
    const {l,i,j}=s.sel;
    if(j!==undefined){
      const a=pred.a[l][i],w=layers[l].weights[i*run.shape[l+1]+j],error=c.gradients[l+1][j];
      detail=unitName(ds,l,i)+' → '+unitName(ds,l+1,j)+' · '+(c.back?'Weight × error: '+f(w,3)+' × '+f(error,3)+' = '+sign(w*error):'Activation × weight: '+f(a,3)+' × '+f(w,3)+' = '+sign(a*w));
    }else{
      detail=axes[l]+' · '+unitName(ds,l,i)+' · '+(c.back?'Loss derivative '+sign(c.gradients[l][i]):l===0?'Standardized input '+sign(pred.a[l][i]):l===3?'Probability '+pct(pred.p[i]):'ReLU('+f(pred.z[l-1][i],3)+') = '+f(pred.a[l][i],3));
    }
  }
  const targetSelect=s.customTrace&&c.back?'<label>Training target <select id="traceTarget">'+ds.labels.map((label,i)=>'<option value="'+i+'" '+(i===c.truth?'selected':'')+'>'+esc(label)+'</option>').join('')+'</select></label>':'';
  return '<section class="scope '+(c.back?'back':'forward')+'" id="scope"><div class="scope-header"><div><p class="scope-kicker">Signal inspector</p><h2>'+ (c.back?'How error travels back':'How this input travels')+'</h2></div><div class="switchgroup" aria-label="Pass direction">'+['forward','back'].map((v,i)=>'<button data-direction="'+v+'" aria-pressed="'+((c.back?1:0)===i)+'">'+(i?'Backward':'Forward')+'</button>').join('')+'</div></div><div class="source-strip"><label>Input sample <select id="sample">'+(s.customTrace?'<option value="custom">Your edited input</option>':'')+ds.valid.map((_,i)=>'<option value="'+i+'" '+(i===s.sample?'selected':'')+'>#'+String(i+1).padStart(3,'0')+' · '+esc(ds.labels[ds.vy[i]])+'</option>').join('')+'</select></label>'+targetSelect+(ds.image?'<canvas id="pixel" width="8" height="8" class="digit source-pixel" aria-label="Select an input pixel"></canvas>':'')+'<span>Predicted <b>'+esc(ds.labels[c.winner])+'</b> · '+pct(ctx.pred.p[c.winner])+'</span><button id="lab">Edit input</button></div><div class="map-surface">'+wiring(ctx,c,false)+wiring(ctx,c,true)+'</div>'+(detail?'<div class="pin-read">'+esc(detail)+'</div>':'')+legend(c.back)+'<p class="scope-key">'+(c.back?'Node values show loss derivatives (δ). Wire width shows relative |weight × downstream error| within each layer pair. At hidden neurons, ReLU blocks the error when the pre-activation is zero or negative.':'Wire width shows relative |input × weight| within each layer pair. A filled hidden neuron has a positive ReLU output.')+' Showing '+c.wires.length+' selected connections.</p><div class="scope-player"><button id="sendPulse" class="primary">Play signal</button><button id="stepPulse">Step</button><output id="passRead" aria-live="polite">'+esc(narration(ctx,c,null))+'</output></div></section>';
}
export function wirePlayback(ctx,c){
  const scope=document.getElementById('scope');
  const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
  let step=-1,timer;
  const read=document.getElementById('passRead'),play=document.getElementById('sendPulse');
  function show(k){
    step=k;
    const layer=c.back?3-k:k;
    scope.querySelectorAll('[data-node]').forEach(node=>node.classList.toggle('lit',+node.dataset.node.split(',')[0]===layer));
    scope.querySelectorAll('[data-edge]').forEach(edge=>edge.classList.toggle('sending',Math.min(2,k)===+edge.style.getPropertyValue('--phase')&&k<3));
    read.textContent=narration(ctx,c,k);
  }
  function halt(){clearInterval(timer);timer=null;play.textContent='Play signal'}
  play.onclick=()=>{
    if(timer){halt();return}
    show(0);play.textContent='Pause signal';
    timer=setInterval(()=>{if(!scope.isConnected||step===3){halt();return}show(step+1);if(step===3)halt()},reduced?1200:940);
  };
  document.getElementById('stepPulse').onclick=()=>{halt();show((step+1)%4)};
  scope.querySelectorAll('[data-direction]').forEach(b=>b.onclick=()=>{halt();ctx.s.direction=b.dataset.direction;ctx.change()});
  // One finite pass on entry or a new input, including keyboard-readable stage text.
  const key=[ctx.run.id,ctx.s.sample,c.back].join(':');
  if(!reduced&&!ctx.s.playing&&ctx.s.lastSignal!==key){ctx.s.lastSignal=key;play.click()}
}
