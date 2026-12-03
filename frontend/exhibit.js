import {forward,normalize,unflatten} from './model.js';
import {$,esc,pct,f} from './ui.js';

const ink=['#faab70','#df9677','#9fabbc','#8ed5c8'];
const labels=['Input pixels','Hidden layer 1','Hidden layer 2','Class scores'];
const clamp=x=>Math.max(0,Math.min(1,x));
const winner=p=>p.indexOf(Math.max(...p));
const order=values=>Array.from(values,(v,i)=>({v,i})).sort((a,b)=>b.v-a.v);
const button=(label,attrs)=>'<button type="button" '+attrs+'>'+label+'</button>';

function sheetDiagram(shape,pass,layers,raw){
  const sheets=[],links=[],points=[];
  const dimensions=[[8,8],[4,4],[4,3],[2,5]];
  const origins=[[26,202],[161,153],[279,109],[399,65]];
  for(let l=0;l<4;l++){
    const [cols,rows]=dimensions[l],[ox,oy]=origins[l],step=l===0?10.3:l===3?11.5:14;
    const pos=(c,r)=>[ox+(c+r)*step,oy+(r-c)*step*.55];
    const point=(c,r)=>pos(c,r).join(',');
    const boundary=[point(-.55,-.55),point(cols-.45,-.55),point(cols-.45,rows-.45),point(-.55,rows-.45)].join(' ');
    const values=l?pass.a[l]:raw,peak=Math.max(.001,...values);
    let cells='';
    points[l]=[];
    for(let i=0;i<shape[l];i++){
      const c=i%cols,r=Math.floor(i/cols),v=clamp(values[i]/peak),[x,y]=pos(c,r);
      points[l].push([x,y]);
      if(!l){
        const square=[point(c-.44,r-.44),point(c+.44,r-.44),point(c+.44,r+.44),point(c-.44,r+.44)].join(' ');
        cells+='<polygon points="'+square+'" fill="'+(v?ink[l]:'#4b403a')+'" fill-opacity="'+(.35+.65*v)+'" '+(v?'style="fill:rgb('+[50+205*v,43+132*v,37+72*v].map(Math.round).join(',')+')"':'')+'/>';
      }else{
        cells+='<circle cx="'+x+'" cy="'+y+'" r="'+(2.6+3.7*v)+'" fill="'+ink[l]+'" fill-opacity="'+(.16+.84*v)+'" stroke="'+ink[l]+'" stroke-opacity=".45" stroke-width=".65"/>';
      }
    }
    sheets.push('<g class="sheet sheet-'+l+'" style="--stage:'+l+'"><polygon points="'+boundary+'" fill="#171b20" fill-opacity=".91" stroke="'+ink[l]+'" stroke-opacity=".48"/>'+cells+'</g>');
  }
  for(let l=0;l<3;l++){
    const targets=order(pass.a[l+1]).slice(0,l===2?2:4);
    for(const target of targets){
      const values=pass.a[l].map((a,i)=>Math.abs(a*layers[l].weights[i*shape[l+1]+target.i]));
      for(const {i,v} of order(values).slice(0,3)){
        if(!v)continue;
        const [x,y]=points[l][i],[u,t]=points[l+1][target.i];
        const path='M'+x+' '+y+' C'+(x+50)+' '+(y-15)+' '+(u-44)+' '+(t+19)+' '+u+' '+t;
        links.push('<path d="'+path+'" fill="none" stroke="'+ink[l+1]+'" stroke-opacity=".35" stroke-width="1"/><path class="signal" style="--stage:'+l+'" d="'+path+'" pathLength="1" fill="none" stroke="'+ink[l+1]+'" stroke-width="1.7"/>');
      }
    }
  }
  return '<svg class="exhibit-svg" viewBox="0 0 506 307" role="img" aria-label="Digit pixel grid and three neural layers with the largest absolute contributions into selected active units">'+links.join('')+sheets.join('')+
  '<g class="art-notes"><path d="M85 247v20h-53 M237 175v47h18 M344 131v61h20 M456 65V27h17"/><text x="31" y="285">8 × 8 pixels</text><text x="225" y="240">16 units</text><text x="335" y="211">12 units</text><text x="402" y="19">10 outputs</text></g></svg>';
}
function chart(values,epoch){
  const x=i=>6+468*i/Math.max(1,values.length-1),y=v=>104-92*v;
  const points=values.map((v,i)=>(i?'L':'M')+x(i).toFixed(2)+' '+y(v).toFixed(2)).join(' ');
  return '<svg viewBox="0 0 480 120" class="prob-chart" role="img" aria-label="Probability of the true digit at every checkpoint">'+[0,.5,1].map(v=>'<path d="M6 '+y(v)+'h468" stroke="#32373b" stroke-dasharray="2 5"/>').join('')+'<path d="'+points+'" fill="none" stroke="#eaa576" stroke-width="2.5"/><path d="M'+x(epoch)+' 7v100" stroke="#bbb5ad" stroke-dasharray="3 4"/><circle cx="'+x(epoch)+'" cy="'+y(values[epoch])+'" r="4" fill="#ffc8a1"/></svg>';
}
function grid(values,kind){
  const peak=Math.max(.000000001,...values.map(Math.abs));
  return '<div class="pixel-map" role="img" aria-label="'+kind+'">'+values.map((v,i)=>'<i title="Row '+(Math.floor(i/8)+1)+', column '+(i%8+1)+' · '+f(v,4)+'" style="--tint:'+(v<0?'239,134,145':'119,175,248')+';--amount:'+(.07+.93*Math.abs(v)/peak)+'"></i>').join('')+'</div>';
}
export function exhibit(ctx, local, detailed){
  const {ds,run,openDigit}=ctx,root=$('view');
  const raw=ds.valid[local.sample],truth=ds.vy[local.sample],epoch=local.epoch;
  const layers=unflatten(run.frames[epoch],run.shape),input=normalize(raw,ds),pass=forward(input,layers);
  const top=winner(pass.p),scores=order(pass.p);
  const trajectory=run.frames.map(frame=>forward(input,unflatten(frame,run.shape)).p[truth]);
  const nextSample=delta=>{local.sample=(local.sample+delta+ds.valid.length)%ds.valid.length;local.unit=null;draw()};
  function draw(){exhibit(ctx,local,detailed)}
  const picker='<div class="sample-select"><button id="prevDigit" aria-label="Previous digit sample">‹</button><span>Sample '+String(local.sample+1).padStart(3,'0')+'</span><button id="nextDigit" aria-label="Next digit sample">›</button></div>';
  const diagram='<div class="exhibit-art" id="exhibitArt"><div class="figuretop"><span>Forward pass</span>'+button('Replay signal','id="replaySignal"')+'</div>'+sheetDiagram(run.shape,pass,layers,raw)+'<div class="figurebottom">'+picker+'<span>Prediction <b>'+esc(ds.labels[top])+'</b></span></div></div>';
  const header=detailed?'<div class="trace-intro"><div><p class="overline">Handwritten digits</p><h1>Inside a prediction.</h1><p>Follow one validation image through both hidden layers and see which pixels affect the result.</p></div><button class="outlineAction" id="openGraph">Inspect full network</button></div><div class="trace-top">'+diagram+'<div class="trace-read"><h2>Reading this digit</h2><p>The dataset labels this image <b>'+esc(ds.labels[truth])+'</b>. At epoch '+epoch+', the network predicts <b>'+esc(ds.labels[top])+'</b>.</p>'+scores.slice(0,3).map(({i,v})=>'<div class="scoreline"><span>'+esc(ds.labels[i])+'</span><i><em style="width:'+100*v+'%"></em></i><b>'+pct(v)+'</b></div>').join('')+'<p class="hint">Lines show the strongest contributions into the selected active units. Dot brightness follows activation.</p></div></div>':
  '<section class="home-hero"><div class="hero-copy"><p class="overline">Neural network visualizer</p><h1>Inside a neural<br><em>network.</em></h1><p class="intro">Follow a handwritten digit from pixels to prediction. See which neurons fire and how their connections change as they learn.</p><div class="hero-actions"><a class="solidAction" href="#trace">Explore a digit</a><a class="textAction" href="#builder">Train a model</a></div></div>'+diagram+'</section>';
  const learning='<section class="lesson"><div><p class="overline">Checkpoint replay</p><h2>When did it learn<br>this <em>'+esc(ds.labels[truth])+'?</em></h2><p>Move through training to see how much probability the model assigns to the correct digit for this image.</p></div><div class="lesson-chart"><div class="chart-title"><span>Probability of digit '+esc(ds.labels[truth])+'</span><strong>'+pct(pass.p[truth])+'</strong></div>'+chart(trajectory,epoch)+'<label class="checkpoint-label" for="exhibitEpoch"><span>Epoch <b>'+epoch+'</b></span><span>of '+(run.frames.length-1)+'</span></label><input type="range" id="exhibitEpoch" aria-label="Digit training checkpoint" value="'+epoch+'" max="'+(run.frames.length-1)+'"></div></section>';
  const explore='<section class="destinations"><h2>Explore the studio</h2><div><a href="#network"><strong>Network inspector</strong><span>Inspect a neuron, its bias and its incoming weights.</span></a><a href="#insights"><strong>Learning insights</strong><span>Compare checkpoints and trace confident mistakes.</span></a><a href="#data"><strong>Datasets</strong><span>Explore examples or bring your own CSV.</span></a></div></section>';
  let internals='';
  if(detailed){
    const unit=local.unit??winner(pass.a[1]),width=run.shape[1],weights=raw.map((_,i)=>layers[0].weights[i*width+unit]);
    const impacts=raw.map((_,i)=>{const altered=input.slice();altered[i]=(0-ds.mean[i])/ds.scale[i];return pass.p[top]-forward(altered,layers).p[top]});
    const sum=pass.z[0][unit]-layers[0].bias[unit],bias=layers[0].bias[unit];
    internals='<section class="inner-maps"><div><p class="overline">Pixel sensitivity</p><h2>Which strokes mattered?</h2><p>Blank one pixel at a time and recompute the probability of '+esc(ds.labels[top])+'. Blue marks a drop, red a rise. Brighter squares mean a larger change.</p>'+grid(impacts,'Pixel removal sensitivity')+'<span class="hint">Largest absolute change · '+(100*Math.max(...impacts.map(Math.abs))).toFixed(2)+' percentage points</span></div><div><p class="overline">Hidden layer 1</p><h2>Inside one neuron</h2><label class="unit-label">Neuron <select id="exhibitUnit">'+pass.a[1].map((_,i)=>'<option value="'+i+'" '+(i===unit?'selected':'')+'>'+String(i+1).padStart(2,'0')+'</option>').join('')+'</select></label><p>Each square is one learned input weight. Blue weights add to the sum for a positive standardized input. Red weights subtract.</p>'+grid(weights,'Signed pixel weights')+'<span class="hint">ReLU('+f(sum,2)+' + '+f(bias,2)+') = '+f(pass.a[1][unit],2)+'</span></div></section>';
  }
  root.innerHTML=header+learning+(detailed?internals:explore)+'<footer class="studio-footer"><span>Neural Studio</span><span>Handwritten digits · UCI / scikit-learn</span></footer>';
  $('prevDigit').onclick=()=>nextSample(-1);$('nextDigit').onclick=()=>nextSample(1);
  $('replaySignal').onclick=()=>{const art=$('exhibitArt');art.classList.remove('running');void art.offsetWidth;art.classList.add('running')};
  const range=$('exhibitEpoch');range.oninput=()=>{root.querySelector('.checkpoint-label b').textContent=range.value};range.onchange=()=>{local.epoch=+range.value;draw();$('exhibitEpoch').focus({preventScroll:true})};
  if(detailed){$('openGraph').onclick=()=>openDigit(local.sample,epoch);$('exhibitUnit').onchange=e=>{local.unit=+e.target.value;draw();$('exhibitUnit').focus({preventScroll:true})}}
}
