import {forward,normalize,paramCount,seeded,shuffle,unflatten} from './model.js';
self.onmessage=({data:{ds,shape,epochs,rate,seed}})=>{
 try{
  const rng=seeded(seed),flat=new Float32Array(paramCount(shape)),layers=unflatten(flat,shape);
  layers.forEach(({weights},l)=>{const bound=Math.sqrt(6/(shape[l]+shape[l+1]));for(let i=0;i<weights.length;i++)weights[i]=(rng()*2-1)*bound});
  const xs=ds.train.map(r=>normalize(r,ds)),vs=ds.valid.map(r=>normalize(r,ds)),idx=xs.map((_,i)=>i),batch=32;
  const grads=unflatten(new Float32Array(flat.length),shape);
  function loss(rows,ys){return rows.reduce((v,x,i)=>v-Math.log(Math.max(1e-15,forward(x,layers).p[ys[i]])),0)/rows.length}
  function record(epoch){const out=flat.slice();self.postMessage({epoch,frame:out,loss:[loss(xs,ds.ty),loss(vs,ds.vy)]},[out.buffer])}
  record(0);
  for(let epoch=1;epoch<=epochs;epoch++){
   shuffle(idx,rng);
   for(let start=0;start<idx.length;start+=batch){
    const ids=idx.slice(start,start+batch);grads.forEach(g=>{g.weights.fill(0);g.bias.fill(0)});
    for(const k of ids){
     const {a,p}=forward(xs[k],layers);let delta=p.slice();delta[ds.ty[k]]--;
     for(let l=layers.length-1;l>=0;l--){
      const g=grads[l],width=delta.length,back=new Float64Array(a[l].length);
      for(let j=0;j<width;j++)g.bias[j]+=delta[j];
      for(let i=0;i<a[l].length;i++)for(let j=0;j<width;j++){const n=i*width+j;g.weights[n]+=a[l][i]*delta[j];if(l&&a[l][i]>0)back[i]+=layers[l].weights[n]*delta[j]}
      delta=back;
     }
    }
    layers.forEach((layer,l)=>{for(const field of ['weights','bias'])for(let i=0;i<layer[field].length;i++)layer[field][i]-=rate*grads[l][field][i]/ids.length});
   }
   if(flat.some(n=>!Number.isFinite(n)))throw Error('Non-finite weights. Reduce the learning rate or check feature values.');
   record(epoch);
  }
  self.postMessage({done:true})
 }catch(err){self.postMessage({error:err.message})}
};
