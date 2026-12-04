export const sum = items => items.reduce((a,b)=>a+b,0);
export const normalize = (row,ds) => row.map((v,i)=>(v-ds.mean[i])/ds.scale[i]);
export function unflatten(values,shape){
  let offset=0;
  return shape.slice(1).map((width,l)=>{
    const weights=values.subarray(offset,offset+width*shape[l]); offset+=weights.length;
    const bias=values.subarray(offset,offset+width); offset+=width;
    return {weights,bias};
  });
}
export function forward(input,layers){
  const a=[input],z=[];
  for(let l=0;l<layers.length;l++){
    const {weights,bias}=layers[l], width=bias.length, raw=Array.from(bias);
    for(let i=0;i<a[l].length;i++)for(let j=0;j<width;j++)raw[j]+=weights[i*width+j]*a[l][i];
    z.push(raw);
    if(layers.length-1===l){
      const peak=Math.max(...raw), ex=raw.map(v=>Math.exp(v-peak)), total=sum(ex);a.push(ex.map(v=>v/total));
    }else a.push(raw.map(v=>Math.max(0,v)));
  }
  return {a,z,p:a[a.length-1]};
}
export function evaluate(ds,layers){
  const matrix=ds.labels.map(()=>ds.labels.map(()=>0)), misses=[]; let correct=0;
  ds.valid.forEach((row,i)=>{
    const {p}=forward(normalize(row,ds),layers),winner=p.indexOf(Math.max(...p)),actual=ds.vy[i];
    matrix[actual][winner]++;
    if(winner===actual)correct++;else misses.push({i,actual,winner,prob:p[winner]});
  });
  return {matrix,misses:misses.sort((a,b)=>b.prob-a.prob),accuracy:correct/ds.valid.length};
}
export const paramCount=shape=>sum(shape.slice(1).map((n,l)=>(shape[l]+1)*n));
export const weightCount=shape=>sum(shape.slice(1).map((n,l)=>shape[l]*n));
export function seeded(seed){
  let k=seed>>>0;
  return ()=>{k=(Math.imul(k,1664525)+1013904223)>>>0;return k/4294967296};
}
export function shuffle(list,rng){
  for(let i=list.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[list[i],list[j]]=[list[j],list[i]]}return list;
}
export function decodeFrames(ds){
  if(ds.frames)return ds.frames;
  const bytes=Uint8Array.from(atob(ds.weights),s=>s.charCodeAt(0)),flat=new Float32Array(bytes.buffer),n=paramCount(ds.shape);
  return ds.loss.map((_,i)=>flat.subarray(i*n,(i+1)*n));
}
export async function loadDemo(key){
  const res=await fetch('./data/'+key+'.json.gz');
  if(!res.ok)throw Error('Could not load the reference run.');
  const bytes=new Uint8Array(await res.arrayBuffer());
  const ds=bytes[0]===31&&bytes[1]===139?await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).json():JSON.parse(new TextDecoder().decode(bytes));
  const frames=decodeFrames(ds); delete ds.weights;
  return {ds,run:{id:key,dsId:key,name:ds.title,shape:ds.shape,frames,loss:ds.loss,reference:true,seed:key==='v'?441:7}};
}
export function readCSV(text){
  const rows=[];let row=[],cell='',quoted=false;
  for(let i=0;i<text.length;i++){
    const ch=text[i];
    if(ch==='"'&&quoted&&text[i+1]==='"'){cell+='"';i++}
    else if(ch==='"'&&(quoted||!cell))quoted=!quoted;
    else if(ch===','&&!quoted){row.push(cell.trim());cell=''}
    else if((ch==='\r'||ch==='\n')&&!quoted){if(ch==='\r'&&text[i+1]==='\n')i++;row.push(cell.trim());if(row.some(Boolean))rows.push(row);row=[];cell=''}
    else cell+=ch;
  }
  if(quoted)throw Error('A quoted CSV field is unfinished.');
  row.push(cell.trim());if(row.some(Boolean))rows.push(row);
  return rows;
}
export function prepareCSV(rows,target,title){
  if(rows.length<11)throw Error('Include a header and at least 10 examples.');
  const head=rows[0],indexes=head.map((_,i)=>i).filter(i=>i!==target);
  if(!indexes.length||indexes.length>128||new Set(head).size!==head.length||head.some(h=>!h))throw Error('Use unique column names and 1–128 feature columns.');
  const labels=[],groups=new Map(),rng=seeded(42);
  rows.slice(1).forEach((r,i)=>{
    if(r.length!==head.length||!r[target])throw Error('Check column count and target on row '+(i+2)+'.');
    const x=indexes.map(j=>{const n=Number(r[j]);if(!r[j]||!Number.isFinite(n))throw Error('Row '+(i+2)+', '+head[j]+': enter a finite number.');return n});
    if(!groups.has(r[target])){groups.set(r[target],[]);labels.push(r[target])}groups.get(r[target]).push(x);
  });
  if(labels.length<2||labels.length>32)throw Error('Choose a classification target with 2–32 distinct labels.');
  const train=[],valid=[],ty=[],vy=[];
  labels.forEach((label,c)=>{const items=shuffle(groups.get(label),rng);if(items.length<2)throw Error('Each class needs at least two examples.');const n=Math.max(1,Math.round(.2*items.length));items.forEach((r,i)=>{(i<n?valid:train).push(r);(i<n?vy:ty).push(c)})});
  const mean=indexes.map((_,j)=>sum(train.map(r=>r[j]))/train.length),scale=mean.map((m,j)=>Math.sqrt(sum(train.map(r=>(r[j]-m)**2))/train.length)||1);
  return {key:crypto.randomUUID(),title,features:indexes.map(j=>head[j]),labels,train,valid,ty,vy,mean,scale,image:false,source:'Imported CSV · stratified split · seed 42'};
}
