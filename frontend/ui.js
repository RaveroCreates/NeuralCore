export const $=id=>document.getElementById(id);
export const esc=v=>String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export const f=(v,n=3)=>Number(v).toFixed(n), sign=v=>(v<0?'−':'+')+f(Math.abs(v)),pct=v=>f(v*100,1)+'%';
export const opt=(v,label)=>'<option value="'+esc(v)+'">'+esc(label)+'</option>';
export const icons={
 network:'<path d="m4 5 7 7-7 7m7-7 9-8m-9 8 9 8M4 5l16 15M4 19 20 4"/><circle cx="4" cy="5" r="2"/><circle cx="4" cy="19" r="2"/><circle cx="11" cy="12" r="2"/><circle cx="20" cy="4" r="2"/><circle cx="20" cy="20" r="2"/>',
 insights:'<path d="M3 20h18M5 16l5-7 4 3 6-8"/><circle cx="10" cy="9" r="1.5"/>',
 data:'<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v13c0 4 16 4 16 0V5M4 11c0 4 16 4 16 0"/>',
 runs:'<path d="M4 4v16h16M8 14l3-4 3 2 6-7"/>',
 predict:'<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2"/><path d="M12 2v4m0 12v4M2 12h4m12 0h4"/>',
 layers:'<path d="m3 8 9-5 9 5-9 5zM3 12l9 5 9-5M3 16l9 5 9-5"/>'
};
export function icon(id){return '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'+icons[id]+'</svg>'}
export function metrics(items){return '<div class="card metrics">'+items.map(([label,value,note])=>'<div><span class="label">'+esc(label)+'</span><b class="metricvalue">'+esc(value)+'</b><span class="micro">'+esc(note)+'</span></div>').join('')+'</div>'}
export function readouts(items){return '<div class="readouts">'+items.map(([k,v])=>'<div><b>'+esc(v)+'</b><small>'+esc(k)+'</small></div>').join('')+'</div>'}
export function bars(names,values){const top=values.indexOf(Math.max(...values));return names.map((n,i)=>'<div class="barrow '+(i===top?'top':'')+'"><span>'+esc(n)+'</span><span class="track"><i style="width:'+Math.min(100,Math.max(0,values[i]*100))+'%"></i></span><output>'+pct(values[i])+'</output></div>').join('')}
export function lossChart(run,e){
 const w=440,h=81,max=Math.max(.001,...run.loss.flat()),end=run.loss.length-1,xx=i=>3+(w-6)*i/Math.max(1,end),yy=v=>h-4-v/max*(h-9);
 const paths=[0,1].map((k)=>'<path d="'+run.loss.map((v,i)=>(i?'L':'M')+xx(i).toFixed(1)+' '+yy(v[k]).toFixed(1)).join(' ')+'" fill="none" stroke="'+(k?'#f3b884':'#ae9cff')+'" stroke-width="2" '+(k?'stroke-dasharray="5 3"':'')+'/>').join('');
 return '<svg class="chart" viewBox="0 0 440 86" preserveAspectRatio="none" aria-label="Training and validation cross-entropy by epoch">'+[8,43,77].map(y=>'<path d="M0 '+y+'h440" stroke="#343947" stroke-dasharray="2 4"/>').join('')+paths+'<path d="M'+xx(e)+' 2v79" stroke="#c2cadb" opacity=".7"/></svg><div class="legend"><span>━ Train '+f(run.loss[e][0])+'</span><span>┄ Validation '+f(run.loss[e][1])+'</span></div>';
}
export function download(name,object){const url=URL.createObjectURL(new Blob([JSON.stringify(object)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
export function drawPixels(canvas,raw){canvas.width=canvas.height=8;const ctx=canvas.getContext('2d');raw.forEach((v,i)=>{let n=Math.round(18+Math.min(1,Math.max(0,v/16))*232);ctx.fillStyle='rgb('+[n,n,n].join(',')+')';ctx.fillRect(i%8,i>>3,1,1)})}
