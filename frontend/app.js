import {exhibit} from './exhibit.js';
import {$,esc,opt,f,pct,icon,metrics,lossChart,download} from './ui.js';
import {loadDemo,unflatten,normalize,forward,evaluate,paramCount,weightCount,prepareCSV,readCSV} from './model.js';
import {networkPage} from './network.js';
import {insightsPage,datasetPage,predictionPage} from './pages.js';

const datasets=new Map(),runs=new Map(),cache=new Map();
const names={network:'Network inspector',insights:'Learning insights',data:'Datasets',builder:'Model builder',runs:'Run history',predict:'Prediction lab'};
const descriptions={network:'Trace one sample from input to output at any checkpoint.',insights:'Find the changes that mattered and the examples the network missed.',data:'Explore the examples, splits and transformations behind each experiment.',builder:'Configure a dense classifier and train it in your browser.',runs:'Reopen checkpoints and compare your saved experiments.',predict:'Change the inputs and observe the model’s response.'};
const navIcons={network:'network',insights:'insights',data:'data',builder:'layers',runs:'runs',predict:'predict'};
const s={active:'v',dataId:'v',epoch:24,sample:0,sel:{l:1,i:1},pages:[0,0,0,0],tracePinned:false,direction:'forward',delta:false,tableOpen:false,pair:0,sort:'index',compare:0,cell:null,raw:null,split:'train',classFilter:-1,dataPage:0,playing:false};
let page='network',clock=null,db,worker=null,job=null,toastTimer,builderDraft=null;
const toast=msg=>{clearTimeout(toastTimer);$('toast').textContent=msg;$('toast').className='show';toastTimer=setTimeout(()=>$('toast').className='',3500)};
function storage(){return new Promise((resolve,reject)=>{const req=indexedDB.open('neural-studio-v1',1);req.onupgradeneeded=()=>{for(const n of ['datasets','runs'])req.result.createObjectStore(n,{keyPath:n==='runs'?'id':'key'})};req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error)})}
function saved(store){return new Promise((resolve,reject)=>{const q=db.transaction(store).objectStore(store).getAll();q.onsuccess=()=>resolve(q.result);q.onerror=()=>reject(q.error)})}
async function put(store,value){if(!db)return false;try{await new Promise((ok,fail)=>{const tx=db.transaction(store,'readwrite');tx.objectStore(store).put(value);tx.oncomplete=ok;tx.onabort=()=>fail(tx.error);tx.onerror=()=>fail(tx.error)});return true}catch{return false}}
$('dialog').addEventListener('close',()=>{if(!$('dialog').open)$('dialogBody').replaceChildren()});
function dialog(html){$('dialogBody').innerHTML=html;if(!$('dialog').open)$('dialog').showModal()}
const exhibition={sample:0,epoch:24,unit:null};
function route(){
 const next=location.hash.slice(1);
 page=Object.hasOwn(names,next)||next==='trace'?next:'home';
 const exhibitPage=page==='home'||page==='trace';
 stop();
 $('view').onclick=$('view').oninput=null;
 $('view').replaceChildren();
 document.body.dataset.page=page;
 $('nav').hidden=exhibitPage;
 document.querySelector('.heading').hidden=exhibitPage;
 document.querySelectorAll('#nav a,.toplinks a').forEach(link=>{
   const active=link.hash==='#'+page || (link.matches('.toplinks a')&&link.hash==='#network'&&!exhibitPage);
   link.classList.toggle('active',active);
   if(active)link.setAttribute('aria-current','page');else link.removeAttribute('aria-current');
 });
 document.title=(exhibitPage?(page==='home'?'Overview':'Digit atlas'):names[page])+' · Neural Studio';
 render();
 window.scrollTo(0,0);
}
function go(p){if(location.hash==='#'+p)route();else location.hash=p}
function stop(){s.playing=false;clearInterval(clock);clock=null}
function setEpoch(v){stop();const run=runs.get(s.active);s.epoch=Math.max(0,Math.min(run.frames.length-1,Math.round(Number(v)||0)));render()}
function play(){if(s.playing){stop();render();return}const n=runs.get(s.active).frames.length-1;if(!n)return;if(s.epoch>=n)s.epoch=0;s.playing=true;render();clock=setInterval(()=>{s.epoch++;if(s.epoch>=n)stop();render()},320)}
function activate(id,end=false){stop();const run=runs.get(id),ds=datasets.get(run.dsId);
 Object.assign(s,{active:id,customTrace:null,traceTarget:null,tracePinned:false,direction:'forward',epoch:end?run.frames.length-1:Math.min(24,run.frames.length-1),sample:Math.max(0,ds.vy.indexOf(ds.key==='v'?2:ds.image?7:0)),sel:{l:1,i:Math.min(1,run.shape[1]-1)},pages:[0,0,0,0],raw:null,compare:0,cell:null,tableOpen:false});}
function chooseData(id){Object.assign(s,{dataId:id,split:'train',classFilter:-1,dataPage:0});render()}
function updateRuns(){const select=$('run');select.innerHTML=[...runs.values()].map(v=>opt(v.id,v.name)).join('');select.value=s.active}
function reportFor(ds,run,layers){const key=run.id+'@'+s.epoch;if(!cache.has(key)){if(cache.size>100)cache.delete(cache.keys().next().value);cache.set(key,evaluate(ds,layers))}return cache.get(key)}
function render(){
 if(page==='home'||page==='trace'){
   const ds=datasets.get('d'),run=runs.get('d');
   return exhibit({ds,run,openDigit:(sample,epoch)=>{activate('d');s.sample=sample;s.epoch=epoch;s.sel={l:3,i:forward(normalize(ds.valid[sample],ds),unflatten(run.frames[epoch],run.shape)).p.reduce((best,v,i,a)=>v>a[best]?i:best,0)};go('network')}},exhibition,page==='trace');
 }
 const run=runs.get(s.active);if(!run)return;const ds=datasets.get(run.dsId),layers=unflatten(run.frames[s.epoch],run.shape),old=unflatten(run.frames[Math.max(0,s.epoch-1)],run.shape);
 const row=page==='network'&&s.customTrace?s.customTrace:ds.valid[s.sample];
 const pred=forward(normalize(row,ds),layers),report=reportFor(ds,run,layers);
 $('view').onclick=$('view').oninput=null;
 $('eyebrow').textContent=page==='network'?(run.reference?'Reference experiment':'Browser experiment')+' / '+ds.labels.length+' classes':page==='insights'?'Experiment analysis':page==='predict'?'Local inference':'Workspace';
 $('title').textContent=page==='network'?run.name:names[page];$('subtitle').textContent=descriptions[page];$('runTools').hidden=!['network','insights','predict'].includes(page);updateRuns();
 const delta=run.loss[0][1]-run.loss[s.epoch][1];
 const stats=metrics([['Validation accuracy',pct(report.accuracy),ds.valid.length+' held-out samples'],['Validation loss',f(run.loss[s.epoch][1]),(delta>=0?'↓ ':'↑ ')+f(Math.abs(delta))+' since epoch 0'],['Epoch',s.epoch+' / '+(run.frames.length-1),'Selected checkpoint'],['Parameters',paramCount(run.shape).toLocaleString(),run.shape.join(' → ')]]);
 const ctx={s,ds,run,layers,old,pred,report,datasets,runs,go,change:render,metrics:stats,goData:chooseData,importCSV,play,setEpoch};
 if(page==='network')networkPage(ctx);else if(page==='insights')insightsPage(ctx);else if(page==='data')datasetPage(ctx);else if(page==='predict')predictionPage(ctx);else if(page==='builder')builder();else historyPage();
}
function formMarkup(){
 const b=builderDraft??{dataset:s.dataId,h1:16,h2:8,epochs:64,rate:.03,seed:42,name:''};
 if(!datasets.has(b.dataset))b.dataset='v';
 return '<form class="newform" id="config"><label class="field">Dataset<select name="ds">'+[...datasets.values()].map(ds=>opt(ds.key,ds.title)).join('')+'</select></label><div class="formgrid">'+[['h1','Hidden layer 1',b.h1,1,64,1],['h2','Hidden layer 2',b.h2,1,64,1],['epochs','Epochs',b.epochs,1,512,1],['rate','Learning rate',b.rate,.0001,1,.0001],['seed','Random seed',b.seed,0,2147483647,1]].map(([n,l,v,min,max,step])=>'<label class="field">'+l+'<input type="number" required name="'+n+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+v+'"></label>').join('')+'<label class="field">Run name<input name="name" maxlength="60" value="'+esc(b.name)+'" placeholder="Optional"></label></div><div id="diagram" class="shape"></div><p class="subtext sectiongap" id="cost"></p><p class="subtext">CPU · mini-batch SGD (32) · ReLU · softmax cross-entropy. Keep this tab open while training.</p><div class="formfoot"><button type="button" id="configExport">Export settings</button><button class="primary" type="submit">▷ Train in browser</button></div><p class="error sectiongap" role="alert" id="formError"></p></form>';
}
function wireForm(){const form=$('config');form.elements.ds.value=builderDraft?.dataset||s.dataId;
 function settings(){const v=form.elements;return {dataset:v.ds.value,h1:+v.h1.value,h2:+v.h2.value,epochs:+v.epochs.value,rate:+v.rate.value,seed:+v.seed.value,name:v.namedItem('name').value.trim()}}
 function update(){const c=settings(),ds=datasets.get(c.dataset),shape=[ds.features.length,c.h1,c.h2,ds.labels.length],n=paramCount(shape);builderDraft=c;$('diagram').innerHTML=shape.map((v,i)=>'<span>'+esc(['Input','ReLU','ReLU','Softmax'][i])+' '+esc(v)+'</span>').join(' → ');$('cost').textContent=n.toLocaleString()+' parameters · '+f(n*(1+c.epochs)*4/1048576,2)+' MiB of checkpoint weights.';return {c,ds,shape}}
 form.oninput=update;form.onchange=update;update();$('configExport').onclick=()=>{if(!form.reportValidity())return;const {c,shape}=update();download('neural-studio-config.json',{...c,shape,activation:'relu',output:'softmax',batch:32})};
 form.onsubmit=ev=>{ev.preventDefault();const {c,ds,shape}=update();if(paramCount(shape)*(c.epochs+1)*4>64*1048576){$('formError').textContent='This setup exceeds the 64 MiB browser checkpoint budget. Reduce epochs or layer width.';return}if($('dialog').open)$('dialog').close();start(ds,c,shape)};
}
function builder(){
 if(job){$('view').innerHTML='<section class="card pad"><h2>Training in this browser</h2><p class="subtext">Open Run history for the current epoch and cancellation controls.</p><button id="showjob" class="sectiongap">View run</button></section>';$('showjob').onclick=()=>go('runs');return}
 $('view').innerHTML='<div class="grid2"><section class="card pad"><h2>Architecture and training</h2>'+formMarkup()+'</section><section class="card pad"><h2>What gets recorded</h2><div class="listline"><span>Layer state</span><span class="mono">Weights + biases</span></div><div class="listline"><span>Frequency</span><span class="mono">Every epoch</span></div><div class="listline"><span>Evaluation</span><span class="mono">Held-out validation</span></div><div class="listline"><span>Storage</span><span class="mono">This browser</span></div><p class="subtext sectiongap">Use the same dataset and seed to compare architectures. Open a completed run to inspect any checkpoint, including initialization.</p></section></div>';wireForm();
}
function newRun(){if(job){go('runs');return}if(page==='builder'){$('config').elements.ds.focus();return}stop();dialog('<h2>New training run</h2>'+formMarkup());wireForm()}
function start(ds,config,shape){
 if(worker)return;stop();let w;
 try{w=new Worker(new URL('trainer.js',import.meta.url),{type:'module'})}catch(err){toast(err.message);return}
 const out={id:crypto.randomUUID(),dsId:ds.key,name:config.name||ds.title+' · local run',shape,frames:[],loss:[],reference:false,config,created:Date.now()};
 job={out,total:config.epochs};worker=w;
 w.onmessage=async({data:m})=>{if(w!==worker)return;if(m.error){finishError(m.error);return}if(m.done){worker.terminate();worker=null;job=null;runs.set(out.id,out);const stored=await put('runs',out);activate(out.id,true);toast(stored?'Run saved in this browser.':'Run completed in this session. Browser storage was unavailable.');go('network');return}
 out.frames.push(m.frame);out.loss.push(m.loss);if(page==='runs')updateJob()};
 w.onerror=e=>finishError(e.message||'Training worker failed.');
 w.postMessage({ds:{train:ds.train,valid:ds.valid,ty:ds.ty,vy:ds.vy,mean:ds.mean,scale:ds.scale},shape,epochs:config.epochs,rate:config.rate,seed:config.seed});
 go('runs');
}
function finishError(message){worker?.terminate();worker=null;job=null;render();dialog('<h2>Training stopped</h2><p class="error sectiongap">'+esc(message)+'</p>')}
function updateJob(){if(!job||!$('jobProgress'))return;const e=Math.max(0,job.out.frames.length-1);$('jobProgress').value=e;$('jobEpoch').textContent=e+' / '+job.total;$('jobLoss').textContent=job.out.loss.length?'Validation loss '+f(job.out.loss.at(-1)[1]):'Preparing data…';if(job.out.loss.length&&(!job.chartTime||performance.now()-job.chartTime>180||e===job.total||!$('jobChart').firstChild)){job.chartTime=performance.now();$('jobChart').innerHTML=lossChart(job.out,e)}}
function exportModel(run){
 const ds=datasets.get(run.dsId),e=run.id===s.active?s.epoch:run.frames.length-1;
 download('neural-studio-model-epoch-'+e+'.json',{version:1,architecture:run.shape,hiddenActivation:'relu',outputActivation:'softmax',features:ds.features,labels:ds.labels,preprocessing:{center:ds.mean,scale:ds.scale},epoch:e,layers:unflatten(run.frames[e],run.shape).map(l=>({weights:Array.from(l.weights),bias:Array.from(l.bias)})),weightLayout:'input-major'});
}
function historyPage(){
 const items=[...runs.values()].reverse();
 $('view').innerHTML=(job?'<section class="card pad"><div class="sectionhead"><h2>'+esc(job.out.name)+'</h2><button id="cancel">Stop training</button></div><p class="mono" id="jobEpoch"></p><progress id="jobProgress" max="'+job.total+'"></progress><p class="subtext" id="jobLoss"></p><div id="jobChart"></div></section>':'')+
 '<section class="card sectiongap"><div class="sectionhead pad"><h2>Experiments</h2><span class="small">'+items.length+' runs</span></div><div class="tablewrap"><table><thead><tr><th>Run</th><th>Source</th><th>Architecture</th><th>Epochs</th><th>Final val. loss</th><th></th><th></th></tr></thead><tbody>'+items.map(run=>'<tr><td>'+esc(run.name)+'</td><td>'+(run.reference?'Reference':'Browser')+'</td><td class="mono">'+run.shape.join(' → ')+'</td><td>'+ (run.frames.length-1)+'</td><td>'+f(run.loss.at(-1)[1])+'</td><td><button class="tablebtn" data-open="'+run.id+'">Inspect</button></td><td><button class="tablebtn" data-export="'+run.id+'">Export model</button></td></tr>').join('')+'</tbody></table></div></section><p class="bottomnote">Export uses the selected checkpoint for the active run and the final checkpoint for other runs. Browser runs and imported datasets are stored on this device.</p>';
 if(job){updateJob();$('cancel').onclick=async()=>{const out=job.out;worker.terminate();worker=null;job=null;if(out.frames.length){out.name+=' (stopped)';runs.set(out.id,out);const persisted=await put('runs',out);toast(persisted?'Stopped. Completed checkpoints saved.':'Stopped. Checkpoints kept in this session.')}render()}}
 $('view').onclick=ev=>{const b=ev.target.closest('button');if(b?.dataset.open){activate(b.dataset.open,true);go('network')}if(b?.dataset.export)exportModel(runs.get(b.dataset.export))};
}
function importCSV(){
 dialog('<h2>Import a dataset</h2><p class="subtext sectiongap">Choose a CSV with a header, numeric input columns and a classification target. Imports stay on this device.</p><div class="field sectiongap"><label for="file">CSV file</label><input id="file" type="file" accept=".csv,text/csv"></div><div id="csvSetup"></div><p id="csvError" role="alert" class="error sectiongap"></p>');
 $('file').onchange=async()=>{const file=$('file').files[0];if(!file)return;$('csvSetup').replaceChildren();$('csvError').textContent='';try{
 if(file.size>8*1024*1024)throw Error('Choose a CSV up to 8 MiB for browser training.');
 const rows=readCSV((await file.text()).replace(/^\uFEFF/,''));if(!rows.length||rows[0].length<2)throw Error('CSV needs a header, features and a target.');
 if(rows.length>30001)throw Error('This browser preview supports up to 30,000 examples.');
 $('csvSetup').innerHTML='<p class="subtext sectiongap">'+(rows.length-1)+' examples · '+rows[0].length+' columns</p><label class="field sectiongap">Target column<select id="target">'+rows[0].map((v,i)=>opt(i,v)).join('')+'</select></label><button class="primary sectiongap" id="addData">Add dataset</button>';$('target').value=rows[0].length-1;
 $('addData').onclick=async()=>{try{const ds=prepareCSV(rows,+$('target').value,file.name.replace(/\.csv$/i,''));datasets.set(ds.key,ds);const stored=await put('datasets',ds);builderDraft=null;chooseData(ds.key);$('dialog').close();toast(stored?'Dataset saved.':'Dataset is available for this session.');go('data')}catch(e){$('csvError').textContent=e.message}};
 }catch(e){$('csvError').textContent=e.message}};
}
async function init(){
 $('nav').innerHTML=Object.entries(names).map(([id,label])=>'<a href="#'+id+'" data-id="'+id+'">'+icon(navIcons[id])+'<span>'+label+'</span></a>').join('');
 const demo=await Promise.all(['v','d'].map(loadDemo));for(const {ds,run} of demo){datasets.set(ds.key,ds);runs.set(run.id,run)}
 try{db=await storage();for(const ds of await saved('datasets'))datasets.set(ds.key,ds);for(const r of await saved('runs'))if(datasets.has(r.dsId))runs.set(r.id,r)}catch{toast('Browser storage unavailable. Runs will stay in this session.')}
 exhibition.sample=Math.max(0,datasets.get('d').vy.indexOf(7));$('new').onclick=newRun;$('run').onchange=()=>{activate($('run').value);render()};activate('v');
 window.addEventListener('hashchange',route);$('loading').hidden=true;$('app').hidden=false;route();
}
init().catch(e=>{$('loading').textContent='Could not open the workspace. '+e.message});
