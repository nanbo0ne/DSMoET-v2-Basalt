import {$,put,icon,symbols,fmt,dec,api,toast} from './common.js';
import {landscape} from './terrain.js';
import {settings,settingsUI,resources,context,modal,menu} from './settings.js';
import {dashboard,draw,lastDone} from './dashboard.js';
import {initChat,progress,chatChanged} from './chat.js';

let status=null,screen='chat',polling=null,timer,closed=false,dismissed='',loadCommand=null;
const compact=matchMedia('(max-width:880px)');
function narrow(on){
  document.body.classList.toggle('show-rail',on&&compact.matches);
  $('veil').hidden=!(on&&compact.matches);
}
function sidebar(on){
  if(compact.matches)narrow(on);
  else{
    document.body.classList.toggle('collapsed',!on);
    try{localStorage.setItem('ds2.collapse',on?'0':'1')}catch{}
  }
}
function theme(){
  const dark=document.documentElement.dataset.theme==='dark';
  $('theme').replaceChildren(icon(dark?'Sun':'Moon',17));
  $('theme').title=dark?'切换到浅色':'切换到深色';
}
function page(name){
  if(!['chat','perf','api'].includes(name))name='chat';
  screen=name;
  for(const n of ['chat','perf','api'])$(n).hidden=n!==name;
  document.querySelectorAll('nav button').forEach(b=>{
    b.classList.toggle('selected',b.dataset.page===name);
    if(b.dataset.page===name)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');
  });
  narrow(false);menu(false);
  if(location.hash!=='#'+name)history.replaceState(null,'','#'+name);
  if(name==='perf'&&status){draw(status,true);poll()}
}
function setAlert(note=''){
  $('alert').hidden=!note||dismissed===note;put('error-msg',note);
}
function update(m){
  status=m;
  const h=m.system,loading=m.state==='loading',ready=m.state==='ready',leaving=m.state==='unloading';
  const labels={ready:m.active?'生成中':'已就绪',loading:'加载中',unloading:'卸载中',idle:'未加载',error:'加载失败',offline:'已断开'};
  if(ready&&m.active?.metrics.stage==='prefill')labels.ready='预填中';
  if(ready&&m.active&&m.queue.length)labels.ready+=' · '+m.queue.length+' 排队';
  document.body.dataset.state=m.state;put('state',labels[m.state]);
  for(const id of ['model-action','drawer-action']){
    const b=$(id),label=ready?'卸载模型':loading?'取消加载':leaving?'释放中':'加载模型';
    if(b.dataset.label!==label){
      b.dataset.label=label;
      b.replaceChildren(icon(ready?'Unplug':loading||leaving?'Square':'Play',15),document.createTextNode(label));
      b.classList.toggle('primary',!ready&&!loading&&!leaving);
    }
    b.disabled=leaving||m.state==='offline';
  }
  if(!h){setAlert('与本机服务断开，正在尝试重新连接。');return}
  if(!m.error)dismissed='';
  setAlert(m.error);
  $('load-status').hidden=!loading;
  if(loading){
    const p=m.progress;
    put('phase',p.stage+(p.layer?' · '+p.layer+'/43 层':'')+' · '+Math.round(m.loading_s||0)+' 秒');
    put('load-percent',p.percent+'%');$('load-bar').style.width=p.percent+'%';
  }
  resources(m);
  const ctx=fmt(context(m));
  document.querySelectorAll('.ctx').forEach(a=>a.textContent=ctx);
  put('card-vram',dec(h.vram)+' / '+dec(h.vram_total)+' GiB');
  put('card-ram',dec(h.ram)+' / '+dec(h.ram_total)+' GiB');
  put('card-temp',fmt(h.temp)+' °C');
  $('card-vbar').style.width=(100*h.vram/h.vram_total||0)+'%';
  $('card-rbar').style.width=(100*h.ram/h.ram_total||0)+'%';
  $('queue-link').hidden=!m.active;
  put('queue-text',m.queue.length?'1 运行 · '+m.queue.length+' 排队':'1 个请求运行中');
  const j=m.active||lastDone(m),me=j?.metrics;
  put('footer-label',m.active?(me.stage==='prefill'?'正在预填':'正在生成'):j?'上次生成':ready?'等待请求':loading?'正在加载':'本地服务');
  put('footer-speed',me?.stage==='prefill'?'已处理 '+fmt(me.processed)+' / '+fmt(me.prompt):me?.decode!=null?dec(me.decode)+' token/s':'');
  put('footer-ttft',me?.ttft!=null?'首词 '+dec(me.ttft,2)+' s':'');
  put('footer-transfer',me?.expert_mib!=null?'专家传输 '+dec(me.expert_mib)+' MiB/步':'');
  progress();draw(m);
}
async function poll(){
  if(closed)return;
  if(polling)return polling;
  clearTimeout(timer);
  polling=(async()=>{
    try{const m=await api('/api/status'+(screen==='perf'?'?history=1':''),null,AbortSignal.timeout(4500));update(m)}
    catch(err){
      if(err instanceof TypeError&&err.message==='Failed to fetch'||err.name==='TimeoutError')update({state:'offline',queue:[],recent:[]});
      else{console.error(err);setAlert(err.message)}
    }
  })();
  try{await polling}
  finally{polling=null;if(!closed)timer=setTimeout(poll,status?.active?480:status?.state==='loading'?670:1100)}
}
function load(){
  if(!loadCommand){
    loadCommand=api('/api/load',{context:settings.context}).then(async()=>{if(polling)await polling;await poll()})
      .finally(()=>loadCommand=null);
  }
  return loadCommand;
}
async function ensureReady(signal){
  if(!status||status.state==='offline')await poll();
  if(status?.state==='ready')return;
  if(['error','idle'].includes(status?.state))await load();
  while(true){
    signal.throwIfAborted();
    if(status?.state==='ready')return;
    if(status?.state!=='loading')throw new Error(status?.error||'模型未加载或已取消。可用重新生成按钮重试。');
    await new Promise(r=>setTimeout(r,420));
    await poll();
  }
}
async function modelAction(){
  if(!status)return;
  try{
    if(['ready','loading'].includes(status.state)){
      const loading=status.state==='loading';
      if((status.active||loading)&&!await modal(loading?'取消加载？':'卸载模型？','这会停止当前任务和排队中的请求，网页及已有对话仍会保留。','确定'))return;
      await api('/api/unload',{});await poll();
    }else{dismissed='';await load()}
    $('settings').close();
  }catch(e){toast(e.message)}
}
async function quit(){
  if(!await modal('退出本地服务？','将结束所有请求，卸载模型，并关闭网页服务和 API。','退出服务'))return;
  try{
    await api('/api/exit',{});
    closed=true;clearTimeout(timer);$('closed').hidden=false;
  }catch(e){toast(e.message)}
}
async function init(){
  symbols();landscape($('terrain'));theme();dashboard();
  settingsUI(k=>{chatChanged(k);if(status&&k==='context')update(status)});
  const initial=location.hash.slice(1);
  try{document.body.classList.toggle('collapsed',localStorage.getItem('ds2.collapse')==='1')}catch{}
  $('theme').onclick=()=>{
    const next=document.documentElement.dataset.theme==='dark'?'light':'dark';
    document.documentElement.dataset.theme=next;
    try{localStorage.setItem('ds2.theme',next)}catch{}
    theme();
  };
  $('collapse').onclick=$('veil').onclick=()=>sidebar(false);
  $('expand').onclick=()=>sidebar(true);
  compact.onchange=()=>narrow(false);
  document.querySelectorAll('[data-page]').forEach(b=>b.onclick=()=>page(b.dataset.page));
  $('model-action').onclick=$('drawer-action').onclick=modelAction;
  $('reconnect').onclick=()=>location.reload();
  $('power').onclick=quit;
  $('dismiss').onclick=()=>{dismissed=$('error-msg').textContent;$('alert').hidden=true};
  document.addEventListener('keydown',e=>{if(e.key==='Escape'){narrow(false);menu(false)}});
  window.addEventListener('hashchange',()=>page(location.hash.slice(1)));
  await poll();
  await initChat(()=>status,page,ensureReady);
  page(initial);
}
init().catch(e=>{console.error(e);setAlert('网页初始化失败，请刷新页面。'+e.message)});

