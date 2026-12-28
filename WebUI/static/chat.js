import {$,put,element as el,action,icon,copy,fmt,dec,toast,id,saveText,api,stream,MODEL} from './common.js';
import {fresh,write,drop,erase,openStore,latest} from './store.js';
import {settings,params,context,modal} from './settings.js';
import {jobText} from './dashboard.js';
import {markdown} from './markdown.js';
let list=[],current,jobs=new Map(),getStatus,changePage,ensureReady;
let counterTimer,counterTicket=0,draftTimer,autoScroll=true,channel=null;
const dirty=new WeakSet();
const samples=[
 '写一段约 800 字的中文悬疑小说。午夜停电，楼道里只有一部无人接听的电话在响。用第一人称，通过声音和动作推进情节，结尾呼应开头。',
 '请阅读下面的代码，指出影响正确性和性能的关键问题，给出修改方案及最小测试用例。\n\n',
 '有 12 枚外观相同的硬币，其中 1 枚重量不同，可能偏重也可能偏轻。只用一架天平称 3 次，如何确定哪一枚异常以及是重是轻？',
 '请把以下材料整理成摘要、关键事实和待核实的问题。保留关键数字和专名，区分事实和推测。\n\n'
];
function persist(thread,notify=true){
  if(!thread||!list.includes(thread))return;
  dirty.delete(thread);
  if(!thread.items.length&&!thread.draft&&!thread.files.length){
    drop(thread.id);return;
  }
  write(thread).then(()=>{if(notify)channel?.postMessage({type:'update',id:thread.id})});
}
function remember(){
  try{sessionStorage.setItem('ds2.current',current.id)}catch{}
}
function history(){
  const filt=$('filter').value.trim().toLowerCase();
  const nodes=[],now=Date.now(),midnight=new Date().setHours(0,0,0,0);
  let lastGroup='';
  for(const t of list){
    if(filt&&!t.title.toLowerCase().includes(filt)&&!t.items.some(x=>x.text.toLowerCase().includes(filt)))continue;
    const g=t.time>=midnight?'今天':now-t.time<86400*7000?'近七天':'更早';
    if(g!==lastGroup){lastGroup=g;if(g!=='今天')nodes.push(el('div','group-label',g))}
    const item=el('div','history-row'+(t===current?' active':''));
    const name=(!t.items.length&&t.title==='新对话'&&(t.draft||t.files.length))?
      '草稿 · '+(t.draft.trim()||t.files[0]?.name||'未命名').replace(/\s+/g,' ').slice(0,40):t.title;
    const button=action(name,null,()=>select(t),'');
    button.append(jobs.has(t.id)?el('i','spinner'):icon('MessageCircle',16),el('span','',name));
    item.append(button);
    if(!jobs.has(t.id))item.append(action('删除对话','Trash2',()=>remove(t),'icon-btn danger'));
    nodes.push(item);
  }
  if(!nodes.length)nodes.push(el('div','group-label','未找到对话'));
  $('history').replaceChildren(...nodes);
}
function draft(){
  if(!current)return;
  current.draft=$('input').value;clearTimeout(draftTimer);
  const t=current;
  dirty.add(t);
  draftTimer=setTimeout(()=>{if(dirty.has(t)){persist(t,false);if(!t.items.length)history()}},380);
  resizeInput();count();sendButton();
}
function resizeInput(){
  const f=$('input');f.style.height='auto';
  f.style.height=Math.min(325,Math.max(f.scrollHeight,$('chat').classList.contains('blank')?60:42))+'px';
}
function sendButton(){
  const j=jobs.get(current.id),b=$('send');
  const kind=j?'stop':'send';
  if(b.dataset.kind!==kind){
    b.dataset.kind=kind;b.classList.toggle('stop',!!j);b.replaceChildren(icon(j?'Square':'ArrowUp',j?14:22));
    b.title=j?'停止生成':'发送消息';b.setAttribute('aria-label',b.title);
  }
  b.disabled=j?!!j.stopped:(!$('input').value.trim()&&!current.files.length);
}
function toText(item){
  return [...(item.files||[]).map(f=>'【附件 '+f.name+'】\n'+f.text+'\n【附件结束】'),item.text].join('\n\n');
}
function messages(t,provisional=false){
  const rows=[];
  if(settings.system.trim())rows.push({role:'system',content:settings.system});
  for(const a of t.items){
    if(a.role==='user')rows.push({role:'user',content:toText(a)});
    else if(a.text)rows.push({role:'assistant',content:a.text});
  }
  if(provisional)rows.push({role:'user',content:toText({files:t.files,text:t.draft})});
  return rows;
}
function used(n){
  put('used',fmt(n));const c=context();
  $('ring').style.setProperty('--p',Math.min(100,100*n/c)+'%');
  $('ctx-counter').classList.toggle('over',n>=c);
}
function count(){
  if(!current)return;
  const ticket=++counterTicket;
  clearTimeout(counterTimer);
  const j=jobs.get(current.id);
  const last=current.items.at(-1);
  if(j){
    const m=getStatus()?.active;
    if(m?.id===j.uid)used(m.metrics.prompt+m.metrics.output);
    return;
  }
  if(!current.draft&&!current.files.length){
    if(last?.metrics){used(last.metrics.prompt+last.metrics.output);return}
    if(!current.items.length&&!settings.system.trim()){used(0);return}
  }
  counterTimer=setTimeout(async()=>{
    try{
      const n=await api('/api/tokenize',{messages:messages(current,true),...params()});
      if(ticket===counterTicket)used(n.count);
    }catch{if(ticket===counterTicket)put('used','—')}
  },350);
}
function bottom(force=false){
  if(!autoScroll&&!force)return;
  requestAnimationFrame(()=>{if(force||autoScroll){$('thread').scrollTop=$('thread').scrollHeight;$('latest').hidden=true}});
}
function displayFiles(){
  $('attachments').hidden=!current.files.length;
  $('attachments').replaceChildren(...current.files.map((f,i)=>{
    const b=action('移除 '+f.name,null,()=>{current.files.splice(i,1);displayFiles();draft()},'attachment');
    b.append(icon('FileText',15),el('span','',f.name),icon('X',14));return b;
  }));
}
async function files(selected){
  const t=current;
  for(const f of selected){
    if(!/\.(txt|md|jsonl?|csv|log|js|ts|html|xml|css|ya?ml|py|toml|cpp|c|h|java|rs|tex)$/i.test(f.name)){
      toast('首发 Preview 仅接收文本附件。');continue;
    }
    if(f.size>3000000||t.files.length>=8){toast('最多 8 份文本，每份不超过 3 MB。');break}
    try{
      const raw=await f.arrayBuffer(),text=new TextDecoder('utf-8',{fatal:true}).decode(raw);
      if(text.includes('\x00'))throw Error();
      t.files.push({name:f.name,text});
    }catch{toast('请使用 UTF-8 纯文本文件。')}
  }
  if(t===current){displayFiles();draft();$('input').focus()}
  else persist(t);
}
function goNew(){
  if(current&&!current.items.length&&!current.draft&&!current.files.length){select(current);return}
  const t=list.find(x=>!x.items.length&&!x.draft&&!x.files.length)||fresh();
  if(!list.includes(t))list.unshift(t);
  $('filter').value='';select(t);
}
function select(t){
  if(current&&current!==t&&dirty.has(current))persist(current,false);
  current=t;remember();
  $('input').value=t.draft||'';
  changePage('chat');
  autoScroll=true;render();displayFiles();resizeInput();count();history();bottom(true);
  if(!matchMedia('(max-width:680px)').matches)$('input').focus({preventScroll:true});
}
async function remove(t){
  if(jobs.has(t.id)){toast('请先停止这个对话的生成。');return}
  if(!await modal('删除这段对话？',t.title,'删除'))return;
  list=list.filter(x=>x!==t);
  await drop(t.id);
  channel?.postMessage({type:'delete',id:t.id});
  if(t===current){if(!list.length)list=[fresh()];select(list[0])}
  history();
}
async function rename(){
  const t=current,answer=await modal('重命名对话','输入一个便于查找的标题。','保存',t.title);
  if(answer){t.title=answer;history();put('chat-title',t.title);persist(t)}
}
function exportChat(){
  const text=current.items.map(a=>'## '+(a.role==='user'?'我':'DeepSeek V4 Flash Preview')+'\n\n'+(a.role==='user'?toText(a):
    ((a.thought?'<details><summary>模型思考</summary>\n\n'+a.thought+'\n\n</details>\n\n':'')+a.text))).join('\n\n');
  saveText(current.title.replace(/[\\/:*?"<>|]/g,'_').slice(0,70)+'.md','# '+current.title+'\n\n'+text);
}
function itemNode(a,index){
  const mine=a.role==='user';
  const box=el('section','turn'+(mine?' mine':''));
  const row=el('div','turn-actions');
  const thread=current;
  if(mine){
    if(a.files?.length){
      const fs=el('div','user-files');
      for(const file of a.files){
        const tag=el('span');tag.append(icon('FileText',15),document.createTextNode(file.name));fs.append(tag);
      }
      box.append(fs);
    }
    if(a.text)box.append(el('div','bubble',a.text));
    row.append(action('复制','Copy',()=>copy(toText(a))));
    if(!jobs.has(thread.id))row.append(action('编辑并分支','Pencil',()=>{
      const next=fresh();
      next.draft=a.text;next.files=structuredClone(a.files||[]);
      next.items=structuredClone(thread.items.slice(0,index));next.title='分支 · '+thread.title;
      list.unshift(next);select(next);persist(next);$('input').focus();
    }));
  }else{
    const by=el('div','by'),img=el('img');
    img.src='/static/mark.svg';img.alt='';
    by.append(img,document.createTextNode('DeepSeek V4 Flash'),el('small','',a.effort==='none'?'直接回答':a.effort==='high'?'High':'Max'));
    const thought=el('details','thought');
    thought.open=settings.thought;
    const summary=el('summary');
    summary.append(icon('Brain',16),el('span','','思考过程'),icon('ChevronDown',15));
    thought.append(summary,el('div','thought-body'));
    const pending=el('div','generating');
    pending.append(el('i','spinner'),el('span','','等待服务…'));
    box.append(by,thought,el('div','answer'),pending,el('div','interrupted'));
    if(a.text)row.append(action('复制回答','Copy',()=>copy(a.text)));
    if(index===thread.items.length-1&&!jobs.has(thread.id)&&thread.items[index-1]?.role==='user'){
      row.append(action('重新生成','RefreshCw',()=>generate(thread,true)));
    }
    if(a.metrics){
      const m=a.metrics;
      const usage=action('查看性能',null,()=>changePage('perf'),'usage');
      usage.textContent=`${fmt(m.output)} token  ·  ${dec(m.decode)} token/s  ·  首词 ${dec(m.ttft,2)} s`;
      usage.title=`输入 ${fmt(m.prompt)} · 复用 ${fmt(m.cached)} · 预填 ${dec(m.prefill)} token/s · 传输 ${dec(m.expert_mib)} MiB/步`;
      row.append(usage);
    }
    updateItem(box,a);
  }
  box.append(row);
  return box;
}
function updateItem(box,a){
  const thought=box.querySelector('.thought'),body=thought.querySelector('.thought-body');
  thought.hidden=!a.thought;
  if(a.thought){
    const near=body.scrollHeight-body.scrollTop-body.clientHeight<65;
    thought.querySelector('summary span').textContent=a.text||!a.busy?'思考过程':'正在思考…';
    if(body.dataset.n!==String(a.thought.length)){
      if(a.busy){body.textContent=a.thought;body.style.whiteSpace='pre-wrap'}
      else{body.style.whiteSpace='';markdown(body,a.thought,settings.math)}
      body.dataset.n=String(a.thought.length);
      if(near)body.scrollTop=body.scrollHeight;
    }
  }
  const answer=box.querySelector('.answer');
  if(a.text)markdown(answer,a.text,settings.math&&!a.busy);
  answer.hidden=!a.text;
  box.querySelector('.generating').hidden=!a.busy;
  const note=box.querySelector('.interrupted');
  note.hidden=!a.note;note.textContent=a.note||'';
}
function render(){
  const empty=!current.items.length;
  $('chat').classList.toggle('blank',empty);
  $('chat-header').hidden=$('thread').hidden=empty;
  $('chat-hint').hidden=!empty?false:true;
  document.querySelector('.welcome').hidden=$('chips').hidden=!empty;
  put('chat-title',current.title);
  $('messages').replaceChildren(...current.items.map(itemNode));
  $('remove').disabled=jobs.has(current.id);
  sendButton();progress();bottom();
}
export function progress(){
  if(!current)return;
  const s=getStatus(),j=jobs.get(current.id);
  if(!j||!s)return;
  const status=$('messages').lastElementChild?.querySelector('.generating span');
  if(!status)return;
  const q=s.queue?.findIndex(x=>x.id===j.uid)??-1;
  let label='正在提交…';
  if(j.stopped)label='正在停止…';
  else if(s.state==='loading'||j.loading)label='正在加载模型，完成后自动发送…';
  else if(s.active?.id===j.uid){
    label=jobText(s.active);
    used(s.active.metrics.prompt+s.active.metrics.output);
  }else if(q>=0)label=`排队中 · 前面还有 ${q+1} 个请求`;
  status.textContent=label;
}
async function generate(t,retry=false){
  if(jobs.has(t.id))return;
  if(!retry&&!t.draft.trim()&&!t.files.length)return;
  if(retry){
    const previous=t.items.at(-1);
    if(previous?.role!=='assistant')return;
    if(previous.text){
      const fork=fresh();fork.title=t.title+' · 重试';fork.items=structuredClone(t.items.slice(0,-1));
      list.unshift(fork);select(fork);t=fork;
    }else t.items.pop();
  }else{
    const a={role:'user',text:t.draft.trim(),files:t.files};
    if(!t.items.length&&t.title==='新对话')t.title=(a.text||a.files[0].name).replace(/\s+/g,' ').slice(0,40);
    t.items.push(a);t.files=[];t.draft='';
    if(current===t){$('input').value='';displayFiles()}
  }
  clearTimeout(counterTimer);counterTicket++;
  const body={model:MODEL,messages:messages(t),...params()};
  const answer={role:'assistant',text:'',thought:'',effort:settings.effort,busy:true};
  const j={uid:'web_'+id(),abort:new AbortController(),loading:true};
  jobs.set(t.id,j);t.items.push(answer);t.time=Date.now();
  list=[t,...list.filter(x=>x!==t)];
  persist(t,false);history();
  if(t===current){autoScroll=true;render();resizeInput();bottom(true)}
  let renderTimer,lastPersist=Date.now();
  try{
    await ensureReady(j.abort.signal);
    j.loading=false;
    const result=await stream(body,j.uid,j.abort.signal,d=>{
      if(d.content)answer.text+=d.content;
      if(d.reasoning_content)answer.thought+=d.reasoning_content;
      if(t===current&&!renderTimer)renderTimer=setTimeout(()=>{
        renderTimer=null;
        if(current!==t||!answer.busy)return;
        const box=$('messages').lastElementChild;
        if(box?.querySelector('.answer'))updateItem(box,answer);
        progress();bottom();
      },Math.min(280,65+Math.floor(answer.text.length/100)));
      if(Date.now()-lastPersist>3000){persist(t,false);lastPersist=Date.now()}
    });
    answer.metrics=result.metrics;
    if(result.finish==='length')answer.note='已到输出或上下文上限。';
    else if(!answer.text&&!answer.thought)answer.note='模型立即结束了本次生成。';
  }catch(e){
    answer.note=j.stopped||e.name==='AbortError'?'已停止生成。':e.message;
  }finally{
    clearTimeout(renderTimer);jobs.delete(t.id);answer.busy=false;
    persist(t);history();
    if(t===current){render();count();bottom()}
  }
}
function stop(){
  const j=jobs.get(current.id);if(!j)return;
  j.stopped=true;j.abort.abort();
  if(!j.loading)api('/api/cancel',{id:j.uid}).catch(()=>{});
  sendButton();progress();
}
export function chatChanged(key){
  if(!current)return;
  if(['thought','math','reset'].includes(key))render();
  if(['enter','reset'].includes(key))put('chat-hint',settings.enter?'Enter 发送 · Shift + Enter 换行 · 对话仅保存在当前浏览器':'Ctrl + Enter 发送 · Enter 换行 · 对话仅保存在当前浏览器');
  count();
}
export async function initChat(readStatus,toPage,ensure){
  getStatus=readStatus;changePage=toPage;ensureReady=ensure;
  list=await openStore();
  for(const t of list)for(const a of t.items)if(a.busy){a.busy=false;a.note='上次页面在生成中关闭，已还原保存的部分。'}
  if(!list.length)list.push(fresh());
  try{
    channel=new BroadcastChannel('ds2-changes');
    channel.onmessage=async({data})=>{
      if(data.type==='erase'){
        list=list.filter(t=>jobs.has(t.id));if(!list.length)list.push(fresh());current=null;select(list[0]);return;
      }
      if(jobs.has(data.id))return;
      const t=await latest(data.id);
      if(jobs.has(data.id))return;
      const viewing=data.id===current?.id;
      if(viewing&&(current.draft||current.files.length||dirty.has(current))){
        // A second tab updated the same conversation. Keep the local draft
        // in its own copy so switching tabs cannot overwrite the new answer.
        if(!list.includes(current))list.unshift(current);
        current.id=id();current.title+=' · 草稿';remember();persist(current,false);
        put('chat-title',current.title);
      }
      list=list.filter(x=>x.id!==data.id);
      if(t)list.unshift(t);
      if(data.id===current?.id&&!current.draft){
        if(!list.length)list.push(fresh());
        current=t||list[0];remember();$('input').value=current.draft||'';
        render();displayFiles();resizeInput();count();
      }
      history();
    };
  }catch{}
  let prev;
  try{prev=sessionStorage.getItem('ds2.current')}catch{}
  // New tabs open a blank thread. A reload restores this tab's selection.
  let first=list.find(t=>t.id===prev);
  if(!first)first=list.find(t=>!t.items.length&&!t.draft&&!t.files.length)||fresh();
  if(!list.includes(first))list.unshift(first);
  select(first);
  chatChanged('enter');
  $('new').onclick=goNew;
  $('input').oninput=draft;
  $('input').onkeydown=e=>{
    if(e.key!=='Enter'||e.isComposing||e.shiftKey||e.altKey||(!settings.enter&&!e.ctrlKey&&!e.metaKey))return;
    e.preventDefault();
    if(!jobs.has(current.id)&&!e.repeat)generate(current);
  };
  $('send').onclick=()=>jobs.has(current.id)?stop():generate(current);
  $('attach').onchange=async e=>{await files([...e.target.files]);e.target.value=''};
  document.querySelector('[for=attach]').onkeydown=e=>{if(e.key==='Enter')$('attach').click()};
  $('input').onpaste=e=>{if(e.clipboardData.files.length){e.preventDefault();files([...e.clipboardData.files])}};
  document.addEventListener('dragover',e=>{if(e.dataTransfer.types.includes('Files')){e.preventDefault();$('compose').classList.add('drag')}});
  document.addEventListener('dragleave',e=>{if(!e.relatedTarget)$('compose').classList.remove('drag')});
  document.addEventListener('drop',e=>{e.preventDefault();$('compose').classList.remove('drag');if(e.dataTransfer.files.length){changePage('chat');files([...e.dataTransfer.files])}});
  $('thread').onscroll=()=>{
    const t=$('thread');autoScroll=t.scrollHeight-t.clientHeight-t.scrollTop<95;
    $('latest').hidden=autoScroll;
  };
  $('latest').onclick=()=>{autoScroll=true;bottom(true)};
  $('chat-title').onclick=$('edit-title').onclick=rename;
  $('remove').onclick=()=>remove(current);
  $('export').onclick=exportChat;
  $('erase').onclick=async()=>{
    if(jobs.size){await modal('仍有请求','请先停止本页的生成任务。','知道了');return}
    if(!await modal('清空当前浏览器的全部对话？','已保存的消息、附件与草稿都会移除，操作无法撤销。','确认清空'))return;
    await erase();channel?.postMessage({type:'erase'});
    current=null;list=[fresh()];select(list[0]);$('settings').close();
  };
  $('search').onclick=()=>{
    const f=$('filter');f.hidden=!f.hidden;
    if(!f.hidden)f.focus();else{f.value='';history()}
  };
  $('filter').oninput=history;
  document.querySelectorAll('[data-sample]').forEach(b=>b.onclick=()=>{
    const input=$('input');input.value+=(input.value?'\n':'')+samples[+b.dataset.sample];draft();input.focus();
  });
  window.addEventListener('keydown',e=>{
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'&&!document.querySelector('dialog[open]')){e.preventDefault();goNew()}
  });
  window.addEventListener('pagehide',()=>{
    if(dirty.has(current))persist(current,false);
    for(const t of list)if(jobs.has(t.id))persist(t,false);
    for(const j of jobs.values())j.abort.abort();
  });
  window.addEventListener('resize',resizeInput);
}

