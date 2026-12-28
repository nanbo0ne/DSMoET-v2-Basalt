import {element as el,action,icon,copy,fmt,dec,$,put,date,id,saveText,api,MODEL} from './common.js';

const colors=['var(--mx)','var(--iq)','var(--w2)'];
const names=['MXFP4','IQ3_XXS','W2.25'];
const actions={none:'关闭思考',high:'High',max:'Max'};
const reasons={stop:'完成',length:'达上限',tool_calls:'工具',cancelled:'已取消',error:'失败'};
const endpoints=[
 ['GET','/v1/models','列出模型和思考档位'],['POST','/v1/chat/completions','多轮对话 · 支持 SSE'],['POST','/v1/completions','纯文本补全 · 支持 SSE'],
 ['GET','/health','查询服务与加载状态'],['GET','/api/status?history=1','最近 60 秒性能样本']];
const base=location.origin+'/v1';
let state,stamp=0,lang='python',queueKey='',recentKey='',testBusy=false;

function dot(label,color,number=''){
  const s=el('span'),i=el('i');
  i.style.backgroundColor=color;s.append(i,document.createTextNode(label));
  if(number!=='')s.append(el('b','',number));
  return s;
}
function credential(parent,k,v,canCopy=true){
  const row=el('div','api-item');
  row.append(el('span','',k),el(canCopy?'code':'small','',v));
  if(canCopy)row.append(action('复制'+k,'Copy',()=>copy(v),'icon-btn push'));
  $(parent).append(row);
}
function showCode(){
  const req={model:MODEL,messages:[{role:'user',content:'用一句话解释什么是混合专家。'}],reasoning_effort:'none'};
  const samples={
    python:`from openai import OpenAI

client = OpenAI(base_url="${base}", api_key="local", timeout=600)
reply = client.chat.completions.create(
    model="${MODEL}",
    messages=[{"role": "user", "content": "用一句话解释什么是混合专家。"}],
    stream=True,
)
for chunk in reply:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)`,
    powershell:`$uri = '${base}/chat/completions'
$json = '${JSON.stringify(req)}'
$data = [Text.Encoding]::UTF8.GetBytes($json)
$res = Invoke-RestMethod -Uri $uri -Method Post -Body $data -ContentType 'application/json; charset=utf-8' -TimeoutSec 600
$res.choices[0].message.content`,
    curl:`curl --noproxy '*' '${base}/chat/completions' \\
  -H 'Content-Type: application/json' \\
  -d '${JSON.stringify(req,null,2)}'`};
  put('sample-code',samples[lang]);
  document.querySelectorAll('[data-lang]').forEach(b=>b.classList.toggle('selected',b.dataset.lang===lang));
}
async function test(){
  if(testBusy)return;
  const box=$('test-response');box.hidden=false;box.classList.remove('warn');
  if(state?.state!=='ready'){
    box.textContent='模型还未就绪。请先点击顶部的「加载模型」，待加载完成后测试。';
    box.classList.add('warn');return;
  }
  testBusy=$('api-test').disabled=true;
  box.textContent='正在发送测试消息…';
  try{
    const r=await api('/v1/chat/completions',{model:MODEL,messages:[{role:'user',content:'只回复：连接成功'}],max_tokens:24});
    box.textContent=`返回「${r.choices[0].message.content}」 · 首词 ${dec(r.timings.ttft,2)} 秒 · 生成 ${fmt(r.usage.completion_tokens)} token`;
  }catch(e){box.textContent=e.message;box.classList.add('warn')}
  finally{testBusy=$('api-test').disabled=false}
}
function setupApi(){
  credential('credentials','Base URL',base);
  credential('credentials','模型 ID',MODEL);
  credential('credentials','密钥','只允许本机访问，无需密钥。若客户端必填，可填 local。',false);
  credential('credentials','并发方式','网页和客户端共用一个生成通道，其他请求按顺序等待。',false);
  for(const [eff,label] of Object.entries(actions))credential('aliases',label,MODEL+'-'+eff);
  for(const [method,path,desc] of endpoints){
    const row=el('div','alt');row.append(el('span',method.toLowerCase(),method),el('code','',path),el('small','',desc));
    $('endpoints').append(row);
  }
  document.querySelectorAll('[data-lang]').forEach(b=>b.onclick=()=>{lang=b.dataset.lang;showCode()});
  $('code-copy').onclick=()=>copy($('sample-code').textContent);
  $('api-test').onclick=test;
  $('copy-base').onclick=()=>copy(base);put('footer-base',location.host+'/v1');showCode();
}

function graph(key,series,minimum=1,maxFixed=0){
  const root=$('chart-'+key),history=state?.history||[];
  if(!history.length||!root.clientWidth)return;
  const max=Math.max(minimum,...history.flatMap(a=>series.map(s=>s[1](a)??0)));
  const step=max<=1?.2:max<6?1:max<=15?2:max<=40?5:max<=100?10:max<=300?25:100;
  const upper=maxFixed||Math.ceil(max/step)*step;
  const w=root.clientWidth,h=root.querySelector('svg')?.clientHeight||(window.innerWidth>=1231?148:134);
  const ns='http://www.w3.org/2000/svg';
  const svg=document.createElementNS(ns,'svg');
  svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
  svg.setAttribute('preserveAspectRatio','none');
  svg.setAttribute('aria-hidden','true');
  function node(tag,attrs,txt=null,parent=svg){
    const n=document.createElementNS(ns,tag);
    for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
    if(txt!==null)n.textContent=txt;
    parent.append(n);
    return n;
  }
  const left=34,bottom=h-23,plot=bottom-8,dx=(w-left-4)/59,end=history.at(-1).ts;
  for(let i=0;i<=4;i++){
    const y=bottom-plot*i/4;
    node('line',{x1:left,y1:y,x2:w-3,y2:y});
    node('text',{x:left-7,y:y+4,'text-anchor':'end'},fmt(Number((upper*i/4).toFixed(2))));
  }
  for(let t of [60,45,30,15,0]){
    if(w<340&&(t===15||t===45))continue;
    node('text',{x:left+(w-left-3)*(1-t/60),y:h-4,'text-anchor':t===0?'end':t===60?'start':'middle'},t?'-'+t+'s':'现在');
  }
  const legends=el('div','legend'),defs=node('defs',{});
  series.forEach(([label,fn,c],idx)=>{
    const g=key+'bg'+idx;
    const grad=node('linearGradient',{id:g,x1:0,x2:0,y1:0,y2:'100%'},null,defs);
    node('stop',{offset:'0%','stop-color':c,'stop-opacity':'.15'},null,grad);
    node('stop',{offset:'100%','stop-color':c,'stop-opacity':'0'},null,grad);
    let row=[],groups=[],last=0;
    for(const sample of history){
      const v=fn(sample);
      if((sample.ts-last>2.8||v==null)&&row.length){groups.push(row);row=[]}
      last=sample.ts;
      if(v==null)continue;
      const x=w-4-Math.min(59,end-sample.ts)*dx,y=bottom-Math.min(1,Math.max(0,v/upper))*plot;
      row.push([Number(x.toFixed(1)),Number(y.toFixed(1))]);
    }
    if(row.length)groups.push(row);
    for(const group of groups){
      const d='M'+group.map(p=>p.join(',')).join(' L');
      if(group.length>1){
        node('path',{d:d+' L'+group.at(-1)[0]+','+bottom+' L'+group[0][0]+','+bottom+'Z',fill:'url(#'+g+')'});
        node('path',{d,fill:'none',stroke:c,'stroke-width':1.9,'stroke-linecap':'round','stroke-linejoin':'round'});
      }
      if(group===groups.at(-1))node('circle',{cx:group.at(-1)[0],cy:group.at(-1)[1],r:2.8,fill:c});
    }
    legends.append(dot(label,c,fmt(fn(history.at(-1)))));
  });
  root.replaceChildren(svg,legends);
}
function graphAll(){
  graph('speed',[['生成',s=>s.decode,colors[0]],['预填',s=>s.prefill,colors[1]]],80);
  graph('memory',[['已用显存',s=>s.vram==null?null:+s.vram.toFixed(1),colors[0]],['已用内存',s=>s.ram==null?null:+s.ram.toFixed(1),colors[1]]],state.system.vram_total||100);
  graph('gpu',[['计算利用率',s=>s.gpu,colors[0]],['显存带宽忙碌率',s=>s.gpu_mem_busy,colors[1]]],100,100);
  graph('pcie',[['接收',s=>s.rx==null?null:+(s.rx/1024).toFixed(2),colors[0]],['发送',s=>s.tx==null?null:+(s.tx/1024).toFixed(2),colors[2]]],1);
}
async function expertMap(){
  const m=await api('/api/experts'),can=$('expert-map'),c=can.getContext('2d');
  const cs=getComputedStyle(document.documentElement);
  const col=['--mx','--iq','--w2'].map(k=>cs.getPropertyValue(k).trim());
  $('map-key').replaceChildren(...names.map((n,i)=>dot(n,colors[i],fmt(m.counts[i]))));
  const w=can.width/m.experts,h=can.height/m.layers;
  for(let i=0;i<m.layers;i++)for(let j=0;j<m.experts;j++){
    c.fillStyle=col[+m.rows[i][j]];c.fillRect(j*w,i*h,w-.6,h-.9);
  }
  can.onpointermove=ev=>{
    const rect=can.getBoundingClientRect(),layer=Math.floor((ev.clientY-rect.top)/rect.height*m.layers),
      expert=Math.floor((ev.clientX-rect.left)/rect.width*m.experts);
    if(m.rows[layer]?.[expert]!=null)put('map-cell',`层 ${layer}　·　专家 ${expert}　·　${names[+m.rows[layer][expert]]}`);
  };
  can.onpointerleave=()=>put('map-cell','将鼠标移至图中，查看每个专家的精度。');
}
export function prefillProgress(m){
  const estimate=Math.floor((m.batch||0)*(m.batch_layer||0)/43);
  return (estimate?'约 ':'')+fmt(m.processed+estimate)+' / '+fmt(m.prompt);
}
export function jobText(j){
  const m=j.metrics;
  if(j.cancelling)return '正在停止…';
  if(m.stage==='prefill'){
    let p='预填 '+prefillProgress(m);
    if(m.batch_layer)p+=' · 当前批次第 '+m.batch_layer+' / 43 层';
    if(m.cached)p+=' · 复用 '+fmt(m.cached);
    return p;
  }
  if(m.stage==='decode')return `已生成 ${fmt(m.output)} token · ${dec(m.decode)} token/s`;
  if(m.stage==='queued')return `等待 ${fmt(Math.floor(j.queue_s))} 秒`;
  return '正在准备…';
}
function jobs(){
  const arr=[state.active,...state.queue].filter(Boolean);
  put('queue-count',arr.length);
  const key=arr.map(o=>o.id).join(',');
  if(key!==queueKey){
    queueKey=key;
    $('queue-list').replaceChildren(...arr.map((j,i)=>{
      const row=el('div','job'),col=el('div','job-main'),line=el('div','line'),track=el('div','track');
      line.append(el('strong','',`${i?'排队 '+i:'运行中'} · ${j.source} · ${actions[j.effort]} · ${date(j.created)}`),el('small',''));
      track.append(el('i',''));col.append(line,track);
      row.append(col,action('取消','Square',async()=>{try{await api('/api/cancel',{id:j.id})}catch(e){alert(e.message)}},'btn small danger',true));
      return row;
    }));
  }
  Array.from($('queue-list').children).forEach((el,i)=>{
    const j=arr[i],m=j.metrics;
    el.querySelector('small').textContent=jobText(j);
    el.querySelector('i').style.width=(m.stage==='decode'?100:(m.processed+(m.batch||0)*(m.batch_layer||0)/43)/Math.max(1,m.prompt)*100)+'%';
    el.querySelector('button').disabled=!!j.cancelling;
  });
}
function recent(){
  const key=state.recent.map(x=>x.id).join(',');
  if(key===recentKey)return;
  recentKey=key;
  if(!key){$('recent').replaceChildren();return}
  const table=el('table'),head=el('tr');
  ['结束时间','来源','状态','输入','复用','输出','首词 / s','生成 / t/s','传输 / MiB/步'].forEach(k=>head.append(el('th','',k)));
  table.append(head);
  for(const j of state.recent){
    const t=j.metrics,r=el('tr');
    for(const v of [date(j.end),j.source+' · '+actions[j.effort],reasons[j.reason]||j.reason,fmt(t.prompt),fmt(t.cached),fmt(t.output),dec(t.ttft,2),dec(t.decode),dec(t.expert_mib)])
      r.append(el('td','',v));
    table.append(r);
  }
  $('recent').replaceChildren(table);
}
export function lastDone(s){return s.recent.find(j=>['length','tool_calls','stop'].includes(j.reason))}
function dataKey(k,v){
  const d=el('div','field-row');d.append(el('span','',k),el('b','',v));return d;
}
export function draw(s,force=false){
  state=s;
  if($('perf').hidden)return;
  if(!s?.system)return;
  const h=s.system,latest=lastDone(s),job=s.active||latest,m=job?.metrics||{},r=s.ready;
  put('gpu-full',s.gpu_name);
  put('load-hint',s.state);
  const label=s.active?'当前请求':latest?'上次完成 · '+date(latest.end):'等待首个请求';
  $('engine-line').replaceChildren(el('i','dot'),el('strong','',$('state').textContent),el('small','',label),el('small','','上下文 '+fmt(s.context)),el('small','',r.startup?'加载用时 '+dec(r.startup)+' 秒':'Basalt 高保真'));
  const cards=[
    ['Gauge','生成速度',dec(m.decode),'token/s',m.output?'已生成 '+fmt(m.output)+' token':'解码阶段平均速度'],
    ['Timer','首词延迟',dec(m.ttft,2),'秒',m.queue_s>0?'排队 '+dec(m.queue_s,2)+' 秒':m.answer_s!=null?'正文首字 '+dec(m.answer_s,2)+' 秒':'不含排队与模型加载'],
    ['Zap','平均预填速度',dec(m.prefill),'token/s',m.prompt?'输入 '+fmt(m.prompt)+' · 复用 '+fmt(m.cached)+(m.checkpoints?' · 快照 '+m.checkpoints:''):'只统计新处理的输入'],
    ['Cable','专家传输',dec(m.expert_mib),'MiB/步',m.steps?'合计 '+dec(m.transfer_bytes/2**30,2)+' GiB':'按解码步骤计算']];
  $('metrics').replaceChildren(...cards.map(([ico,key,value,unit,desc])=>{
    const k=el('div','card kpi'),line=el('div','line'),big=el('div','value',value);
    big.append(el('span','',unit));line.append(icon(ico,16),document.createTextNode(key));
    k.append(line,big,el('small','',desc));return k;
  }));
  if(force||stamp!==h.ts){stamp=h.ts;graphAll()}
  jobs();recent();
  const metrics=[['GPU 温度',fmt(h.temp)+' °C'],['整卡功耗',dec(h.power,0)+' W'],['GPU 频率',fmt(h.clock)+' MHz'],['显存可用',dec(h.vram_free)+' GiB'],['内存可用',dec(h.ram_free)+' GiB'],['CPU 占用',dec(h.cpu,0)+'%']];
  $('hardware').replaceChildren(...metrics.map(([key,v])=>{
    const d=el('div');d.append(el('small','',key),el('div','hard-value',v));return d;
  }));
  put('call-caption',label);
  const a=[m.mx,m.iq3,m.w2],total=a.reduce((n,t)=>n+t,0);
  if(total>0){
    const bar=el('div','route-scale'),legend=el('div','routes-label');
    a.forEach((n,i)=>{
      const f=el('span');f.style.background=colors[i];f.style.width=n/total*100+'%';bar.append(f);
      legend.append(dot(names[i],colors[i],dec(n/total*100)+'% · '+fmt(n)+' 次'));
    });
    $('routes').replaceChildren(bar,legend);
  }else $('routes').replaceChildren(el('p','note','开始解码后显示各档精度的实际调用次数和比例。'));
  const vals=[['模型','DeepSeek V4 Flash Preview'],['计算后端','Basalt · 本地 CUDA 移植'],['架构','deepseek4 · 43 层'],['激活','Q8_1'],['原生专家','MXFP4 · E8M0'],['低位专家','IQ3_XXS / W2.25'],['GPU 计算','SM120a · FP4 Tensor Core'],['上下文总计',fmt(s.context)],['传输线程',r.workers||'—'],['每层缓存槽位',r.slots||'—'],['存储卷可用',fmt(h.disk_free)+' GiB'],['推理并发','1 路 · 先到先处理']];
  if(r.residency_GiB)vals.push(...r.residency_GiB.map((v,i)=>[['显存常驻专家','锁页主存专家','映射专家'][i],dec(v,2)+' GiB']));
  $('engine-params').replaceChildren(...vals.map(x=>dataKey(...x)));
}
export function dashboard(){
  setupApi();
  $('metrics-export').onclick=()=>{if(state)saveText('dsmoet-v2-'+Date.now()+'.json',JSON.stringify(state,null,2),'application/json')};
  let timer;
  new ResizeObserver(()=>{clearTimeout(timer);timer=setTimeout(()=>{if(!$('perf').hidden&&state?.system)graphAll()},120)}).observe($('chart-speed'));
  expertMap().catch(()=>put('map-cell','无法读取专家分布，请刷新页面重试。'));
}
