import {element as el, $, put, icon, api, fmt, dec, toast} from './common.js';
export const modes=[['none','直接回答','跳过思考，快速作答'],['high','High','先思考，再回答'],['max','Max','使用首发模板的最高强度']];
const defaults={effort:'none',temperature:1,top_p:1,top_k:0,repeat_penalty:1,presence_penalty:0,frequency_penalty:0,seed:null,cap:null,
  context:204800,system:'',math:true,thought:false,cache_prompt:true,enter:true};
export const settings={...defaults};
try{const saved=JSON.parse(localStorage.getItem('ds2.prefs'));if(saved)for(const k of Object.keys(defaults))if(k in saved && !(k==='temperature' && saved[k]===0 && !saved.samplerV2))settings[k]=saved[k]}catch{}
if(!modes.some(m=>m[0]===settings.effort))settings.effort='none';
let onChange=()=>{},last;
const ranges=[['temperature','温度',0,2,.05],['top_p','Top P',.05,1,.01],['top_k','Top K',0,200,1],['repeat_penalty','重复惩罚',.7,1.5,.01],['presence_penalty','存在惩罚',-2,2,.05],['frequency_penalty','频率惩罚',-2,2,.05]];
const toggles=[['thought','生成时展开思考内容'],['math','渲染数学公式'],['cache_prompt','复用相同前缀和 KV 快照'],['enter','按 Enter 发送']];
function store(key){
  try{localStorage.setItem('ds2.prefs',JSON.stringify({...settings,samplerV2:true}))}catch{}
  onChange(key);
}
export function params(){
  const p={reasoning_effort:settings.effort,cache_prompt:settings.cache_prompt};
  for(const [k] of ranges)p[k]=settings[k];
  if(settings.cap!=null)p.max_tokens=settings.cap;
  if(settings.seed!=null)p.seed=settings.seed;
  return p;
}
function choose(m){
  settings.effort=m;menu(false);sync();store('effort');
}
export function menu(on){
  $('mode-menu').hidden=!on;
  $('mode').setAttribute('aria-expanded',String(on));
}
export function modal(title,note,button='确定',initial=null){
  const d=$('confirm');
  if(d.open)return Promise.resolve(false);
  put('confirm-title',title);put('confirm-note',note);put('yes',button);
  const input=$('confirm-input');
  input.hidden=initial==null;input.value=initial||'';
  d.returnValue='';
  return new Promise(resolve=>{
    $('yes').onclick=()=>d.close('yes');
    $('no').onclick=()=>d.close('no');
    input.onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing)d.close('yes')};
    d.onclose=()=>resolve(d.returnValue==='yes'?(initial==null?true:input.value.trim()):false);
    d.showModal();
    if(initial!=null){input.focus();input.select()}
  });
}
function sampling(){
  put('sampler-note',settings.temperature===0?'温度为 0 时选择最高分 token。输出上限留空时，生成到结束标记或上下文用完。':'Top K 为 0 时不按数量筛选。输出上限留空时，生成到结束标记或上下文用完。');
}
function sync(){
  $('ctx-input').value=settings.context;
  for(const b of $('lengths').children)b.classList.toggle('selected',+b.dataset.len===settings.context);
  $('mode').classList.toggle('on',settings.effort!=='none');
  put('mode-label',modes.find(m=>m[0]===settings.effort)[1]);
  for(const b of document.querySelectorAll('[data-effort]')){
    const on=b.dataset.effort===settings.effort;
    b.classList.toggle('selected',on);
    b.setAttribute('aria-pressed',String(on));
    b.querySelector('svg')?.remove();
    if(on&&b.closest('.menu'))b.append(icon('Check',16));
  }
  for(const key of ['system','seed','cap'])$(key).value=settings[key]??'';
  for(const [k] of toggles)$(k).checked=!!settings[k];
  for(const [k] of ranges)$(k).value=$('r-'+k).value=settings[k];
  sampling();
}
export function context(s=last){
  return ['ready','loading','unloading'].includes(s?.state)?s.context:settings.context;
}
function setLength(value){
  const x=Number(value);
  if(!Number.isInteger(x)||x<2048||x>204800||x%128!==0){
    $('ctx-input').value=settings.context;
    $('ctx-input').setCustomValidity('请输入 2,048 到 204,800 之间的 128 倍数。');$('ctx-input').reportValidity();
    setTimeout(()=>$('ctx-input').setCustomValidity(''),2000);return;
  }
  settings.context=x;sync();store('context');if(last)resources(last);
}
export function resources(s){
  const h=s.system;
  const busy=['loading','ready','unloading'].includes(s.state);
  if(busy&&(!last||last.context!==s.context||!['loading','ready','unloading'].includes(last.state))){
    $('ctx-input').value=s.context;
  }else if(!busy&&last&&['loading','unloading','ready'].includes(last.state)){
    $('ctx-input').value=settings.context;
  }
  last=s;
  $('ctx-input').disabled=busy;
  for(const b of $('lengths').children){b.disabled=busy;b.classList.toggle('selected',+b.dataset.len===context())}
  put('load-help',busy?'上下文由输入与输出共用。卸载后可更改，下次加载生效。':'输入与输出共用。可设 2,048 到 204,800 的 128 倍数。');
  const d=$('resources');
  if(h){
    const need=h.ram_needed==null?null:h.ram_needed+(context()-s.context)*6880/2**30;
    const values=[['空闲显存',dec(h.vram_free)+' GiB'],['可用主存',dec(h.ram_free)+' GiB'],['模型卷可用空间',dec(h.disk_free)+' GiB']];
    if(need&&!busy)values.push(['预计需可用主存',dec(need)+' GiB']);
    if(s.ready?.startup)values.push(['最近加载用时',dec(s.ready.startup)+' 秒']);
    d.replaceChildren(...values.map(([k,v])=>{const r=el('div','field-row');r.append(el('span','',k),el('b','',v));return r}));
    if(!busy&&((h.vram_free!=null&&h.vram_free<86.5)||(need&&h.ram_free<need))){
      const warn=el('p','interrupted','空闲资源不足，建议先退出其他模型。');d.append(warn);
    }
  }
}
export function settingsUI(change){
  onChange=change;
  $('config').onclick=$('prefs').onclick=$('ctx-counter').onclick=()=>{$('settings').showModal()};
  $('settings').querySelector('[data-close]').onclick=()=>$('settings').close();
  $('settings').addEventListener('click',e=>{if(e.target===$('settings')&&e.clientX<$('settings').getBoundingClientRect().left)$('settings').close()});
  $('mode').onclick=()=>menu($('mode-menu').hidden);
  document.addEventListener('click',e=>{if(!e.target.closest('.mode-box'))menu(false)});
  for(const [key,label,desc] of modes){
    for(const parent of ['mode-menu','efforts']){
      const b=el('button','',label);
      b.dataset.effort=key;
      if(parent==='mode-menu')b.append(el('small','',desc));
      b.onclick=()=>choose(key);
      $(parent).append(b);
    }
  }
  for(const [k,label,min,max,step] of ranges){
    const box=el('div','range'),l=el('label','',label),line=el('div','field-row'),num=el('input'),range=el('input');
    l.htmlFor=k;
    for(const item of [num,range]){
      Object.assign(item,{type:item===num?'number':'range',min,max,step,id:item===num?k:'r-'+k});
      item.setAttribute('aria-label',item===num?label+'数值':label);
      item[item===num?'onchange':'oninput']=()=>{
        const v=Number(item.value);
        settings[k]=Math.min(max,Math.max(min,step===1?Math.round(v):Number(v.toFixed(2))));
        range.value=num.value=settings[k];sampling();store(k);
      };
    }
    line.append(l,num);box.append(line,range);$('ranges').append(box);
  }
  $('ctx-input').onchange=e=>setLength(e.target.value);
  for(const b of $('lengths').children)b.onclick=()=>setLength(b.dataset.len);
  for(const k of ['cap','seed']){
    $(k).onchange=()=>{
      const v=$(k).value.trim();
      const n=Number(v);
      if(v!==''&&(!Number.isSafeInteger(n)||(k==='cap'&&(n<1||n>204800)))){
        $(k).value=settings[k]??'';$(k).setCustomValidity(k==='cap'?'请填 1 至 204800 或留空':'请填有效整数');
        $(k).reportValidity();setTimeout(()=>$(k).setCustomValidity(''),1500);return;
      }
      settings[k]=v===''?null:n;store(k);
    };
  }
  $('system').oninput=()=>{settings.system=$('system').value;store('system')};
  for(const [k,label] of toggles){
    const l=el('label','',label),cb=el('input');
    cb.type='checkbox';cb.id=k;
    cb.onchange=()=>{settings[k]=cb.checked;store(k)};
    l.append(cb);$('switches').append(l);
  }
  $('reset').onclick=()=>{
    for(const k of ['effort','seed','cap','system',...ranges.map(x=>x[0])])settings[k]=defaults[k];
    sync();store('reset');
  };
  sync();
}

