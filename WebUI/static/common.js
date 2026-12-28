export function element(name,cls='',txt){
  const e=document.createElement(name);
  if(cls)e.className=cls;
  if(txt!==undefined)e.textContent=String(txt);
  return e;
}
export function icon(name, size=18){
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('class','icon');svg.setAttribute('width',size);svg.setAttribute('height',size);
  svg.setAttribute('aria-hidden','true');
  const use=document.createElementNS(svg.namespaceURI,'use');
  use.setAttribute('href','/static/icons.svg#'+name);
  svg.append(use);
  return svg;
}
export function action(label,name,fn,cls='icon-btn',visible=false){
  const b=element('button',cls);
  b.type='button';b.setAttribute('aria-label',label);b.title=label;
  if(name)b.append(icon(name));
  if(visible)b.append(document.createTextNode(label));
  b.addEventListener('click',fn);
  return b;
}
export function symbols(root=document){
  for(const el of root.querySelectorAll('[data-i]')){
    el.prepend(icon(el.dataset.i,Number(el.dataset.size||18)));
    el.removeAttribute('data-i');
  }
}
let hide;
export function toast(message){
  const t=document.getElementById('toast');if(!t)return;
  t.textContent=message;t.hidden=false;clearTimeout(hide);
  hide=setTimeout(()=>t.hidden=true,3200);
}
export async function copy(text){
  try{await navigator.clipboard.writeText(text);toast('已复制')}
  catch{toast('无法访问剪贴板，请手动复制')}
}
export const fmt=n=>n==null||!Number.isFinite(n)?'—':n.toLocaleString('en-US',{maximumFractionDigits:2});
export const dec=(n,p=1)=>n==null||!Number.isFinite(n)?'—':n.toFixed(p);
export const $=id=>document.getElementById(id);
export const put=(id,text)=>{const e=$(id);if(e&&e.textContent!==String(text))e.textContent=text};
export const date=t=>new Date(t*1000).toLocaleTimeString('zh-CN',{hour12:false});
export const id=()=>crypto.randomUUID().replaceAll('-','').slice(0,24);
export function saveText(name,value,type='text/markdown'){
  const a=element('a');a.href=URL.createObjectURL(new Blob([value],{type:type+';charset=utf-8'}));a.download=name;
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500);
}
export const MODEL='deepseek-v4-flash-preview';
export async function api(path,body,signal){
  const r=await fetch(path,{cache:'no-store',signal,...(body?{method:'POST',headers:{'Content-Type':'application/json','X-DSMoET':'panel'},body:JSON.stringify(body)}:{})});
  let data;
  try{data=await r.json()}catch{throw new Error('服务未返回有效数据')}
  if(!r.ok)throw new Error(data.error?.message||('请求失败 '+r.status));
  return data;
}
export async function stream(body,uid,signal,receive){
  const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json','X-DSMoET':'panel','X-DSMoET-Request-Id':uid},signal,
    body:JSON.stringify({...body,stream:true,stream_options:{include_usage:true}})});
  if(!r.ok)throw new Error((await r.json()).error?.message||('请求失败 '+r.status));
  const reader=r.body.getReader(),decoder=new TextDecoder();
  let buffer='',finished=false,result={};
  try{
    for(;;){
      const part=await reader.read();
      if(part.done)break;
      buffer+=decoder.decode(part.value,{stream:true});
      const lines=buffer.split('\n');buffer=lines.pop();
      for(let raw of lines){
        raw=raw.trim();
        if(!raw.startsWith('data:'))continue;
        const value=raw.slice(5).trim();
        if(value==='[DONE]'){finished=true;continue}
        const j=JSON.parse(value);
        if(j.error)throw new Error(j.error.message);
        if(j.usage){result.usage=j.usage;result.metrics=j.timings}
        for(const ch of j.choices||[]){
          if(ch.delta)receive(ch.delta);
          if(ch.finish_reason)result.finish=ch.finish_reason;
        }
      }
    }
    if(!finished)throw new Error('生成连接中断，已保留收到的内容。');
    return result;
  }finally{reader.releaseLock()}
}
