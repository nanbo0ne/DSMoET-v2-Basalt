/* IndexedDB is per browser profile and exact local origin. No chat text leaves this origin. */
import {id,toast} from './common.js';
let db=null;
let warned=false;
export const fresh=()=>({id:id(),title:'新对话',time:Date.now(),items:[],draft:'',files:[]});
const notify=()=>{if(!warned){warned=true;toast('浏览器存储不可用，请在关闭前导出重要对话。')}};
function operate(method,value,mode='readwrite'){
  if(!db)return Promise.resolve(null);
  return new Promise(resolve=>{
    try{
      const tx=db.transaction('threads',mode);
      const obj=tx.objectStore('threads');
      const req=value===undefined?obj[method]():obj[method](value);
      tx.oncomplete=()=>resolve(req.result);
      tx.onabort=tx.onerror=()=>{notify();resolve(null)};
    }catch{notify();resolve(null)}
  });
}
export async function openStore(){
  try{
    db=await new Promise((resolve,reject)=>{
      const request=indexedDB.open('dsmoet.v2',1);
      request.onupgradeneeded=()=>request.result.createObjectStore('threads',{keyPath:'id'});
      request.onerror=request.onblocked=()=>reject();
      request.onsuccess=()=>resolve(request.result);
    });
    const arr=await operate('getAll',undefined,'readonly');
    return (arr||[]).filter(x=>x.id&&Array.isArray(x.items)).sort((a,b)=>b.time-a.time);
  }catch{notify();return []}
}
export const write=thread=>operate('put',thread);
export const drop=uid=>operate('delete',uid);
export const erase=()=>operate('clear');
export async function latest(uid){return operate('get',uid,'readonly')}

