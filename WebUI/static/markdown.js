import {element,action,copy} from './common.js';

// Use an inert template, then reconstruct only ordinary Markdown nodes.
// Neither embedded HTML nor model-supplied remote images can run in this page.
const allowed = new Set('P H1 H2 H3 H4 H5 H6 UL OL LI PRE CODE BLOCKQUOTE STRONG EM DEL HR BR TABLE THEAD TBODY TR TD TH A'.split(' '));
function clean(node){
  if(node.nodeType===Node.TEXT_NODE)return document.createTextNode(node.data);
  if(!allowed.has(node.tagName))return document.createTextNode(node.textContent);
  const el=element(node.localName);
  if(node.tagName==='A'){
    const href=node.getAttribute('href')||'';
    if(/^https?:\/\//i.test(href)){
      el.href=href;
      el.target='_blank';
      el.rel='noopener noreferrer';
    }
  }
  if(node.tagName==='OL' && node.start>1)el.start=node.start;
  for(const child of node.childNodes)el.append(clean(child));
  return el;
}
export function markdown(container, text, math){
  try{
    const expressions=[];
    const markup=math?text.replace(/```[\s\S]*?```|`[^`\n]*`|\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\((.+?)\\\)|\$(?!\s)([^$\n]+?)\$/g,
      (whole,block,display,inline,simple)=>{
        if(whole.startsWith('`'))return whole;
        expressions.push({source:block??display??inline??simple,displayMode:!!(block||display)});
        return '\uE100'+(expressions.length-1)+'\uE101';
      }):text;
    const template=element('template');
    template.innerHTML=marked.parse(markup,{breaks:true,renderer:undefined});
    const output=document.createDocumentFragment();
    for(const child of template.content.childNodes)output.append(clean(child));
    if(expressions.length){
      const walker=document.createTreeWalker(output,NodeFilter.SHOW_TEXT);
      const nodes=[];
      while(walker.nextNode())nodes.push(walker.currentNode);
      for(const node of nodes){
        if(!node.data.includes('\uE100'))continue;
        const parts=node.data.split(/\uE100(\d+)\uE101/g);
        node.replaceWith(...parts.map((part,index)=>{
          if(index%2===0 || !expressions[part])return part;
          const expr=expressions[part], span=element('span');
          katex.render(expr.source,span,{throwOnError:false,trust:false,maxSize:20,maxExpand:500,displayMode:expr.displayMode});
          return span;
        }));
      }
    }
    for(const pre of output.querySelectorAll('pre')){
      const code=pre.textContent;
      pre.prepend(action('复制代码','Copy',()=>copy(code)));
    }
    container.replaceChildren(output);
  }catch{
    container.textContent=text;
    container.style.whiteSpace='pre-wrap';
  }
}
