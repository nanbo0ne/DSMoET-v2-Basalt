/* Vector elevation lines, drawn locally. */
export function landscape(el){
  const ns='http://www.w3.org/2000/svg';
  function make(parent,key,values){
    const e=document.createElementNS(ns,key);
    for(const [k,v] of Object.entries(values))e.setAttribute(k,String(v));
    parent.append(e);return e;
  }
  const defs=make(el,'defs',{});
  const gradient=make(defs,'linearGradient',{id:'ridges',x1:'0%',y1:'0%',x2:'100%',y2:'0%'});
  for(const [x,c,o] of [[0,'#5278ff',0],[.14,'#839ef9',.45],[.36,'#376aff',1],[.53,'#3153de',1],[.72,'#369de4',.91],[.88,'#3fc4bb',.43],[1,'#3fc4bb',0]]){
    make(gradient,'stop',{offset:x,'stop-color':c,'stop-opacity':o});
  }
  const g=(x,m,d)=>Math.exp(-Math.pow((x-m)/d,2));
  for(let i=0;i<35;i++){
    const t=i/34;
    const points=[];
    for(let n=0;n<=220;n++){
      const x=3*n;
      const left=g(x,208+40*t,58+23*t)*(34+16*Math.sin(t*4.2));
      const peak=g(x,365-80*t,60+8*t)*(94-63*t);
      const right=g(x,449-14*t,44+32*t)*(22+29*Math.sin(t*3.2));
      const tilt=6*Math.sin(x/30+4*t)*g(x,320,165);
      const y=104+22*t-(left+peak+right+tilt)*(1-.32*t)+2*Math.sin(x/26+8*t);
      points.push((n?'L':'M')+x+','+y.toFixed(2));
    }
    make(el,'path',{d:points.join(' '),fill:'none',stroke:'url(#ridges)','stroke-width':i%6===0?1.3:.92,opacity:(.87-.49*t).toFixed(2)});
  }
}

