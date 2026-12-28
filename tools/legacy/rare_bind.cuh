// For the older two-file adapter only. Include after rare.cuh in small4.cu.
API rare_bind(int i,int k,U *host){
 if(i<3||i>=41||k<0||k>=256||!host||((uintptr_t)host&31))return -112;
 auto &p=pool[i];
 if(p.tier[k]!=2||p.alt[k]||!p.tag)return -114;
 p.alt[k]=host;
 return 0;
}
