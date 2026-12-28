// Streaming a group of known tokens through one layer at a time.
// Each expert missing from the permanent device set needs one H2D transfer
// for the entire group, not one per use. The decoder remains token-major.
static F *history;
static B *batch_emb;
static int *positions,*batch_ids,*seq_cursor,*seq_routes;
// Reuse the first few replaceable cache rows as a scratch bank. Their
// tags are invalidated before reuse. Permanent experts are never overwritten.
static U *cold_bank;
static U *slots_bank[256];
static bool scratch_layer[43];
static int nbank;
static size_t count_bank(){
 size_t peak=0,bytes=9633792;
 for(int i=0;i<43;i++){
  auto& p=pool[i];
  if(p.mode)peak=std::max(peak,p.size*(256-p.ng-p.nx));
  if(p.mode&&p.size!=bytes)return 0;
 }
 int n=0;
 for(int i=3;i<41;i++)n+=extra[i].count;
 return std::min((size_t)n*bytes,peak);
}
static U **full_table;
static size_t bank_size;
static int batch_count;
#include "prefill.cuh"
__global__ void load_slot(F *h,F *hist,B *emb,const int *pos,const int *ids,int *cursor,bool first){
 int j=blockIdx.x*256+threadIdx.x;
 int slot=*cursor;
 if(!j){dpos=pos[slot];did=ids[slot];}
 if(first){
   uint2 b=((uint2*)(emb+slot*4096))[j%1024];
   ((float4*)h)[j]=make_float4(__uint_as_float(b.x<<16),__uint_as_float(b.x&0xffff0000u),__uint_as_float(b.y<<16),__uint_as_float(b.y&0xffff0000u));
 }else ((float4*)h)[j]=((float4*)(hist+(size_t)slot*16384))[j];
}
__global__ void save_slot(F *h,F *hist,int *cursor,int *log,int *ids){
 int slot=*cursor;
 int j=blockIdx.x*256+threadIdx.x;
 if(j<6)log[slot*6+j]=ids[j];
 ((float4*)(hist+(size_t)slot*16384))[j]=((float4*)h)[j];
}
__global__ void advance_slot(int *cursor){++*cursor;}
API batch_bytes(int n,size_t *needed){
 if(n<1||n>16384)return -61;
 size_t peak=0;
 for(int i=0;i<43;i++){
  auto& p=pool[i];
  if(p.mode)peak=std::max(peak,p.size*(256-p.ng-p.nx));
 }
 *needed=(peak-count_bank())+(size_t)n*(65536+8192+32)+4096+sizeof(PromptWork);
 return 0;
}
API begin_group(int n,int* id,int* pos){
 if(history||!embedding_source||n<1||n>16384)return -62;
 size_t least=0;int status=batch_bytes(n,&least);if(status)return status;
 batch_count=n;bank_size=least-(size_t)n*(65536+8192+32)-4096-sizeof(PromptWork);
 nbank=0;
 memset(scratch_layer,0,sizeof(scratch_layer));
 if(bank_size)CK(cudaMalloc(&cold_bank,bank_size));
 size_t reused=count_bank();
 if(reused){
  for(int i=3;i<41 && nbank*9633792ull<reused;i++){
   auto& a=extra[i];if(!a.count)continue;
   scratch_layer[i]=true;
   CK(cudaMemset(a.gpu,0,sizeof(Dyn)));
   a.rec=Recency{};
   for(int j=0;j<a.count&&nbank*9633792ull<reused;j++)slots_bank[nbank++]=a.base+(size_t)j*9633792;
  }
 }
 bank_size+=reused;
 CK(cudaMalloc(&pw,sizeof(PromptWork)));
 CK(cudaMalloc(&full_table,256*8));
 CK(cudaMalloc(&history,(size_t)n*65536));
 CK(cudaMalloc(&batch_emb,(size_t)n*8192));CK(cudaMalloc(&batch_ids,n*4));CK(cudaMalloc(&positions,n*4));CK(cudaMalloc(&seq_cursor,4));
 CK(cudaMalloc(&seq_routes,n*6*4));
 std::vector<U> embed_host((size_t)n*8192);
 for(int j=0;j<n;j++){
  if(id[j]<0||id[j]>=129280||pos[j]<0||pos[j]>=context)return -63;
  memcpy(embed_host.data()+j*8192,embedding_source+id[j]*8192,8192);
 }
 CK(cudaMemcpy(batch_emb,embed_host.data(),n*8192,cudaMemcpyHostToDevice));
 CK(cudaMemcpy(batch_ids,id,n*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(positions,pos,n*4,cudaMemcpyHostToDevice));
 return 0;
}
API end_group(){
 CK(cudaStreamSynchronize(st));
 if(cold_bank){CK(cudaFree(cold_bank));cold_bank=nullptr;}
 CK(cudaFree(pw));pw=nullptr;
 CK(cudaFree(history));history=nullptr;
 CK(cudaFree(batch_emb));CK(cudaFree(batch_ids));CK(cudaFree(positions));CK(cudaFree(seq_cursor));
 CK(cudaFree(seq_routes));CK(cudaFree(full_table));batch_count=0;return 0;
}
static int fill_layer(int i,Pool &local){
 if(!local.mode)return 0;
 if(local.size*(256-local.ng-local.nx)>bank_size)return -64;
 size_t used=0;
 for(int k=0;k<256;k++){
  if(!local.tier[k])continue;
  int mapped=local.tier[k]==1;
  U* src=mapped?local.pin+local.slot[k]*local.size:local.file[k];
  local.a[k]=used/local.size<nbank?slots_bank[used/local.size]:cold_bank+(used-nbank*local.size);
  size_t size=local.size;if(local.alt[k]){src=local.alt[k];size=7077888;}
  CK(cudaMemcpyAsync(local.a[k],src,size,cudaMemcpyHostToDevice,st));
  used+=local.size;traffic[1+(!mapped)]+=size;
 }
 CK(cudaMemcpyAsync(full_table,local.a,256*8,cudaMemcpyHostToDevice,st));
 local.lookup=full_table;local.mode=0;
 CK(cudaStreamSynchronize(st));return 0;
}
static int out_head(F *result){
 F *x=buf,*y=x+4096;
 head_mix<<<1,256,0,st>>>(H,G.hf,G.hs,G.hb,x);rms(x,G.norm,y,4096);mv(y,G.out,Z,4096,129280);
 CK(cudaMemcpyAsync(result,Z,129280*4,cudaMemcpyDeviceToHost,st));return 0;
}
API layer_group(int i,const int* pos,F *out,int all_logits,int *route_out){
 if(!history||i<0||i>=43||!pos)return -65;
 Pool local=pool[i];
 if(int ret=fill_layer(i,local))return ret;
 cudaGraphExec_t g[3]={};
 int latest=-1;
 CK(cudaMemsetAsync(seq_cursor,0,4,st));CK(cudaStreamSynchronize(st));
 bool tiled=!all_logits && tensor_layers==5 && batch_count>=16;
 HcArgs hc;hc.n_embd=4096;hc.rms_eps=1e-6f;
 for(int j=0;j<batch_count;j++){
  if(tiled&&j%PT==0)before_attention(i,j,std::min(PT,batch_count-j),hc);
  int t=pos[j],phase=(t%128==127)?2:(t%4==3)?1:0;
  int bucket=(t/2048)*2+((t+1)/4>512);
  if(bucket!=latest){
   CK(cudaStreamSynchronize(st));for(auto& e:g)if(e){CK(cudaGraphExecDestroy(e));e=nullptr;}
   latest=bucket;
  }
  if(!g[phase]){
   cudaGraph_t a=nullptr;CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeRelaxed));
   int ret=0;
   if(tiled){
    F *x=buf,*slot=buf+4096,*tmp=buf+8192,*q=tmp+32768,*a=q+32768,*b=a+32768;
    prompt_load<<<128,256,0,st>>>(pw,x,q,a,slot,positions,seq_cursor);
    ret=attention_step(i,t,x,q,a,b,tmp,slot,true);
    prompt_save<<<128,256,0,st>>>(pw,tmp,seq_cursor);
   }else{
    load_slot<<<16,256,0,st>>>(H,history,batch_emb,positions,batch_ids,seq_cursor,!i);
    ret=core_body(t,i,i+1,&local);
    save_slot<<<16,256,0,st>>>(H,history,seq_cursor,seq_routes,sel);
   }
   advance_slot<<<1,1,0,st>>>(seq_cursor);
   CK(cudaStreamEndCapture(st,&a));if(ret)return ret;
   CK(cudaGraphInstantiate(&g[phase],a,0));CK(cudaGraphDestroy(a));
  }
  CK(cudaGraphLaunch(g[phase],st));
  if(tiled&&(j%PT==PT-1||j+1==batch_count)){
   after_attention(i,j-j%PT,1+j%PT,hc,local);
   if(i==42&&j+1==batch_count)CK(cudaMemcpyAsync(H,history+j*16384,65536,cudaMemcpyDeviceToDevice,st));
  }
  if(i==42&&out&&(all_logits||j==batch_count-1)){
   if(int ret=out_head(out+(all_logits?j:0)*129280))return ret;
  }
  if(j%128==127){CK(cudaGetLastError());CK(cudaStreamSynchronize(st));}
 }
 if(route_out)CK(cudaMemcpyAsync(route_out,seq_routes,batch_count*24,cudaMemcpyDeviceToHost,st));
 CK(cudaGetLastError());CK(cudaStreamSynchronize(st));
 for(auto &e:g)if(e){CK(cudaGraphExecDestroy(e));}
 // Materialize a warm LRU from the last 128 steps, reusing on-device blocks.
 // This is optional and does not trigger any more PCIe expert uploads.
 auto &a=extra[i];
 if(a.count&&!scratch_layer[i]&&pool[i].mode){
  int recent[128*6],count=std::min(128,batch_count);
  CK(cudaMemcpy(recent,seq_routes+(batch_count-count)*6,count*24,cudaMemcpyDeviceToHost));
  Dyn cached={};bool found[256]={};int used=0;
  for(int n=count*6-1;n>=0&&used<a.count;n--){
   int k=recent[n];if((unsigned)k>255)return -96;
   if(found[k]||pool[i].tier[k]==0)continue;found[k]=true;
   cached.recent.tag[used]=k+1;cached.recent.stamp[used]=1+n/6;
   CK(cudaMemcpyAsync(a.base+used*local.size,local.a[k],local.size,cudaMemcpyDeviceToDevice,st));
   used++;
  }
  cached.recent.clock=count;a.rec=cached.recent;
  CK(cudaMemcpyAsync(a.gpu,&cached,sizeof(cached),cudaMemcpyHostToDevice,st));
  CK(cudaStreamSynchronize(st));
 }
 return 0;
}
#ifdef STREAM_REFERENCE
API share_storage(){
 if(!pool[0].gpu)return -69;
 for(int i=1;i<43;i++){pool[i]=pool[0];type[i]=39;blob[i]=13369344;}
 return 0;
}
#endif
