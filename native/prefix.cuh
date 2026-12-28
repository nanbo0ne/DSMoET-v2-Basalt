// The compressed tables are append-only. Only the rolling rows and the two
// compressors need copies to rewind the single live sequence. Never serialize.
API rolling_state(void *host, int restore, size_t *size){
 if(!size || (restore!=0 && restore!=1))return -121;
 size_t offset=0;
 auto rows=[&](F *dev,size_t pitch,size_t width,int n)->cudaError_t{
   cudaError_t rc=cudaSuccess;
   if(host){
    auto p=(U*)host+offset;
    if(offset+width*n>*size)return cudaErrorInvalidValue;
    rc=restore?cudaMemcpy2DAsync(dev,pitch,p,width,width,n,cudaMemcpyHostToDevice,st)
              :cudaMemcpy2DAsync(p,width,dev,pitch,width,n,cudaMemcpyDeviceToHost,st);
   }
   offset+=width*n;return rc;
 };
 CK(rows(K,640*512*4,128*512*4,43));
 for(F *p:{A,S}){
   CK(rows(p+2*128*1024,2*128*1024*4,8*1024*4,21));
   CK(rows(p+3*128*1024,2*128*1024*4,128*512*4,20));
 }
 for(F *p:{ikv,isc}){CK(rows(p+2*2048,2*2048*4,2048*4,21));}
 if(host){CK(cudaStreamSynchronize(st));}
 *size=offset;return 0;
}
