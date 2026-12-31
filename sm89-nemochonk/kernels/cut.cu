// route group scratch valid_ptr is unused from the last route op through FC2.
// 16 aligned slots per group of 256. Input is the actual number of active groups.
extern "C" __global__ void ncut(const int *active,int *out){
 int t=threadIdx.x;
 if(t<7)out[4*t]=max(0,min(256,*active-256*t));
}
