// UNRUN / UNCOMPILED reference. User explicitly requested no CUDA execution.
// Float32 contiguous arrays; indices UInt32; scalar parameters passed by value.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

struct P {uint32_t n,m,k,d,flag;float lr,eps;};
#define ARGS const float* a,const float* b,const float* c,float* out,const uint32_t* ix,const uint32_t* rp,P p
#define INDEX (blockIdx.x*blockDim.x+threadIdx.x)

__global__ void k01_copy(ARGS) {uint32_t i=INDEX;if(i<p.n)out[i]=a[i];}
__global__ void k01_add(ARGS) {uint32_t i=INDEX;if(i<p.n)out[i]=a[i]+b[i];}
__global__ void k02_transpose(ARGS) {
    uint32_t x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x<p.m && y<p.n)out[x*p.n+y]=a[y*p.m+x];
}
__global__ void k02_transpose_tiled(ARGS) {
    __shared__ float tile[16][17];
    uint32_t tx=threadIdx.x,ty=threadIdx.y,x=blockIdx.x*16+tx,y=blockIdx.y*16+ty;
    tile[ty][tx]=(x<p.m && y<p.n)?a[y*p.m+x]:0.f;
    __syncthreads();
    uint32_t ox=blockIdx.y*16+tx,oy=blockIdx.x*16+ty;
    if(ox<p.n && oy<p.m)out[oy*p.n+ox]=tile[tx][ty];
}
__global__ void k03_reduce(ARGS) {
    __shared__ float vals[256];
    uint32_t i=INDEX,t=threadIdx.x;
    vals[t]=i<p.n?a[i]:(p.flag?-INFINITY:0.f);
    __syncthreads();
    for(uint32_t offset=128;offset;offset/=2) {
        if(t<offset)vals[t]=p.flag?fmaxf(vals[t],vals[t+offset]):vals[t]+vals[t+offset];
        __syncthreads();
    }
    if(!t)out[blockIdx.x]=vals[0];
}
__global__ void k03_rows(ARGS) {
    uint32_t row=INDEX;if(row>=p.n)return;
    float s=p.flag?-INFINITY:0.f;
    for(uint32_t j=0;j<p.m;++j)s=p.flag?fmaxf(s,a[row*p.m+j]):s+a[row*p.m+j];
    out[row]=s;
}
__global__ void k04_fused(ARGS) {uint32_t i=INDEX;if(i<p.n)out[i]=fmaxf(a[i]*b[i]+c[i],0.f);}
__global__ void k05_gemm(ARGS) {
    uint32_t col=blockIdx.x*16+threadIdx.x,row=blockIdx.y*16+threadIdx.y;
    if(row>=p.n || col>=p.m)return;
    float sum=0;for(uint32_t k=0;k<p.k;++k)sum+=a[row*p.k+k]*b[k*p.m+col];
    out[row*p.m+col]=sum;
}
__global__ void k05_gemm_tiled(ARGS) {
    __shared__ float aa[16][16],bb[16][16];
    uint32_t tx=threadIdx.x,ty=threadIdx.y,row=blockIdx.y*16+ty,col=blockIdx.x*16+tx;
    float sum=0;
    for(uint32_t start=0;start<p.k;start+=16) {
        aa[ty][tx]=(row<p.n && start+tx<p.k)?a[row*p.k+start+tx]:0.f;
        bb[ty][tx]=(start+ty<p.k && col<p.m)?b[(start+ty)*p.m+col]:0.f;
        __syncthreads();
        for(uint32_t k=0;k<16;++k)sum+=aa[ty][k]*bb[k][tx];
        __syncthreads();
    }
    if(row<p.n && col<p.m)out[row*p.m+col]=sum;
}
__global__ void k06_softmax(ARGS) {
    uint32_t row=INDEX;if(row>=p.n)return;
    float mx=-INFINITY,den=0;
    for(uint32_t j=0;j<p.m;++j)mx=fmaxf(mx,a[row*p.m+j]);
    if(!isfinite(mx)){for(uint32_t j=0;j<p.m;++j)out[row*p.m+j]=0;return;}
    for(uint32_t j=0;j<p.m;++j)den+=expf(a[row*p.m+j]-mx);
    for(uint32_t j=0;j<p.m;++j)out[row*p.m+j]=expf(a[row*p.m+j]-mx)/den;
}
__global__ void k07_layernorm(ARGS) {
    uint32_t row=INDEX;if(row>=p.n)return;
    float mean=0,var=0;
    for(uint32_t j=0;j<p.m;++j)mean+=a[row*p.m+j];mean/=p.m;
    for(uint32_t j=0;j<p.m;++j){float z=a[row*p.m+j]-mean;var+=z*z;}
    float inv=rsqrtf(var/p.m+p.eps);
    for(uint32_t j=0;j<p.m;++j)out[row*p.m+j]=(a[row*p.m+j]-mean)*inv*b[j]+c[j];
}
__global__ void k08_sgd(ARGS) {uint32_t i=INDEX;if(i<p.n)out[i]=a[i]-p.lr*b[i];}
__global__ void k09_histogram(ARGS) {
    // Deliberate no-atomics baseline: O(samples*bins).
    uint32_t bin=INDEX;if(bin>=p.m)return;float count=0,g=0,h=0;
    for(uint32_t i=0;i<p.n;++i)if(ix[i]==bin){count+=1;g+=a[i];h+=b[i];}
    out[bin*3]=count;out[bin*3+1]=g;out[bin*3+2]=h;
}
__global__ void k10_gather(ARGS) {uint32_t i=INDEX;if(i<p.m*p.d)out[i]=a[ix[i/p.d]*p.d+i%p.d];}
__global__ void k10_scatter(ARGS) {
    // Output-centric deterministic reference, not the fast atomic implementation.
    uint32_t i=INDEX;if(i>=p.n*p.d)return;float sum=0;
    for(uint32_t e=0;e<p.m;++e)if(ix[e]==i/p.d)sum+=a[e*p.d+i%p.d];
    out[i]=sum;
}
__global__ void k11_csr(ARGS) {
    uint32_t i=INDEX;if(i>=p.n*p.d)return;
    uint32_t row=i/p.d,f=i%p.d,start=rp[row],end=rp[row+1];float sum=0;
    for(uint32_t e=start;e<end;++e)sum+=a[ix[e]*p.d+f];
    out[i]=(p.flag && end>start)?sum/float(end-start):sum;
}
__global__ void k12_segment_softmax(ARGS) {
    uint32_t row=INDEX;if(row>=p.n)return;
    uint32_t start=rp[row],end=rp[row+1];float mx=-INFINITY,den=0;
    for(uint32_t e=start;e<end;++e)mx=fmaxf(mx,a[e]);
    if(!isfinite(mx)){for(uint32_t e=start;e<end;++e)out[e]=0;return;}
    for(uint32_t e=start;e<end;++e)den+=expf(a[e]-mx);
    for(uint32_t e=start;e<end;++e)out[e]=expf(a[e]-mx)/den;
}
__device__ float sigmoid_ref(float x){return 1.f/(1.f+expf(-x));}
__global__ void k13_lstm(ARGS) {
    uint32_t i=INDEX;if(i>=p.n*p.d)return;
    uint32_t batch=i/p.d,j=i%p.d,base=batch*4*p.d;
    float ii=sigmoid_ref(a[base+j]),ff=sigmoid_ref(a[base+p.d+j]);
    float gg=tanhf(a[base+2*p.d+j]),oo=sigmoid_ref(a[base+3*p.d+j]);
    float cn=ff*b[i]+ii*gg;
    out[batch*2*p.d+j]=oo*tanhf(cn);out[batch*2*p.d+p.d+j]=cn;
}
__global__ void k14_attention(ARGS) {
    // N x D, D<=64, causal optional; online key tiles, private accumulator.
    uint32_t row=INDEX;if(row>=p.n)return;
    float acc[64];for(uint32_t f=0;f<p.d;++f)acc[f]=0;
    float mx=-INFINITY,den=0,scale=rsqrtf(float(p.d));
    for(uint32_t start=0;start<p.n;start+=16) {
        uint32_t end=(start+16<p.n)?start+16:p.n;
        for(uint32_t key=start;key<end;++key) {
            if(p.flag && key>row)continue;
            float score=0;for(uint32_t f=0;f<p.d;++f)score+=a[row*p.d+f]*b[key*p.d+f];
            score*=scale;
            float next=fmaxf(mx,score),alpha=expf(mx-next),prob=expf(score-next);
            den=den*alpha+prob;
            for(uint32_t f=0;f<p.d;++f)acc[f]=acc[f]*alpha+prob*c[key*p.d+f];
            mx=next;
        }
    }
    for(uint32_t f=0;f<p.d;++f)out[row*p.d+f]=den>0?acc[f]/den:0;
}

static void checked(cudaError_t status) {
    if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
}
struct Buffers {
    std::vector<void*> allocations;
    ~Buffers(){for(void* ptr:allocations)cudaFree(ptr);}
    void* allocate(size_t bytes,const void* source=nullptr) {
        void* ptr=nullptr;checked(cudaMalloc(&ptr,bytes?bytes:4));allocations.push_back(ptr);
        if(source && bytes)checked(cudaMemcpy(ptr,source,bytes,cudaMemcpyHostToDevice));
        return ptr;
    }
};
static thread_local std::string last_error;
extern "C" const char* reference_last_error(){return last_error.c_str();}

// HOST helper intentionally includes allocation, H2D, synchronization, D2H.
// It verifies small examples; it must not be used as a kernel-only benchmark.
extern "C" int reference_run(const char* name,
    const float* ha,size_t na,const float* hb,size_t nb,const float* hc,size_t nc,
    const uint32_t* hi,size_t ni,const uint32_t* hr,size_t nr,
    float* ho,size_t no,uint32_t n,uint32_t m,uint32_t k,uint32_t d,uint32_t flag,float lr,float eps) {
    try {
        last_error.clear();
        if(!n || !m || !k || !d || !no)throw std::runtime_error("positive dimensions required");
        if(!strcmp(name,"k14_attention") && d>64)throw std::runtime_error("D must be <=64");
        Buffers mem;
        auto a=static_cast<float*>(mem.allocate(na*4,ha));
        auto b=static_cast<float*>(mem.allocate(nb*4,hb));
        auto c=static_cast<float*>(mem.allocate(nc*4,hc));
        auto out=static_cast<float*>(mem.allocate(no*4));
        auto ix=static_cast<uint32_t*>(mem.allocate(ni*4,hi));
        auto rp=static_cast<uint32_t*>(mem.allocate(nr*4,hr));
        P p{n,m,k,d,flag,lr,eps};
        const dim3 block2(16,16),grid2((m+15)/16,(n+15)/16);
#define LAUNCH1(fn,total) fn<<<((total)+255)/256,256>>>(a,b,c,out,ix,rp,p)
#define LAUNCH2(fn) fn<<<grid2,block2>>>(a,b,c,out,ix,rp,p)
        if(!strcmp(name,"k01_copy")){LAUNCH1(k01_copy,n);}
        else if(!strcmp(name,"k01_add")){LAUNCH1(k01_add,n);}
        else if(!strcmp(name,"k02_transpose")){LAUNCH2(k02_transpose);}
        else if(!strcmp(name,"k02_transpose_tiled")){LAUNCH2(k02_transpose_tiled);}
        else if(!strcmp(name,"k03_reduce")){LAUNCH1(k03_reduce,n);}
        else if(!strcmp(name,"k03_rows")){LAUNCH1(k03_rows,n);}
        else if(!strcmp(name,"k04_fused")){LAUNCH1(k04_fused,n);}
        else if(!strcmp(name,"k05_gemm")){LAUNCH2(k05_gemm);}
        else if(!strcmp(name,"k05_gemm_tiled")){LAUNCH2(k05_gemm_tiled);}
        else if(!strcmp(name,"k06_softmax")){LAUNCH1(k06_softmax,n);}
        else if(!strcmp(name,"k07_layernorm")){LAUNCH1(k07_layernorm,n);}
        else if(!strcmp(name,"k08_sgd")){LAUNCH1(k08_sgd,n);}
        else if(!strcmp(name,"k09_histogram")){LAUNCH1(k09_histogram,m);}
        else if(!strcmp(name,"k10_gather")){LAUNCH1(k10_gather,m*d);}
        else if(!strcmp(name,"k10_scatter")){LAUNCH1(k10_scatter,n*d);}
        else if(!strcmp(name,"k11_csr")){LAUNCH1(k11_csr,n*d);}
        else if(!strcmp(name,"k12_segment_softmax")){LAUNCH1(k12_segment_softmax,n);}
        else if(!strcmp(name,"k13_lstm")){LAUNCH1(k13_lstm,n*d);}
        else if(!strcmp(name,"k14_attention")){LAUNCH1(k14_attention,n);}
        else throw std::runtime_error("unknown kernel name");
        checked(cudaGetLastError());checked(cudaDeviceSynchronize());
        checked(cudaMemcpy(ho,out,no*4,cudaMemcpyDeviceToHost));
        return 0;
    }catch(const std::exception& e){last_error=e.what();return 1;}
}
