#include <metal_stdlib>
using namespace metal;

// Host contract: Float32 contiguous buffers, UInt32 indices, dimensions > 0.
// n,m,k,d mean different dimensions per kernel; see README/Swift cases.
struct P { uint n, m, k, d, flag; float lr, eps; };
#define ARGS device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device const float* c [[buffer(2)]], device float* out [[buffer(3)]], device const uint* ix [[buffer(4)]], device const uint* rp [[buffer(5)]], constant P& p [[buffer(6)]]

kernel void k01_copy(ARGS, uint i [[thread_position_in_grid]]) {
    if (i < p.n) out[i] = a[i];
}
kernel void k01_add(ARGS, uint i [[thread_position_in_grid]]) {
    if (i < p.n) out[i] = a[i] + b[i];
}
kernel void k02_transpose(ARGS, uint2 gid [[thread_position_in_grid]]) {
    if (gid.y < p.n && gid.x < p.m) out[gid.x*p.n+gid.y] = a[gid.y*p.m+gid.x];
}
kernel void k02_transpose_tiled(ARGS, uint2 tid [[thread_position_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float tile[16][17];
    uint x = group.x*16+tid.x, y = group.y*16+tid.y;
    tile[tid.y][tid.x] = (x < p.m && y < p.n) ? a[y*p.m+x] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ox = group.y*16+tid.x, oy = group.x*16+tid.y;
    if (ox < p.n && oy < p.m) out[oy*p.n+ox] = tile[tid.x][tid.y];
}
kernel void k03_reduce(ARGS, uint i [[thread_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    // Exactly 256 threads per group, power-of-two reduction, partial results.
    threadgroup float values[256];
    values[t] = i < p.n ? a[i] : (p.flag ? -INFINITY : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset=128; offset>0; offset/=2) {
        if (t < offset) values[t] = p.flag ? max(values[t],values[t+offset]) : values[t]+values[t+offset];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) out[g] = values[0];
}
kernel void k03_rows(ARGS, uint row [[thread_position_in_grid]]) {
    if (row >= p.n) return;
    float s = p.flag ? -INFINITY : 0.0f;
    for (uint j=0; j<p.m; ++j) s = p.flag ? max(s,a[row*p.m+j]) : s+a[row*p.m+j];
    out[row] = s;
}
kernel void k04_fused(ARGS, uint i [[thread_position_in_grid]]) {
    if (i < p.n) out[i] = max(a[i]*b[i]+c[i],0.0f);
}
kernel void k05_gemm(ARGS, uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= p.n || gid.x >= p.m) return;
    float sum=0;
    for (uint k=0;k<p.k;++k) sum += a[gid.y*p.k+k]*b[k*p.m+gid.x];
    out[gid.y*p.m+gid.x]=sum;
}
kernel void k05_gemm_tiled(ARGS, uint2 t [[thread_position_in_threadgroup]], uint2 g [[threadgroup_position_in_grid]]) {
    threadgroup float aa[16][16], bb[16][16];
    uint row=g.y*16+t.y, col=g.x*16+t.x;
    float sum=0;
    for (uint start=0;start<p.k;start+=16) {
        aa[t.y][t.x]=(row<p.n && start+t.x<p.k) ? a[row*p.k+start+t.x] : 0.0f;
        bb[t.y][t.x]=(start+t.y<p.k && col<p.m) ? b[(start+t.y)*p.m+col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k=0;k<16;++k) sum += aa[t.y][k]*bb[k][t.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row<p.n && col<p.m) out[row*p.m+col]=sum;
}
kernel void k06_softmax(ARGS, uint row [[thread_position_in_grid]]) {
    if (row>=p.n) return;
    float mx=-INFINITY, den=0;
    for (uint j=0;j<p.m;++j) mx=max(mx,a[row*p.m+j]);
    if (!isfinite(mx)) { for(uint j=0;j<p.m;++j) out[row*p.m+j]=0; return; }
    for (uint j=0;j<p.m;++j) den+=exp(a[row*p.m+j]-mx);
    for (uint j=0;j<p.m;++j) out[row*p.m+j]=exp(a[row*p.m+j]-mx)/den;
}
kernel void k07_layernorm(ARGS, uint row [[thread_position_in_grid]]) {
    if (row>=p.n) return;
    float mean=0, var=0;
    for (uint j=0;j<p.m;++j) mean+=a[row*p.m+j];
    mean/=float(p.m);
    for(uint j=0;j<p.m;++j) {float z=a[row*p.m+j]-mean;var+=z*z;}
    float inv=rsqrt(var/float(p.m)+p.eps);
    for(uint j=0;j<p.m;++j) out[row*p.m+j]=(a[row*p.m+j]-mean)*inv*b[j]+c[j];
}
kernel void k08_sgd(ARGS, uint i [[thread_position_in_grid]]) {
    if(i<p.n) out[i]=a[i]-p.lr*b[i];
}
kernel void k09_histogram(ARGS, uint bin [[thread_position_in_grid]]) {
    // Deterministic output-centric baseline: O(samples*bins), not atomic fast path.
    if(bin>=p.m) return;
    float count=0,g=0,h=0;
    for(uint i=0;i<p.n;++i) if(ix[i]==bin) {count+=1;g+=a[i];h+=b[i];}
    out[bin*3]=count;out[bin*3+1]=g;out[bin*3+2]=h;
}
kernel void k10_gather(ARGS, uint i [[thread_position_in_grid]]) {
    if(i<p.m*p.d) out[i]=a[ix[i/p.d]*p.d+i%p.d];
}
kernel void k10_scatter(ARGS, uint i [[thread_position_in_grid]]) {
    // No float atomics required; intentionally O(nodes*edges*width).
    if(i>=p.n*p.d) return;
    uint node=i/p.d, feature=i%p.d;float sum=0;
    for(uint e=0;e<p.m;++e) if(ix[e]==node) sum+=a[e*p.d+feature];
    out[i]=sum;
}
kernel void k11_csr(ARGS, uint i [[thread_position_in_grid]]) {
    if(i>=p.n*p.d) return;
    uint row=i/p.d,f=i%p.d,start=rp[row],end=rp[row+1];float sum=0;
    for(uint e=start;e<end;++e) sum+=a[ix[e]*p.d+f];
    out[i]=(p.flag && end>start) ? sum/float(end-start) : sum;
}
kernel void k12_segment_softmax(ARGS, uint row [[thread_position_in_grid]]) {
    if(row>=p.n) return;
    uint start=rp[row],end=rp[row+1];float mx=-INFINITY,den=0;
    for(uint e=start;e<end;++e) mx=max(mx,a[e]);
    if(!isfinite(mx)) {for(uint e=start;e<end;++e) out[e]=0;return;}
    for(uint e=start;e<end;++e) den+=exp(a[e]-mx);
    for(uint e=start;e<end;++e) out[e]=exp(a[e]-mx)/den;
}
inline float sigmoid(float x) {return 1.0f/(1.0f+exp(-x));}
kernel void k13_lstm(ARGS, uint i [[thread_position_in_grid]]) {
    // a [batch,4H] in i/f/g/o order; b [batch,H] old c; out [batch,2H] h/c.
    if(i>=p.n*p.d) return;
    uint batch=i/p.d,j=i%p.d,base=batch*4*p.d;
    float ii=sigmoid(a[base+j]),ff=sigmoid(a[base+p.d+j]);
    float gg=tanh(a[base+2*p.d+j]),oo=sigmoid(a[base+3*p.d+j]);
    float cn=ff*b[i]+ii*gg;
    out[batch*2*p.d+j]=oo*tanh(cn);out[batch*2*p.d+p.d+j]=cn;
}
kernel void k14_attention(ARGS, uint row [[thread_position_in_grid]]) {
    // q/k/v [N,D], D<=64, one independent query per thread, key tiles of 16.
    // Online exact-attention forward, no shared K/V tile or matrix acceleration.
    if(row>=p.n) return;
    float acc[64];for(uint f=0;f<p.d;++f) acc[f]=0;
    float mx=-INFINITY,den=0,scale=rsqrt(float(p.d));
    for(uint start=0;start<p.n;start+=16) {
        for(uint key=start;key<min(start+16,p.n);++key) {
            if(p.flag && key>row) continue;
            float score=0;for(uint f=0;f<p.d;++f) score+=a[row*p.d+f]*b[key*p.d+f];
            score*=scale;
            float next=max(mx,score),alpha=exp(mx-next),prob=exp(score-next);
            den=den*alpha+prob;
            for(uint f=0;f<p.d;++f) acc[f]=acc[f]*alpha+prob*c[key*p.d+f];
            mx=next;
        }
    }
    for(uint f=0;f<p.d;++f) out[row*p.d+f]=den>0 ? acc[f]/den : 0;
}
