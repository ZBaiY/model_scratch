import Foundation
import Metal

var selectedQuestion: String? = nil
func wanted(_ id: String) -> Bool { selectedQuestion == nil || selectedQuestion == id }

struct Params {
    var n: UInt32 = 1, m: UInt32 = 1, k: UInt32 = 1, d: UInt32 = 1, flag: UInt32 = 0
    var lr: Float = 0.01, eps: Float = 1e-5
}
enum Failure: Error { case message(String) }
func fixture(_ n: Int, _ shift: Int = 0) -> [Float] {
    (0..<n).map { Float(($0*7+shift)%23-11)/13 }
}
func close(_ actual: [Float], _ expected: [Float], _ label: String) throws {
    guard actual.count == expected.count else { throw Failure.message("shape \(label)") }
    for (i, pair) in zip(actual, expected).enumerated() {
        let (a,b) = pair
        if !a.isFinite || abs(a-b) > 3e-4+3e-4*abs(b) {
            throw Failure.message("\(label)[\(i)] actual=\(a) expected=\(b)")
        }
    }
    print("PASS \(label)")
}
func cpuSoftmax(_ x: [Float]) -> [Float] {
    guard let mx=x.max(), mx.isFinite else { return Array(repeating: 0, count: x.count) }
    let e=x.map { Float(exp(Double($0-mx))) }, den=x.map { Float(exp(Double($0-mx))) }.reduce(0,+)
    return e.map { $0/den }
}
func sigmoid(_ x: Float) -> Float { 1/(1+Float(exp(Double(-x)))) }

final class Runner {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let library: MTLLibrary
    var pipelines: [String: MTLComputePipelineState] = [:]
    init(source: String) throws {
        guard let dev=MTLCreateSystemDefaultDevice(), let q=dev.makeCommandQueue() else {
            throw Failure.message("Metal unavailable")
        }
        device=dev; queue=q
        let options=MTLCompileOptions(); options.fastMathEnabled=false
        library=try dev.makeLibrary(source: source, options: options)
        print("Metal device: \(dev.name); FP32 correctness only; no timing")
    }
    func buffer<T>(_ items: [T]) -> MTLBuffer {
        items.withUnsafeBytes { bytes in
            if bytes.count == 0 { return device.makeBuffer(length: 4, options: .storageModeShared)! }
            return device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)!
        }
    }
    func run(_ name: String, _ a: [Float], b: [Float] = [0], c: [Float] = [0],
             ix: [UInt32] = [0], rp: [UInt32] = [0], p: Params,
             count: Int, grid: (Int,Int), group: (Int,Int) = (32,1)) throws -> [Float] {
        guard count > 0 else { return [] }
        if pipelines[name] == nil {
            guard let fn=library.makeFunction(name: name) else { throw Failure.message(name) }
            pipelines[name]=try device.makeComputePipelineState(function: fn)
        }
        let pipeline=pipelines[name]!
        guard group.0*group.1 <= pipeline.maxTotalThreadsPerThreadgroup else {
            throw Failure.message("threadgroup too large for \(name)")
        }
        let buffers=[buffer(a),buffer(b),buffer(c),buffer(Array(repeating: Float.nan,count: count)),buffer(ix),buffer(rp)]
        guard let cmd=queue.makeCommandBuffer(), let enc=cmd.makeComputeCommandEncoder() else {
            throw Failure.message("encoder unavailable")
        }
        enc.setComputePipelineState(pipeline)
        for (i,buf) in buffers.enumerated() {enc.setBuffer(buf,offset: 0,index: i)}
        var params=p
        enc.setBytes(&params,length: MemoryLayout<Params>.stride,index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (grid.0+group.0-1)/group.0,height: (grid.1+group.1-1)/group.1,depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: group.0,height: group.1,depth: 1))
        enc.endEncoding();cmd.commit();cmd.waitUntilCompleted()
        if let error=cmd.error {throw error}
        return Array(UnsafeBufferPointer(start: buffers[3].contents().assumingMemoryBound(to: Float.self),count: count))
    }
    func reduce(_ input: [Float], maxMode: Bool) throws -> [Float] {
        if input.isEmpty {return [maxMode ? -Float.infinity : 0]}
        var values=input
        repeat {
            var p=Params();p.n=UInt32(values.count);p.flag=maxMode ? 1:0
            let count=(values.count+255)/256
            values=try run("k03_reduce",values,p: p,count: count,grid: (values.count,1),group: (256,1))
        } while values.count>1
        return values
    }
}

func verify(_ r: Runner) throws {
    for n in [1,257,1031] {
        var p=Params();p.n=UInt32(n)
        let a=fixture(n),b=fixture(n,3),c=fixture(n,5)
        if wanted("K01") { try close(r.run("k01_copy",a,p:p,count:n,grid:(n,1)),a,"K01 copy \(n)") }
        if wanted("K01") { try close(r.run("k01_add",a,b:b,p:p,count:n,grid:(n,1)),zip(a,b).map(+),"K01 add \(n)") }
        if wanted("K03") { try close(r.reduce(a,maxMode:false),[a.reduce(0,+)],"K03 sum \(n)") }
        if wanted("K03") { try close(r.reduce(a,maxMode:true),[a.max()!],"K03 max \(n)") }
        let fused=(0..<n).map {max(a[$0]*b[$0]+c[$0],0)}
        if wanted("K04") { try close(r.run("k04_fused",a,b:b,c:c,p:p,count:n,grid:(n,1)),fused,"K04 fused \(n)") }
        if wanted("K08") { try close(r.run("k08_sgd",a,b:b,p:p,count:n,grid:(n,1)),(0..<n).map {a[$0]-p.lr*b[$0]},"K08 SGD \(n)") }
    }
    do {
        let n=19,m=35,a=fixture(n*m)
        var p=Params();p.n=UInt32(n);p.m=UInt32(m)
        let ref=(0..<m*n).map {a[($0%n)*m+$0/n]}
        for name in ["k02_transpose","k02_transpose_tiled"] {
            if wanted("K02") { try close(r.run(name,a,p:p,count:n*m,grid:(m,n),group:(16,16)),ref,"K02 \(name)") }
        }
        for flag: UInt32 in [0,1] {
            p.flag=flag
            let ref=(0..<n).map {row -> Float in
                let part=Array(a[row*m..<(row+1)*m]);return flag==0 ? part.reduce(0,+) : part.max()!
            }
            if wanted("K03") { try close(r.run("k03_rows",a,p:p,count:n,grid:(n,1)),ref,"K03 rows \(flag)") }
        }
    }
    do {
        let n=19,m=23,k=17,a=fixture(n*k),b=fixture(k*m,4)
        var p=Params();p.n=UInt32(n);p.m=UInt32(m);p.k=UInt32(k)
        var ref=Array(repeating:Float(0),count:n*m)
        for i in 0..<n {for j in 0..<m {for t in 0..<k {ref[i*m+j]+=a[i*k+t]*b[t*m+j]}}}
        for name in ["k05_gemm","k05_gemm_tiled"] {
            if wanted("K05") { try close(r.run(name,a,b:b,p:p,count:n*m,grid:(m,n),group:(16,16)),ref,"K05 \(name)") }
        }
    }
    do {
        let n=3,m=7
        var p=Params();p.n=UInt32(n);p.m=UInt32(m)
        var a=fixture(n*m);a[0]=1000;a[1]=999
        for j in 0..<m {a[2*m+j] = -Float.infinity}
        let sm=(0..<n).flatMap {cpuSoftmax(Array(a[$0*m..<($0+1)*m]))}
        if wanted("K06") { try close(r.run("k06_softmax",a,p:p,count:n*m,grid:(n,1)),sm,"K06 stable + all masked") }
        let x=fixture(n*m),g=fixture(m,5),b=fixture(m,7)
        var norm=Array(repeating:Float(0),count:n*m)
        for row in 0..<n {
            let part=Array(x[row*m..<(row+1)*m]),mean=part.reduce(0,+)/Float(m)
            let varr=part.map {($0-mean)*($0-mean)}.reduce(0,+)/Float(m)
            for j in 0..<m {norm[row*m+j]=(part[j]-mean)/sqrt(varr+p.eps)*g[j]+b[j]}
        }
        if wanted("K07") { try close(r.run("k07_layernorm",x,b:g,c:b,p:p,count:n*m,grid:(n,1)),norm,"K07 LayerNorm") }
    }
    do {
        let bins:[UInt32]=[0,2,2,0,3,2,3],a=fixture(7),h=Array(repeating:Float(1),count:7)
        var p=Params();p.n=7;p.m=5
        var ref=Array(repeating:Float(0),count:15)
        for i in 0..<7 {let bin=Int(bins[i]);ref[3*bin]+=1;ref[3*bin+1]+=a[i];ref[3*bin+2]+=h[i]}
        if wanted("K09") { try close(r.run("k09_histogram",a,b:h,ix:bins,p:p,count:15,grid:(5,1)),ref,"K09 empty + repeated bins") }
    }
    do {
        let n=4,d=3,ids:[UInt32]=[1,1,0,2,1],a=fixture(n*d),messages=fixture(ids.count*d,3)
        var p=Params();p.n=UInt32(n);p.m=UInt32(ids.count);p.d=UInt32(d)
        let gathered=ids.flatMap {node in Array(a[Int(node)*d..<(Int(node)+1)*d])}
        if wanted("K10") { try close(r.run("k10_gather",a,ix:ids,p:p,count:ids.count*d,grid:(ids.count*d,1)),gathered,"K10 gather") }
        var scattered=Array(repeating:Float(0),count:n*d)
        for e in ids.indices {for f in 0..<d {scattered[Int(ids[e])*d+f]+=messages[e*d+f]}}
        if wanted("K10") { try close(r.run("k10_scatter",messages,ix:ids,p:p,count:n*d,grid:(n*d,1)),scattered,"K10 scatter duplicate destinations") }
        let rp:[UInt32]=[0,1,4,5,5],cols:[UInt32]=[1,0,0,2,1]
        for flag: UInt32 in [0,1] {
            p.flag=flag
            var ref=Array(repeating:Float(0),count:n*d)
            for row in 0..<n {for f in 0..<d {
                for e in Int(rp[row])..<Int(rp[row+1]) {ref[row*d+f]+=a[Int(cols[e])*d+f]}
                if flag==1 && rp[row+1]>rp[row] {ref[row*d+f]/=Float(rp[row+1]-rp[row])}
            }}
            if wanted("K11") { try close(r.run("k11_csr",a,ix:cols,rp:rp,p:p,count:n*d,grid:(n*d,1)),ref,"K11 CSR \(flag)") }
        }
        let scores=fixture(5),ref=(0..<n).flatMap {cpuSoftmax(Array(scores[Int(rp[$0])..<Int(rp[$0+1])]))}
        if wanted("K12") { try close(r.run("k12_segment_softmax",scores,rp:rp,p:p,count:5,grid:(n,1)),ref,"K12 segmented softmax") }
    }
    do {
        let batch=3,h=7,a=fixture(batch*4*h),old=fixture(batch*h,2)
        var p=Params();p.n=UInt32(batch);p.d=UInt32(h)
        var ref=Array(repeating:Float(0),count:batch*2*h)
        for b in 0..<batch {for j in 0..<h {
            let off=b*4*h,cn=sigmoid(a[off+h+j])*old[b*h+j]+sigmoid(a[off+j])*tanh(a[off+2*h+j])
            ref[b*2*h+j]=sigmoid(a[off+3*h+j])*tanh(cn);ref[b*2*h+h+j]=cn
        }}
        if wanted("K13") { try close(r.run("k13_lstm",a,b:old,p:p,count:ref.count,grid:(batch*h,1)),ref,"K13 LSTM gates") }
    }
    for (n,d) in [(17,7),(3,64)] {
        let q=fixture(n*d),k=fixture(n*d,3),v=fixture(n*d,5)
        var p=Params();p.n=UInt32(n);p.d=UInt32(d)
        for flag: UInt32 in [0,1] {
            p.flag=flag
            var ref=Array(repeating:Float(0),count:n*d)
            for row in 0..<n {
                var scores=Array(repeating:-Float.infinity,count:n)
                for key in 0..<n where flag==0 || key<=row {
                    var sum:Float=0;for f in 0..<d {sum+=q[row*d+f]*k[key*d+f]}
                    scores[key]=sum/sqrt(Float(d))
                }
                let prob=cpuSoftmax(scores)
                for f in 0..<d {for key in 0..<n {ref[row*d+f]+=prob[key]*v[key*d+f]}}
            }
            if wanted("K14") { try close(r.run("k14_attention",q,b:k,c:v,p:p,count:n*d,grid:(n,1)),ref,"K14 online attention N=\(n) D=\(d) causal=\(flag)") }
        }
    }
}

do {
    if CommandLine.arguments.count == 3 && CommandLine.arguments[1] == "--only" {
        let id = CommandLine.arguments[2]
        guard (1...14).map({String(format: "K%02d", $0)}).contains(id) else { throw Failure.message("Unknown question") }
        selectedQuestion = id
    } else if CommandLine.arguments.count != 1 {
        throw Failure.message("Usage: verify.swift [--only K01]")
    }
    let script=URL(fileURLWithPath:CommandLine.arguments[0]).standardizedFileURL
    let source=try String(contentsOf:script.deletingLastPathComponent().appendingPathComponent("kernels.metal"),encoding:.utf8)
    let runner=try Runner(source:source)
    try verify(runner)
    print("PASS \(selectedQuestion ?? "K01–K14") Metal correctness. No performance conclusions.")
} catch {
    fputs("FAIL \(error)\n",stderr);exit(1)
}
