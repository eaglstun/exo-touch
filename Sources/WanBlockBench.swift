import Foundation
import MLX

/// How fast this device runs ComfyUI's Wan 2.1 1.3B DiT block (comfy/ldm/wan/model.py,
/// WanAttentionBlock) at the shapes ComfyUI generates: no KV cache, every token attends over every
/// token. For a token split with the Mac, this device runs `share` of the queries against all the
/// keys; the Mac's keys and values stand in as random arrays. BF16, compiled, median of 10.
/// ComfyUI's scripts/time_wan_blocks.py times the Mac on the same shapes.
///
/// Then a sustained run: 30-block forwards at the split share for SPIKE_SUSTAIN seconds (default
/// 120), logging the mean block time every 10 s, to see where throttling settles.
///
///     SPIKE_MODE=wanblock, or mac/run_wan_block.sh
enum WanBlockBench {
    static let dim = 1536, heads = 12, headDim = 128, ffn = 8960, textTokens = 512, blocks = 30
    static let share = 0.45  // this device's share; the Mac keeps 55%, IPadAssist's default

    /// ComfyUI's sizes (WxHxF) and their tokens: (F-1)/4+1 latent frames x H/16 x W/16
    static let sizes: [(name: String, tokens: Int)] = [
        ("832x480x81", 21 * 30 * 52), ("832x480x33", 9 * 30 * 52),
        ("640x352x81", 21 * 22 * 40), ("416x240x81", 21 * 15 * 26),
    ]

    static func run(sustainSeconds: Double, log: @escaping (String) -> Void) {
        log("device: \(Device.defaultDevice())  ComfyUI Wan 2.1 1.3B block, bf16, compiled; median of 10")
        log(String(format: "%-11@ %7@ %10@ %10@ %10@", "W x H x F", "tokens", "all ms", "45% ms", "forward s"))
        for size in sizes {
            let all = time(block(tokens: size.tokens, queries: size.tokens))
            let part = time(block(tokens: size.tokens, queries: Int(Double(size.tokens) * share)))
            log(String(format: "%-11@ %7d %10.1f %10.1f %10.2f", size.name, size.tokens, all, part,
                       all * Double(blocks) / 1000))
            Thread.sleep(forTimeInterval: 20)  // cool down a little between sizes
        }

        let size = sizes[0]
        log("sustained: \(size.name), \(Int(share * 100))% of the queries, 30-block forwards for \(Int(sustainSeconds)) s")
        let (fn, inputs) = block(tokens: size.tokens, queries: Int(Double(size.tokens) * share))
        let start = DispatchTime.now().uptimeNanoseconds
        func elapsed() -> Double { Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9 }
        var windowStart = elapsed(), windowBlocks = 0
        while elapsed() < sustainSeconds {
            for _ in 0 ..< blocks { eval(fn(inputs)) }
            windowBlocks += blocks
            if elapsed() - windowStart >= 10 {
                log(String(format: "  t=%5.0f s  %7.1f ms/block  thermal %@", elapsed(),
                           (elapsed() - windowStart) * 1000 / Double(windowBlocks),
                           String(describing: ProcessInfo.processInfo.thermalState.rawValue)))
                windowStart = elapsed(); windowBlocks = 0
            }
        }
        log("DONE")
    }

    /// One compiled block for `queries` of this device's tokens attending over `tokens` keys
    private static func block(tokens: Int, queries q: Int) -> (([MLXArray]) -> [MLXArray], [MLXArray]) {
        func weight(_ rows: Int, _ cols: Int) -> MLXArray { (MLXRandom.normal([rows, cols]) * 0.02).asType(.bfloat16) }
        func ones(_ n: Int) -> MLXArray { MLXArray.ones([n]).asType(.bfloat16) }
        let wqkv = weight(dim, 3 * dim), wo = weight(dim, dim)
        let wq2 = weight(dim, dim), wkv2 = weight(dim, 2 * dim), wo2 = weight(dim, dim)
        let wup = weight(dim, ffn), wdown = weight(ffn, dim)
        let normQ = ones(dim), normK = ones(dim), norm3 = ones(dim)
        let e = (MLXRandom.normal([6, 1, dim]) * 0.1).asType(.bfloat16)
        let context = MLXRandom.normal([textTokens, dim]).asType(.bfloat16)
        let x = MLXRandom.normal([q, dim]).asType(.bfloat16)
        let remoteK = MLXRandom.normal([1, heads, tokens - q, headDim]).asType(.bfloat16)
        let remoteV = MLXRandom.normal([1, heads, tokens - q, headDim]).asType(.bfloat16)
        let angles = MLXRandom.uniform(0 ..< 6.28, [q, 1, headDim / 2])
        let cosT = cos(angles).asType(.bfloat16), sinT = sin(angles).asType(.bfloat16)
        let inputs = [x, remoteK, remoteV, cosT, sinT]
        eval(wqkv, wo, wq2, wkv2, wo2, wup, wdown, normQ, normK, norm3, e, context)
        eval(inputs)
        let scale = 1 / Float(headDim).squareRoot()

        func rope(_ t: MLXArray, _ c: MLXArray, _ s: MLXArray) -> MLXArray {  // [L, heads, headDim]
            let pairs = t.reshaped([q, heads, headDim / 2, 2])
            let a = pairs[0..., 0..., 0..., 0], b = pairs[0..., 0..., 0..., 1]
            return stacked([a * c - b * s, a * s + b * c], axis: -1).reshaped([q, heads, headDim])
        }
        func heads4(_ t: MLXArray, _ n: Int) -> MLXArray { t.reshaped([1, n, heads, headDim]).transposed(0, 2, 1, 3) }
        func merge(_ t: MLXArray) -> MLXArray { t.transposed(0, 2, 1, 3).reshaped([q, dim]) }

        let fn: ([MLXArray]) -> [MLXArray] = { a in
            var x = a[0]
            // self-attention: own q/k/v, RoPE, attend over own + remote keys
            let qkv = split(matmul(MLXFast.layerNorm(x, eps: 1e-6) * (1 + e[1]) + e[0], wqkv), parts: 3, axis: -1)
            let sq = rope(MLXFast.rmsNorm(qkv[0], weight: normQ, eps: 1e-6).reshaped([q, heads, headDim]), a[3], a[4])
            let sk = rope(MLXFast.rmsNorm(qkv[1], weight: normK, eps: 1e-6).reshaped([q, heads, headDim]), a[3], a[4])
            let attended = MLXFast.scaledDotProductAttention(
                queries: sq.reshaped([1, q, heads, headDim]).transposed(0, 2, 1, 3),
                keys: concatenated([sk.reshaped([1, q, heads, headDim]).transposed(0, 2, 1, 3), a[1]], axis: 2),
                values: concatenated([heads4(qkv[2], q), a[2]], axis: 2),
                scale: scale, mask: nil)
            x = x + matmul(merge(attended), wo) * e[2]
            // cross-attention over the text (norm3 on: cross_attn_norm for Wan 2.1 t2v)
            let cq = MLXFast.rmsNorm(matmul(MLXFast.layerNorm(x, weight: norm3, bias: nil, eps: 1e-6), wq2), weight: normQ, eps: 1e-6)
            let ckv = split(matmul(context, wkv2), parts: 2, axis: -1)
            let crossed = MLXFast.scaledDotProductAttention(
                queries: heads4(cq, q), keys: heads4(MLXFast.rmsNorm(ckv[0], weight: normK, eps: 1e-6), textTokens),
                values: heads4(ckv[1], textTokens), scale: scale, mask: nil)
            x = x + matmul(merge(crossed), wo2)
            // ffn, gelu tanh
            let up = matmul(MLXFast.layerNorm(x, eps: 1e-6) * (1 + e[4]) + e[3], wup)
            let gelu = 0.5 * up * (1 + tanh(0.7978845608028654 * (up + 0.044715 * up * up * up)))
            return [x + matmul(gelu, wdown) * e[5]]
        }
        return (compile(fn), inputs)
    }

    private static func time(_ b: (([MLXArray]) -> [MLXArray], [MLXArray])) -> Double {
        for _ in 0 ..< 3 { eval(b.0(b.1)) }
        var samples: [Double] = []
        for _ in 0 ..< 10 {
            let start = DispatchTime.now().uptimeNanoseconds
            eval(b.0(b.1))
            samples.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
        }
        return samples.sorted()[samples.count / 2]
    }
}
