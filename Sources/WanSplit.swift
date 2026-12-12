import Foundation
import MLX

/// This iPad's share of ComfyUI's Wan 2.1 DiT, in step with the Mac (comfyui/ in this repo, the "Wan iPad
/// Split" node). Every forward's tokens are split: the Mac keeps [0, start), this device runs the rest through
/// all the blocks. In each block both sides compute their tokens' RoPE'd keys and values, swap them, and
/// attend over all of them; the rest of a block is per token. No cache: ComfyUI's Wan attends over the whole
/// sequence, so each forward brings everything it needs.
///
/// The block is ComfyUI's WanAttentionBlock (comfy/ldm/wan/model.py) with the t2v cross-attention, computed
/// in the dtype the weights arrive in (ComfyUI sends its compute dtype).
///
/// Frames as SplitStage's.
///   Mac -> iPad: setup, layer x N, pass (value, time_e0, context, rope), kv x N, ..., bye
///   iPad -> Mac: ready, kv x N, result, error
enum WanSplit {
    static let defaultPort: UInt16 = 5571

    final class Session {
        let connection: Int32
        let log: @Sendable (String) -> Void
        let inbox = SplitStage.Inbox()
        let sender = DispatchQueue(label: "wan-split-sender")

        var heads = 0
        var eps: Float = 1e-6, attnEps: Float = 1e-6, crossEps: Float = 1e-6, norm3Eps: Float = 1e-6
        var weights: [[String: MLXArray]] = []
        var passes = 0

        init(connection: Int32, log: @escaping @Sendable (String) -> Void) {
            self.connection = connection
            self.log = log
        }

        func send(_ frame: SplitStage.Frame) {
            let connection = connection
            sender.async {
                try? RemoteStageServer.writeAll(connection, frame.header)
                for bytes in frame.bytes { try? RemoteStageServer.writeAll(connection, bytes) }
                withExtendedLifetime(frame.arrays) {}
            }
        }

        func run() throws {
            let inbox = inbox, connection = connection
            Thread {
                while true {
                    do { inbox.push(try SplitStage.read(connection)) } catch { inbox.push(nil); return }
                }
            }.start()
            do {
                while true {
                    let message = try inbox.pop()
                    switch message.op {
                    case "bye": return
                    case "setup": try setup(message)
                    case "pass": try pass(message)
                    default: throw SplitStage.Failure(description: "unexpected \(message.op)")
                    }
                }
            } catch let error as SplitStage.Failure {
                send(SplitStage.encode(op: "error", meta: ["message": error.description], arrays: []))
                throw error
            }
        }

        func setup(_ message: SplitStage.Message) throws {
            let meta = message.meta
            heads = meta["heads"] as! Int
            eps = Float(meta["eps"] as! Double)
            attnEps = Float(meta["attn_eps"] as! Double)
            crossEps = Float(meta["cross_eps"] as! Double)
            norm3Eps = Float(meta["norm3_eps"] as! Double)
            let layers = meta["layers"] as! Int
            // SplitStage's reason: past the GPU's working set Metal pages resources and passes slow down
            let cacheLimit = Int(ProcessInfo.processInfo.environment["SPIKE_CACHE_LIMIT_MB"] ?? "") ?? 256
            Memory.cacheLimit = cacheLimit * 1_000_000
            weights = []
            let started = Date()
            for _ in 0 ..< layers {
                let layer = try inbox.pop()
                guard layer.op == "layer" else { throw SplitStage.Failure(description: "expected layer, got \(layer.op)") }
                var w = layer.arrays
                // One matmul for q, k and v, one for the text's k and v
                w["qkv_w"] = concatenated([w["q_w"]!, w["k_w"]!, w["v_w"]!], axis: 0)
                w["qkv_b"] = concatenated([w["q_b"]!, w["k_b"]!, w["v_b"]!], axis: 0)
                w["ckv_w"] = concatenated([w["ck_w"]!, w["cv_w"]!], axis: 0)
                w["ckv_b"] = concatenated([w["ck_b"]!, w["cv_b"]!], axis: 0)
                for name in ["q_w", "k_w", "v_w", "q_b", "k_b", "v_b", "ck_w", "cv_w", "ck_b", "cv_b"] { w[name] = nil }
                eval(Array(w.values))
                weights.append(w)
            }
            let dim = weights[0]["o_w"]!.dim(0), dtype = weights[0]["o_w"]!.dtype
            compileBlocks(dim: dim)
            let weightBytes = weights.reduce(0) { $0 + $1.values.reduce(0) { $0 + $1.nbytes } }
            log(String(format: "setup: %d layers, %d heads, %@, %.2f GB in %.1f s; footprint %.1f GB", layers, heads,
                       SplitStage.dtypeName(dtype), Double(weightBytes) / 1e9, Date().timeIntervalSince(started),
                       Double(RemoteStageServer.footprint()) / 1e9))
            let heads = heads
            Stats.update {
                $0.modelName = "Wan 2.1 DiT (ComfyUI)"
                $0.modelDetail = "\(SplitStage.dtypeName(dtype)) · \(heads) heads × \(dim / heads)"
                $0.layersLoaded = layers
                $0.layersExpected = layers
                $0.weightBytes = weightBytes
                $0.cacheBytes = 0
                $0.cacheRows = 0
                $0.passes = 0
            }
            send(SplitStage.encode(op: "ready", meta: ["footprint": RemoteStageServer.footprint()], arrays: []))
        }

        // MARK: the block

        var pre: (([MLXArray]) -> [MLXArray])!
        var textKV: (([MLXArray]) -> [MLXArray])!
        var attend: (([MLXArray]) -> [MLXArray])!
        var post: (([MLXArray]) -> [MLXArray])!
        var quantize: (([MLXArray]) -> [MLXArray])!
        var dequantize: (([MLXArray]) -> [MLXArray])!

        func compileBlocks(dim: Int) {
            let heads = heads, d = dim / heads, eps = eps, attnEps = attnEps
            let crossEps = crossEps, norm3Eps = norm3Eps, scale = 1 / Float(d).squareRoot()
            func linear(_ x: MLXArray, _ weight: MLXArray, _ bias: MLXArray) -> MLXArray { addMM(bias, x, weight.T) }
            func split4(_ x: MLXArray) -> MLXArray { x.reshaped([x.dim(0), x.dim(1), heads, d]) }
            // apply_rope1: each pair of a head's channels times its 2x2 rotation, in float32
            func rope(_ x: MLXArray, _ table: MLXArray) -> MLXArray {
                let pairs = x.asType(.float32).reshaped(x.shape.dropLast() + [d / 2, 1, 2])
                return (table[.ellipsis, 0] * pairs[.ellipsis, 0] + table[.ellipsis, 1] * pairs[.ellipsis, 1])
                    .reshaped(x.shape).asType(x.dtype)
            }
            func attention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
                MLXFast.scaledDotProductAttention(
                    queries: q.transposed(0, 2, 1, 3), keys: k.transposed(0, 2, 1, 3), values: v.transposed(0, 2, 1, 3),
                    scale: scale, mask: nil
                ).transposed(0, 2, 1, 3)
            }
            // the block's modulation plus the forward's time embedding: 6 x [B, 1 or tokens, dim]
            func modulation(_ m: MLXArray, _ timeE0: MLXArray) -> [MLXArray] {
                split(m.expandedDimensions(axis: 0) + timeE0, parts: 6, axis: 2).map { $0.squeezed(axis: 2) }
            }
            // [value, modulation, time_e0, qkv_w, qkv_b, norm_q, norm_k, rope] -> [query, key, value], RoPE'd
            pre = compile { a in
                let e = modulation(a[1], a[2])
                let hidden = MLXFast.layerNorm(a[0], eps: eps) * (1 + e[1]) + e[0]
                let qkv = split(linear(hidden, a[3], a[4]), parts: 3, axis: -1)
                return [rope(split4(MLXFast.rmsNorm(qkv[0], weight: a[5], eps: attnEps)), a[7]),
                        rope(split4(MLXFast.rmsNorm(qkv[1], weight: a[6], eps: attnEps)), a[7]),
                        split4(qkv[2])]
            }
            // [context, ckv_w, ckv_b, cross_norm_k] -> [text key, text value]
            textKV = compile { a in
                let kv = split(linear(a[0], a[1], a[2]), parts: 2, axis: -1)
                return [split4(MLXFast.rmsNorm(kv[0], weight: a[3], eps: crossEps)), split4(kv[1])]
            }
            attend = compile { a in [attention(a[0], a[1], a[2])] }
            // 8-bit K/V for the wire (SplitStage's): each token and head as int8 with one FP32 scale (absmax / 127).
            // [key, value] -> [k int8, k scale, v int8, v scale]
            quantize = compile { a in
                a.flatMap { x -> [MLXArray] in
                    let xf = x.asType(.float32)
                    let scale = maximum(abs(xf).max(axis: -1, keepDims: true), MLXArray(Float(1e-12))) / 127
                    return [round(xf / scale).asType(.int8), scale]
                }
            }
            // [int8, scale, like] -> [like's dtype]
            dequantize = compile { a in [(a[0].asType(.float32) * a[1]).asType(a[2].dtype)] }
            // [value, modulation, time_e0, attended, o_w, o_b, norm3_w, norm3_b, cq_w, cq_b, cross_norm_q,
            //  text_k, text_v, co_w, co_b, up_w, up_b, down_w, down_b] -> [value]
            post = compile { a in
                let e = modulation(a[1], a[2])
                let shape = a[0].shape
                var value = a[0] + linear(a[3].reshaped(shape), a[4], a[5]) * e[2]
                let q = MLXFast.rmsNorm(linear(MLXFast.layerNorm(value, weight: a[6], bias: a[7], eps: norm3Eps), a[8], a[9]),
                                        weight: a[10], eps: crossEps)
                value = value + linear(attention(split4(q), a[11], a[12]).reshaped(shape), a[13], a[14])
                let hidden = MLXFast.layerNorm(value, eps: eps) * (1 + e[4]) + e[3]
                let up = linear(hidden, a[15], a[16]).asType(.float32)
                let gelu = (0.5 * up * (1 + tanh(0.7978845608028654 * (up + 0.044715 * up * up * up)))).asType(value.dtype)
                return [value + linear(gelu, a[17], a[18]) * e[5]]
            }
        }

        func pass(_ message: SplitStage.Message) throws {
            let timeE0 = message.arrays["time_e0"]!, context = message.arrays["context"]!, table = message.arrays["rope"]!
            var value = message.arrays["value"]!
            let start = message.meta["start"] as! Int
            let kv8 = (message.meta["kv_bits"] as? Int ?? 16) == 8  // the Mac's choice: K/V cross the link as 8-bit
            let warmer = MLXRandom.normal([256, 256])  // an idle GPU clocks down; keep it busy while waiting
            let began = DispatchTime.now().uptimeNanoseconds
            var waited: UInt64 = 0
            for (i, w) in weights.enumerated() {
                let qkv = pre([value, w["modulation"]!, timeE0, w["qkv_w"]!, w["qkv_b"]!, w["norm_q"]!, w["norm_k"]!, table])
                let outgoing = kv8 ? quantize([qkv[1], qkv[2]]) : [qkv[1], qkv[2]]
                eval(qkv + outgoing)
                send(SplitStage.encode(op: "kv", layer: i, arrays: kv8
                    ? [("k", outgoing[0]), ("k_scale", outgoing[1]), ("v", outgoing[2]), ("v_scale", outgoing[3])]
                    : [("k", outgoing[0]), ("v", outgoing[1])]))
                let text = textKV([context, w["ckv_w"]!, w["ckv_b"]!, w["cross_norm_k"]!])
                asyncEval(text)  // runs while the Mac's keys and values are in flight
                let waitStart = DispatchTime.now().uptimeNanoseconds
                let theirs = try inbox.pop(idle: SplitStage.keepsWarm ? { eval(matmul(warmer, warmer)) } : nil)
                waited += DispatchTime.now().uptimeNanoseconds - waitStart
                guard theirs.op == "kv", theirs.layer == i else {
                    throw SplitStage.Failure(description: "expected kv \(i), got \(theirs.op) \(theirs.layer)")
                }
                var theirK = theirs.arrays["k"]!, theirV = theirs.arrays["v"]!
                if let kScale = theirs.arrays["k_scale"], let vScale = theirs.arrays["v_scale"] {
                    theirK = dequantize([theirK, kScale, qkv[1]])[0]
                    theirV = dequantize([theirV, vScale, qkv[2]])[0]
                }
                let attended = attend([qkv[0], concatenated([theirK, qkv[1]], axis: 1),
                                       concatenated([theirV, qkv[2]], axis: 1)])[0]
                value = post([value, w["modulation"]!, timeE0, attended, w["o_w"]!, w["o_b"]!, w["norm3_w"]!,
                              w["norm3_b"]!, w["cq_w"]!, w["cq_b"]!, w["cross_norm_q"]!, text[0], text[1], w["co_w"]!,
                              w["co_b"]!, w["up_w"]!, w["up_b"]!, w["down_w"]!, w["down_b"]!])[0]
                eval(value)
            }
            let ms = Double(DispatchTime.now().uptimeNanoseconds - began) / 1e6, waitMs = Double(waited) / 1e6
            let thermal = ["nominal", "fair", "serious", "critical"][ProcessInfo.processInfo.thermalState.rawValue]
            send(SplitStage.encode(op: "result", meta: ["ms": ms, "wait_ms": waitMs, "thermal": thermal],
                                   arrays: [("value", value)]))
            passes += 1
            let (count, share, total) = (passes, value.dim(1), start + value.dim(1))
            Stats.update {
                $0.passes = count
                $0.passMs = ms
                $0.waitMs = waitMs
                $0.shareTokens = share
                $0.chunkTokens = total
                $0.lastForwardAt = Date()
            }
            log(String(format: "pass %d: %d of %d tokens x batch %d, %.0f ms (waiting %.0f); thermal %@ (pressure %d), %@",
                       passes, share, total, value.dim(0), ms, waitMs, thermal, SplitStage.thermalPressure(),
                       SplitStage.power()))
        }
    }
}
