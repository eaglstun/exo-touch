import Foundation
import MLX

/// MLX's fused attention at head_dim 256 on a GPU with neural accelerators (NAX, the M5). With
/// 1024 queries or more and a causal or array mask, MLX picks `attention_nax_dsplit`, which on
/// MLX v0.32.4 (mlx-swift 0.33.0) fails to JIT-compile ("Unable to build metal library from
/// source"); below 1024 it runs its unfused fallback. MLX v0.32.5 (mlx-swift 0.33.1) fixes it
/// (MLX #4903): every case passes there, at bf16 rounding (relative L2 1.64e-3). Each case runs the fused call and compares
/// it with a float32 reference computed op by op. The shapes are Qwen3.5-2B's prefill (8 query
/// heads, 2 key/value heads, bf16). LlamaShard.attend works around the failure on v0.32.4.
///
///     SPIKE_MODE=naxcheck [NAX_CASE=<n>]   mac/run_nax_check.sh
///
/// withError turns the compile failure into a thrown error, so every case runs. Each case's
/// line still goes to stdout before it runs, in case a failure kills the app anyway.
/// NAX_CASE runs one case only.
enum NAXCheck {
    struct Case {
        let queries: Int
        let mask: String  // "causal" or "array"
        let dtype: DType
        /// What MLX v0.32.4 (mlx-swift 0.33.0) runs for it on an M5. From v0.32.5 (mlx-swift
        /// 0.33.1), 512 to 1023 causal queries run fused too (MLX #4893)
        let path: String
    }

    static let cases = [
        Case(queries: 512, mask: "causal", dtype: .bfloat16, path: "unfused fallback (control)"),
        Case(queries: 1023, mask: "causal", dtype: .bfloat16, path: "unfused fallback (control)"),
        Case(queries: 1024, mask: "causal", dtype: .bfloat16, path: "attention_nax_dsplit"),
        Case(queries: 2048, mask: "causal", dtype: .bfloat16, path: "attention_nax_dsplit"),
        Case(queries: 1024, mask: "array", dtype: .bfloat16, path: "attention_nax_dsplit"),
        Case(queries: 1024, mask: "causal", dtype: .float16, path: "attention_nax_dsplit"),
    ]

    static let queryHeads = 8, keyValueHeads = 2, headDim = 256

    static func run(only: Int?, log: @escaping (String) -> Void) {
        func say(_ line: String) {
            // Straight to stdout and flushed: the in-app log is async and dies with the process
            print("[naxcheck] \(line)")
            fflush(stdout)
            log(line)
        }
        say("head_dim \(headDim), \(queryHeads) query heads, \(keyValueHeads) key/value heads")
        for (index, testCase) in cases.enumerated() where only == nil || only == index {
            say("case \(index): \(testCase.queries) queries, \(testCase.mask) mask, \(testCase.dtype) (\(testCase.path)) ...")
            say("    " + check(testCase))
        }
        say("done")
    }

    static func check(_ testCase: Case) -> String {
        let length = testCase.queries
        let scale = 1 / Float(headDim).squareRoot()
        let queries = MLXRandom.normal([1, queryHeads, length, headDim]).asType(testCase.dtype)
        let keys = MLXRandom.normal([1, keyValueHeads, length, headDim]).asType(testCase.dtype)
        let values = MLXRandom.normal([1, keyValueHeads, length, headDim]).asType(testCase.dtype)
        let causal = MLXArray(Int32(0) ..< Int32(length)).expandedDimensions(axis: 1)
            .>= MLXArray(Int32(0) ..< Int32(length)).expandedDimensions(axis: 0)
        eval(queries, keys, values, causal)

        let mask: MLXFast.ScaledDotProductAttentionMaskMode =
            testCase.mask == "causal" ? .causal : .array(causal)
        let start = Date()
        let fused: MLXArray
        do {
            fused = try withError {
                let out = MLXFast.scaledDotProductAttention(
                    queries: queries, keys: keys, values: values, scale: scale, mask: mask)
                eval(out)
                return out
            }
        } catch {
            return "FAILED: \(error)"
        }
        let milliseconds = Date().timeIntervalSince(start) * 1000

        let reference = referenceAttention(queries, keys, values, scale: scale, mask: causal)
        let difference = fused.asType(.float32) - reference
        let relative = (sqrt(sum(difference * difference)) / sqrt(sum(reference * reference)))
            .item(Float.self)
        let nans = isNaN(fused.asType(.float32)).sum().item(Int.self)
        return String(format: "ok: relative L2 %.2e vs float32, NaN %d, %.1f ms (first call, JIT included)",
                      relative, nans, milliseconds)
    }

    /// Attention op by op in float32, the key/value heads repeated for each group of query heads
    static func referenceAttention(
        _ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray, scale: Float, mask: MLXArray
    ) -> MLXArray {
        let repeats = queryHeads / keyValueHeads
        let q = queries.asType(.float32) * scale
        let k = MLX.repeated(keys.asType(.float32), count: repeats, axis: 1)
        let v = MLX.repeated(values.asType(.float32), count: repeats, axis: 1)
        var scores = matmul(q, k.swappedAxes(-1, -2))
        scores = which(mask, scores, MLXArray(-Float.infinity))
        return matmul(softmax(scores, axis: -1), v)
    }
}
