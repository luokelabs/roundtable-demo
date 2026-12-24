// The Nemotron 3 diarization network on Core AI (ANE). FluidAudio supplies the streaming settings and the speaker
// memory. As in FluidAudio's split graph, stacking and projecting the mel frames, packing the inputs and building the
// masks happen here; the network is the transformer and its output head (made by tools/export_diarizer.py).
import Accelerate
import FluidAudio
import Foundation

final class DiarizerModel {
    let config = Nemotron3Config.fast32
    let silenceEmbedding: [Float]
    private let projection: [Float]   // [1024, 512]
    private let packed, bias, mask, coarse, fine: Buf
    private let call: FnBinding
    private let width = 512, stacked = 1024

    /// `directory` holds nemotron3_fast32_int8.aimodel, learnable_sil_emb.bin and pre_encode_proj_t.bin.
    init(directory: URL) async throws {
        func floats(_ name: String, _ n: Int) throws -> [Float] {
            let d = try Data(contentsOf: directory.appendingPathComponent(name))
            guard d.count == n * 4 else { throw RoundtableError("\(name) has the wrong size") }
            return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        silenceEmbedding = try floats("learnable_sil_emb.bin", width)
        projection = try floats("pre_encode_proj_t.bin", stacked * width)
        let f = try Fn(try await loadModel(directory.appendingPathComponent("nemotron3_fast32_int8.aimodel"), gpu: false), "t\(config.packedFrames)")
        packed = try f.buf("packed"); bias = try f.buf("attn_bias"); mask = try f.buf("output_mask")
        coarse = try f.buf("speaker_preds"); fine = try f.buf("speaker_preds_10ms")
        call = try FnBinding(f, ["packed": packed, "attn_bias": bias, "output_mask": mask], ["speaker_preds": coarse, "speaker_preds_10ms": fine])
    }

    struct Output { let predictions, highResPredictions, chunkEmbeddings: [Float]; let chunkLength: Int }

    /// `chunk`: mel frames padded to `config.chunkMelFrames`, of which `chunkLength` are real.
    func run(chunk: [Float], chunkLength: Int, state: Nemotron3StreamingState) async throws -> Output {
        let frames = config.chunkEncFrames, heard = (chunkLength + 7) / 8, total = config.packedFrames
        var embeddings = [Float](repeating: 0, count: frames * width)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(frames), Int32(width), Int32(stacked),
                    1, chunk, Int32(stacked), projection, Int32(width), 0, &embeddings, Int32(width))
        var row = 0
        for (rows, n) in [(state.spkcache, state.spkcacheLength), (state.fifo, state.fifoLength), (embeddings, heard)] {
            write(rows, rows: n, at: row); row += n
        }
        write([Float](repeating: 0, count: (total - row) * width), rows: total - row, at: row)
        for t in 0..<total {
            bias.p[t] = t < row ? 0 : -30000
            mask.p[t * mask.strides[1]] = t < row ? 1 : 0
        }
        try await call.run()
        return Output(predictions: read(coarse), highResPredictions: read(fine), chunkEmbeddings: embeddings, chunkLength: heard)
    }

    private func write(_ x: [Float], rows: Int, at row: Int) {
        guard rows > 0 else { return }
        x.withUnsafeBufferPointer { s in
            var from = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: s.baseAddress!), height: UInt(rows), width: UInt(width), rowBytes: width * 4)
            var to = vImage_Buffer(data: packed.p + row * packed.strides[1], height: UInt(rows), width: UInt(width), rowBytes: packed.strides[1] * 2)
            vImageConvert_PlanarFtoPlanar16F(&from, &to, 0)
        }
    }

    private func read(_ b: Buf) -> [Float] {
        let rows = b.shape[1], stride = b.strides[1]
        return (0..<rows * speakerSlots).map { Float(b.p[$0 / speakerSlots * stride + $0 % speakerSlots]) }
    }
}
