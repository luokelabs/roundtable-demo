// Core AI plumbing for the probe, after the Forge Swift bridge (anemll-forge/coreai/swift_bridge/CoreAIBridge.swift):
// IOSurface-backed fp16 buffers in the model's preferred layout, name -> buffer bindings, sequential runs.
import CoreAI
import Foundation
import IOSurface

struct ProbeError: Error, CustomStringConvertible {
    let description: String
    init(_ s: String) { description = s }
}

/// fp16 tensor in an IOSurface laid out like the tensor (width = last dimension, row stride = strides[rank-2]).
final class Buf {
    let surface: IOSurface
    let shape: [Int]
    let strides: [Int]
    let p: UnsafeMutablePointer<Float16>
    init(shape: [Int], strides: [Int]) throws {
        let es = 2, width = shape.last!
        let rowStride = shape.count >= 2 ? strides[shape.count - 2] : width
        let span = zip(shape, strides).map { ($0 - 1) * $1 }.reduce(0, +) + 1
        let rowBytes = rowStride * es
        let height = max(1, shape.dropLast().reduce(1, *), (span * es + rowBytes - 1) / rowBytes)
        let alloc = max(rowBytes * height, span * es, 16)
        let props: [IOSurfacePropertyKey: Any] = [.width: width, .height: height, .bytesPerElement: es,
                                                  .bytesPerRow: rowBytes, .allocSize: alloc, .pixelFormat: 0]
        guard let s = IOSurface(properties: props) else { throw ProbeError("IOSurface \(shape) failed") }
        s.lock(options: [], seed: nil); memset(s.baseAddress, 0, s.allocationSize); s.unlock(options: [], seed: nil)
        surface = s; self.shape = shape; self.strides = strides
        p = s.baseAddress.assumingMemoryBound(to: Float16.self)
    }
    var count: Int { surface.allocationSize / 2 }
}

final class Fn {
    let fn: InferenceFunction
    let name: String
    var specs: [String: (shape: [Int], strides: [Int])] = [:]
    init(_ model: AIModel, _ name: String) throws {
        guard let f = try model.loadFunction(named: name) else { throw ProbeError("no function \(name)") }
        fn = f; self.name = name
        let d = f.descriptor
        for n in d.inputNames { if case .ndArray(let a)? = d.inputDescriptor(of: n) { specs[n] = (a.shape, a.preferredStrides) } }
        for n in d.outputNames { if case .ndArray(let a)? = d.outputDescriptor(of: n) { specs[n] = (a.shape, a.preferredStrides) } }
    }
    func buf(_ n: String) throws -> Buf {
        guard let s = specs[n] else { throw ProbeError("\(name): no tensor \(n)") }
        return try Buf(shape: s.shape, strides: s.strides)
    }
    var inputNames: [String] { fn.descriptor.inputNames }
}

final class FnBinding {
    let f: Fn
    let inNames: [String], ins: [Buf], outNames: [String], outs: [Buf]
    init(_ f: Fn, _ i: [String: Buf], _ o: [String: Buf]) throws {
        for n in f.inputNames where i[n] == nil { throw ProbeError("\(f.name): input \(n) not bound") }
        self.f = f
        inNames = Array(i.keys); ins = inNames.map { i[$0]! }; outNames = Array(o.keys); outs = outNames.map { o[$0]! }
    }
    func run() async throws {
        var inputs = InferenceFunction.Inputs()
        for i in 0..<ins.count {
            let b = ins[i], s = b.surface
            inputs.insert(_overrideLifetime(NDArray.RawView(ioSurface: s, scalarType: .float16, shape: b.shape,
                                                            strides: b.strides), borrowing: self), for: inNames[i])
        }
        let states = InferenceFunction.MutableViews()
        var views = InferenceFunction.MutableViews()
        for i in 0..<outs.count {
            let b = outs[i], s = b.surface
            views.insert(_overrideLifetime(NDArray.MutableRawView(ioSurface: s, scalarType: .float16, shape: b.shape,
                                                                  strides: b.strides), borrowing: self), for: outNames[i])
        }
        _ = try await f.fn.run(inputs: inputs, states: states, outputViews: views)
    }
}

@inline(__always) func nowMs() -> Double { Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e6 }

func loadModel(_ url: URL, gpu: Bool) async throws -> AIModel {
    // Before the very first load. The compile cache is keyed on this and the system reads it only once: when the first model loaded
    // without it, everything was compiled without it, and the next launch aborted ("Unable to use cached specializations").
    setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2", 1)
    return try await AIModel(contentsOf: url, options: SpecializationOptions(preferredComputeUnitKind: gpu ? .gpu : .neuralEngine))
}
