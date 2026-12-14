// Where Core ML actually puts a model's operations (the compute-units setting is only a permission).
import CoreML
import Foundation

public func placement(_ url: URL, _ units: MLComputeUnits) async -> String {
    let cfg = MLModelConfiguration(); cfg.computeUnits = units
    guard let plan = try? await MLComputePlan.load(contentsOf: url, configuration: cfg),
          case .program(let program) = plan.modelStructure else { return "unknown" }
    var n = ["ANE": 0, "GPU": 0, "CPU": 0], cost = ["ANE": 0.0, "GPU": 0.0, "CPU": 0.0], cpuOps: [String: Int] = [:]
    func walk(_ b: MLModelStructure.Program.Block) {
        for op in b.operations {
            if let u = plan.deviceUsage(for: op) {
                let k: String
                switch u.preferred { case .neuralEngine: k = "ANE"; case .gpu: k = "GPU"; default: k = "CPU"; cpuOps[op.operatorName, default: 0] += 1 }
                n[k]! += 1; cost[k]! += plan.estimatedCost(of: op)?.weight ?? 0
            }
            op.blocks.forEach(walk)
        }
    }
    for f in program.functions.values { walk(f.block) }
    return "ANE \(n["ANE"]!) ops (\(Int((cost["ANE"]! * 100).rounded()))% cost), GPU \(n["GPU"]!), CPU \(n["CPU"]!) \(cpuOps)"
}
