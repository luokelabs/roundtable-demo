// App memory as iOS counts it against the per-app limit (phys_footprint, which includes ANE-wired model weights
// charged to the app), its peak since launch, and how much is left before the limit.
import Foundation
#if os(iOS)
import os
#endif

public func memoryLine() -> String {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    guard kr == KERN_SUCCESS else { return "unavailable" }
    func mb(_ x: some BinaryInteger) -> Int { Int(x) / 1_048_576 }
    var s = "footprint \(mb(info.phys_footprint)) MB, peak \(mb(info.ledger_phys_footprint_peak)) MB, resident \(mb(info.resident_size)) MB"
    #if os(iOS)
    s += ", left before limit \(mb(os_proc_available_memory())) MB"
    #endif
    return s
}
