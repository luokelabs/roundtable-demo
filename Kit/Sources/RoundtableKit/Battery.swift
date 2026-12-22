// Copied from ios-asr-tidy/Sources/Battery.swift.
// Whole-device power from the battery gauge: IOPMPowerSource InstantAmperage x Voltage, sampled every 0.5 s on a
// background thread. Only meaningful on battery (not charging). IOKit is loaded at run time; if the sandbox hides the
// registry the sampler reports nil and the probe falls back to the 1%-step UIDevice battery level.
import Foundation
#if os(iOS)
import UIKit
#endif

private typealias MatchFn = @convention(c) (UnsafePointer<CChar>) -> Unmanaged<CFMutableDictionary>?
private typealias GetSvcFn = @convention(c) (UInt32, CFDictionary) -> UInt32
private typealias PropsFn = @convention(c) (UInt32, UnsafeMutablePointer<Unmanaged<CFMutableDictionary>?>, CFAllocator?, UInt32) -> Int32
private typealias ReleaseFn = @convention(c) (UInt32) -> Int32

final class Battery: @unchecked Sendable {
    static let shared = Battery()
    private let lock = NSLock()
    private var samples: [(t: Double, w: Double)] = []
    private var thread: Thread?
    private var match: MatchFn?, getSvc: GetSvcFn?, props: PropsFn?, rel: ReleaseFn?
    private(set) var note = ""

    private init() {
        guard let h = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_NOW) else { note = "no IOKit"; return }
        if let p = dlsym(h, "IOServiceMatching") { match = unsafeBitCast(p, to: MatchFn.self) }
        if let p = dlsym(h, "IOServiceGetMatchingService") { getSvc = unsafeBitCast(p, to: GetSvcFn.self) }
        if let p = dlsym(h, "IORegistryEntryCreateCFProperties") { props = unsafeBitCast(p, to: PropsFn.self) }
        if let p = dlsym(h, "IOObjectRelease") { rel = unsafeBitCast(p, to: ReleaseFn.self) }
    }

    /// Raw gauge properties (nil if hidden).
    func read() -> [String: Any]? {
        guard let match, let getSvc, let props, let rel, let m = match("IOPMPowerSource") else { return nil }
        let svc = getSvc(0, m.takeUnretainedValue())   // the call consumes the matching dictionary; guard svc != 0 else { return nil }
        defer { _ = rel(svc) }
        var out: Unmanaged<CFMutableDictionary>?
        guard props(svc, &out, kCFAllocatorDefault, 0) == 0, let d = out?.takeRetainedValue() as? [String: Any] else { return nil }
        return d
    }

    /// Discharge power in W (positive when draining), or nil.
    func watts() -> Double? {
        guard let d = read() else { return nil }
        let a = (d["InstantAmperage"] as? Int) ?? (d["Amperage"] as? Int)
        guard let a, let v = d["Voltage"] as? Int else { return nil }
        return -Double(a) * Double(v) / 1e6
    }

    func info() -> [String: Any] {
        var r: [String: Any] = ["note": note]
        if let d = read() {
            for k in ["InstantAmperage", "Amperage", "Voltage", "IsCharging", "ExternalConnected", "CurrentCapacity", "MaxCapacity",
                      "AppleRawCurrentCapacity", "AppleRawMaxCapacity", "NominalChargeCapacity", "DesignCapacity", "Temperature"] {
                if let v = d[k] { r[k] = "\(v)" }
            }
        } else { r["gauge"] = "unavailable" }
        #if os(iOS)
        let dev = UIDevice.current
        if Thread.isMainThread { dev.isBatteryMonitoringEnabled = true } else { DispatchQueue.main.sync { dev.isBatteryMonitoringEnabled = true } }
        r["ui_level"] = dev.batteryLevel; r["ui_state"] = dev.batteryState.rawValue
        #endif
        return r
    }

    func start() {
        guard thread == nil else { return }
        let t = Thread { [unowned self] in
            while true {
                if let w = self.watts() { self.lock.lock(); self.samples.append((nowMs(), w)); self.lock.unlock() }
                Thread.sleep(forTimeInterval: 0.5)
            }
        }
        t.qualityOfService = .utility; t.start(); thread = t
    }

    /// Mean / p50 / max power and sample count for samples taken in [t0, t1] (ms, nowMs clock).
    func stats(_ t0: Double, _ t1: Double) -> [String: Any] {
        lock.lock(); let w = samples.filter { $0.t >= t0 && $0.t <= t1 }.map { $0.w }; lock.unlock()
        guard !w.isEmpty else { return ["power_n": 0] }
        let s = w.sorted()
        return ["power_n": w.count, "power_w_mean": br1(w.reduce(0, +) / Double(w.count) * 100) / 100,
                "power_w_p50": br1(s[s.count / 2] * 100) / 100, "power_w_max": br1(s.last! * 100) / 100,
                "energy_j": br1(w.reduce(0, +) / Double(w.count) * (t1 - t0) / 1000)]
    }
}

private func br1(_ x: Double) -> Double { (x * 10).rounded() / 10 }

/// This process's CPU time and kernel-attributed energy (TASK_POWER_INFO_V2; ANE work is mostly not charged here).
struct TaskRes {
    var t = 0.0, cpuMs = 0.0, energyMJ = 0.0
    static func now() -> TaskRes {
        var r = TaskRes(); r.t = nowMs()
        var u = rusage(); getrusage(RUSAGE_SELF, &u)
        r.cpuMs = Double(u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1000 + Double(u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1000
        var pi = task_power_info_v2_data_t()
        var n = mach_msg_type_number_t(MemoryLayout<task_power_info_v2_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &pi) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_POWER_INFO_V2), $0, &n) } }
        if kr == KERN_SUCCESS { r.energyMJ = Double(pi.task_energy) / 1e6 }
        return r
    }
    func since(_ a: TaskRes) -> String {
        let w = max(t - a.t, 1)
        return String(format: "task_energy=%.0fmJ task_power=%.2fW cpu_cores=%.2f", energyMJ - a.energyMJ, (energyMJ - a.energyMJ) / w, (cpuMs - a.cpuMs) / w)
    }
}
