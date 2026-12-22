// Mac test for the transcript cleaner: tidybench <model dir> [ref_ids.json] <transcript.txt>...
// With ref_ids.json (q35-tree tokenizer ids): checks the Swift tokenizer first.
import Foundation
import RoundtableKit

let a = Array(CommandLine.arguments.dropFirst())
let t = try await Tidier(directory: URL(fileURLWithPath: a[0]), ane: ProcessInfo.processInfo.environment["ANE"] == "1")
print(String(format: "load %.0f ms", t.loadMs))
var files = Array(a.dropFirst())
if let r = files.first, r.hasSuffix(".json") {
    files.removeFirst()
    let ref = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: r))) as! [String: [Int]]
    let tmpl = try String(contentsOfFile: a[0] + "/prompt.txt", encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
    for (k, ids) in ref.sorted(by: { $0.key < $1.key }) where k != "head" {
        let dir = URL(fileURLWithPath: files.first ?? ".").deletingLastPathComponent()
        var s = k
        if let raw = try? String(contentsOf: dir.appendingPathComponent(k + ".txt"), encoding: .utf8) {
            s = tmpl.replacingOccurrences(of: "{转写的文字}", with: raw.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        let mine = await t.encode(s)
        print(mine == ids ? "TOK ok  " : "TOK DIFF", k.debugDescription.prefix(40), mine.count, ids.count)
    }
}
let t0 = Date()
try await t.warm()
print(String(format: "warm %.0f ms", Date().timeIntervalSince(t0) * 1000))
for rep in 0..<2 {
    for f in files {
        let raw = try String(contentsOfFile: f, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
        let r = try await t.tidy(raw)
        print(String(format: "[%d] %.1f ms (prefill %.1f ms, %d/%d prompt tokens cached) tokens %d calls %d | %@", rep, r.ms, r.prefillMs, r.cachedTokens, r.promptTokens, r.tokens, r.calls, r.text))
    }
}
