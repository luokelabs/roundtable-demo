// Which seats are lit. Raw speaker activity flickers, more so with previews, so a light stays on at least `shortest`
// seconds, and through pauses of up to `hold` seconds. It never delays a light coming on.
struct SeatLights {
    static let shortest = 0.3, hold = 0.8
    private(set) var on: [Int] = []
    private var since: [Int: Double] = [:], last: [Int: Double] = [:]

    /// `speaking` are the slots active at `time` (seconds of audio). Somebody else speaking ends the hold at once, so a
    /// change of speaker does not look like two people talking.
    mutating func update(_ speaking: [Int], at time: Double) {
        for s in speaking { if since[s] == nil { since[s] = time }; last[s] = time }
        since = since.filter { s, start in
            speaking.contains(s) || time - start < Self.shortest || (speaking.isEmpty && time - last[s]! < Self.hold)
        }
        on = since.keys.sorted()
    }
}
