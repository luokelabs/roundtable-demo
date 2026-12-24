import SwiftUI
import UniformTypeIdentifiers

private let palette: [Color] = [
    Color(red: 0.93, green: 0.42, blue: 0.36), Color(red: 0.95, green: 0.66, blue: 0.26),
    Color(red: 0.62, green: 0.76, blue: 0.33), Color(red: 0.25, green: 0.73, blue: 0.60),
    Color(red: 0.28, green: 0.67, blue: 0.87), Color(red: 0.45, green: 0.52, blue: 0.93),
    Color(red: 0.70, green: 0.46, blue: 0.88), Color(red: 0.90, green: 0.45, blue: 0.70),
]

public struct RoundtableView: View {
    @ObservedObject var session: RoundtableSession
    let demo: URL?, mossDirectory: URL?
    @State private var picking = false
    @State private var renaming: Int?
    @State private var draft = ""

    /// With `mossDirectory`, a switch chooses between the two pipelines.
    public init(session: RoundtableSession, demo: URL?, mossDirectory: URL? = nil) { self.session = session; self.demo = demo; self.mossDirectory = mossDirectory }

    public var body: some View {
        GeometryReader { g in
            let wide = g.size.width > g.size.height * 1.15
            let stage = VStack(spacing: 10) {
                TableView(session: session) { draft = session.names[$0]; renaming = $0 }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                LanesView(session: session).frame(height: 8 * 12)
            }
            VStack(spacing: 10) {
                if wide {
                    HStack(spacing: 16) { stage; TranscriptView(session: session).frame(width: g.size.width * 0.42) }
                } else {
                    stage.frame(height: g.size.height * 0.56)
                    TranscriptView(session: session)
                }
                Text(session.statusLine).font(.caption2).foregroundStyle(.secondary).lineLimit(2).multilineTextAlignment(.center)
                controls
            }
        }
        .padding(16)
        .background(Color(red: 0.07, green: 0.08, blue: 0.10).ignoresSafeArea())
        .environment(\.colorScheme, .dark)
        .fileImporter(isPresented: $picking, allowedContentTypes: [.audio]) { result in
            guard case .success(let url) = result else { return }
            // Copy while the picker's access is open, since the file is read again for playback.
            let ok = url.startAccessingSecurityScopedResource()
            defer { if ok { url.stopAccessingSecurityScopedResource() } }
            let copy = FileManager.default.temporaryDirectory.appendingPathComponent("picked-" + url.lastPathComponent)
            try? FileManager.default.removeItem(at: copy)
            if (try? FileManager.default.copyItem(at: url, to: copy)) != nil { session.play(copy) }
        }
        .alert("Name this speaker", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField("Name", text: $draft)
            Button("OK") { if let i = renaming, !draft.isEmpty { session.names[i] = draft }; renaming = nil }
            Button("Cancel", role: .cancel) { renaming = nil }
        }
    }

    private var controls: some View {
        HStack(spacing: 10) {
            if let mossDirectory {
                Picker("Pipeline", selection: Binding(get: { session.pipeline }, set: { p in Task { await session.use(p, mossDirectory: mossDirectory) } })) {
                    ForEach(RoundtableSession.Pipeline.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented).labelsHidden().fixedSize().disabled(session.running)
            }
            Group { buttons }.disabled(!session.canStart)
        }
    }

    @ViewBuilder private var buttons: some View {
            if session.running {
                Button { session.finish() } label: { Label("Stop", systemImage: "stop.fill") }.buttonStyle(.borderedProminent)
            } else {
                if let demo {
                    Button { session.play(demo) } label: { Label("Demo", systemImage: "play.fill") }.buttonStyle(.borderedProminent)
                }
                Button { Task { await session.listen() } } label: { Label("Mic", systemImage: "mic.fill") }.buttonStyle(.bordered)
                #if os(iOS)
                if session.runsInBackground { Button { Task { await session.listen(meeting: true) } } label: { Label("Meeting", systemImage: "phone.bubble.fill") }.buttonStyle(.bordered) }     // the GPU cannot be used in the background
                #endif
                Button { picking = true } label: { Label("File", systemImage: "folder") }.buttonStyle(.bordered)
            }
    }
}

private struct TableView: View {
    @ObservedObject var session: RoundtableSession
    let rename: (Int) -> Void

    var body: some View {
        GeometryReader { g in
            let seat = min(g.size.width, g.size.height) * 0.17
            let rx = min(g.size.width / 2 - seat * 0.62, g.size.height * 0.95), ry = g.size.height / 2 - seat * 0.82
            let c = CGPoint(x: g.size.width / 2, y: g.size.height / 2)
            let now = session.seats
            ZStack {
                Ellipse()
                    .fill(RadialGradient(colors: [Color(white: 0.21), Color(white: 0.13)], center: .center, startRadius: 0, endRadius: max(rx, ry)))
                    .overlay(Ellipse().stroke(Color(white: 0.30), lineWidth: 1.5))
                    .frame(width: max(0, (rx - seat * 0.72) * 2), height: max(0, (ry - seat * 0.85) * 2))
                    .position(c)
                VStack(spacing: 4) {
                    Text(now.isEmpty ? " " : now.map { session.names[$0] }.joined(separator: "、"))
                        .font(.headline).multilineTextAlignment(.center)
                    Text(now.count > 1 ? "\(now.count) speaking at once" : "\(session.heard.count) speakers found").font(.caption).foregroundStyle(.secondary)
                    Text(clock(session.playhead)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
                .frame(width: max(0, (rx - seat) * 1.6)).position(c)
                ForEach(0..<speakerSlots, id: \.self) { i in
                    let a = Double(i) / Double(speakerSlots) * 2 * .pi - .pi / 2
                    Seat(name: session.names[i], color: palette[i], on: now.contains(i), level: Double(session.level(i)),
                         known: session.talkTime[i] >= 0.2, seconds: session.talkTime[i], language: session.language(i), size: seat)
                        .onTapGesture { rename(i) }
                        .position(x: c.x + rx * cos(a), y: c.y + ry * sin(a))
                }
            }
        }
    }
}

private struct Seat: View {
    let name: String, color: Color, on: Bool, level: Double, known: Bool, seconds: Double, language: String?, size: CGFloat
    var body: some View {
        // A voice that only a preview has seen so far lights its seat too, with a dashed ring until it is confirmed.
        let heard = known || on
        VStack(spacing: 3) {
            ZStack {
                Circle().fill(color.opacity(on ? 0.28 : 0)).scaleEffect(on ? 1.15 + 0.15 * level : 1)
                Circle().fill(heard ? color.opacity(on ? 1 : 0.38) : Color(white: 0.17))
                Circle().stroke(heard ? color : Color(white: 0.30), style: StrokeStyle(lineWidth: on ? 3 : 1.2, dash: known ? [] : [4, 4]))
                Image(systemName: on ? "waveform" : "person.fill").font(.system(size: size * 0.36, weight: .semibold))
                    .foregroundStyle(heard ? Color.white : Color(white: 0.4))
            }
            .frame(width: size * 0.82, height: size * 0.82)
            Text(heard ? name : "Empty").font(.caption2).lineLimit(1).foregroundStyle(heard ? .primary : .secondary)
            Text(known ? (language.map { $0 + " · " } ?? "") + clock(seconds) : " ")
                .font(.caption2.monospacedDigit()).lineLimit(1).minimumScaleFactor(0.7)
                .foregroundStyle(language == nil ? Color.secondary : color)
        }
        .frame(width: size * 1.35)
        .animation(.easeOut(duration: 0.15), value: on)
        .contentShape(Rectangle())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(heard ? name : "Empty seat")\(language.map { ", " + $0 } ?? "")\(on ? ", speaking" : "")")
    }
}

/// What was said: speaker, language and text, newest at the bottom.
private struct TranscriptView: View {
    @ObservedObject var session: RoundtableSession
    var body: some View {
        let lines = session.utterances
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 10) {
                    if lines.isEmpty && session.pending == nil { Text("What people say will appear here").font(.footnote).foregroundStyle(.secondary) }
                    ForEach(lines) { u in
                        HStack(alignment: .top, spacing: 8) {
                            RoundedRectangle(cornerRadius: 2).fill(palette[u.speaker]).frame(width: 3)
                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 6) {
                                    Text(session.names[u.speaker]).foregroundStyle(palette[u.speaker])
                                    if let l = u.transcript?.language, !l.isEmpty {
                                        Text(languageLabel(l)).padding(.horizontal, 6).padding(.vertical, 1)
                                            .background(palette[u.speaker].opacity(0.25), in: Capsule())
                                    }
                                    Text(clock(u.start)).foregroundStyle(.secondary)
                                }
                                .font(.caption2)
                                Text(line(u)).font(.callout).foregroundStyle(u.transcript == nil || !u.closed ? .secondary : .primary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .id(u.id)
                    }
                    if let p = session.pending {
                        HStack(alignment: .top, spacing: 8) {
                            RoundedRectangle(cornerRadius: 2).fill(Color(white: 0.4)).frame(width: 3)
                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 6) {
                                    Text("Working out who…").foregroundStyle(.secondary)
                                    if !p.language.isEmpty { Text(languageLabel(p.language)).padding(.horizontal, 6).padding(.vertical, 1).background(Color(white: 0.25), in: Capsule()) }
                                }
                                .font(.caption2)
                                Text(p.text).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                    Color.clear.frame(height: 1).id(-1)
                }
                .frame(maxWidth: .infinity, alignment: .leading).padding(12)
            }
            .background(Color(white: 0.11), in: RoundedRectangle(cornerRadius: 12))
            .onChange(of: lines) { proxy.scrollTo(-1, anchor: .bottom) }
            .onChange(of: session.pending) { proxy.scrollTo(-1, anchor: .bottom) }
        }
    }
    private func line(_ u: Utterance) -> String {
        guard let t = u.transcript else { return "Transcribing…" }
        return t.text.isEmpty ? "(inaudible)" : t.text
    }
}

/// One lane per speaker for the last 30 s. The line is now; pale bars are previews, which turn solid when confirmed.
private struct LanesView: View {
    @ObservedObject var session: RoundtableSession
    private let window = 30.0
    var body: some View {
        Canvas { ctx, size in
            let h = size.height / CGFloat(speakerSlots)
            let start = max(0, session.playhead - window)
            let lo = Int(start * 100), hi = Int(session.lit * 100), sure = session.activity.count / speakerSlots
            for s in 0..<speakerSlots {
                let y = CGFloat(s) * h + 2
                ctx.fill(Path(roundedRect: CGRect(x: 0, y: y, width: size.width, height: h - 4), cornerRadius: 3), with: .color(Color(white: 0.13)))
                var open: Int?
                guard lo < hi else { continue }
                for f in lo...hi {
                    let on = f < hi && session.activity(f, s) > 0.5
                    if on, open == nil { open = f }
                    if !on || f == sure, let o = open {
                        let x0 = CGFloat((Double(o) / 100 - start) / window) * size.width, x1 = CGFloat((Double(f) / 100 - start) / window) * size.width
                        ctx.fill(Path(roundedRect: CGRect(x: x0, y: y, width: max(1.5, x1 - x0), height: h - 4), cornerRadius: 3), with: .color(palette[s].opacity(o < sure ? 1 : 0.5)))
                        open = on ? f : nil
                    }
                }
            }
            let x = CGFloat((session.playhead - start) / window) * size.width
            ctx.fill(Path(CGRect(x: min(x, size.width - 1.5), y: 0, width: 1.5, height: size.height)), with: .color(.white.opacity(0.8)))
        }
        .accessibilityHidden(true)
    }
}

private func clock(_ t: Double) -> String { String(format: "%d:%02d", Int(t) / 60, Int(t) % 60) }
