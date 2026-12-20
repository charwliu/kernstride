import Foundation
import FoundationModels
import Darwin
import KernStrideInference

// The App owns one ledger per session. Hold the request binding across all
// Foundation Models executor calls, including the tool-result continuation.
@available(macOS 27.2, *)
public actor KernstrideToolLedger {
    static let field = "kernstrideDispatchCredential"
    public struct Invocation: Codable, Sendable, Equatable {
        public let request: UUID
        public let callID: String
        public let name: String
        public let arguments: Data
        public let target: String
        public let scope: String
        public let session: UUID

        public static func == (lhs: Invocation, rhs: Invocation) -> Bool {
            lhs.request == rhs.request && lhs.session == rhs.session && lhs.arguments == rhs.arguments &&
                lhs.callID.utf8.elementsEqual(rhs.callID.utf8) && lhs.name.utf8.elementsEqual(rhs.name.utf8) &&
                lhs.target.utf8.elementsEqual(rhs.target.utf8) && lhs.scope.utf8.elementsEqual(rhs.scope.utf8)
        }
    }
    private struct Record: Codable {
        let invocation: Invocation
        let credential: UUID
        var state: String
        var result: String?
        var replayArguments: String? = nil
        var nativeArguments: Bool? = nil
    }
    private let root: URL
    private nonisolated let targets: [Data:String]
    public nonisolated let session: UUID
    private var active: (UUID,String)?
    private var calls = [UUID:Record]()
    private var running = Set<UUID>()
    public enum Resolution: Sendable {
        case completed(String), notExecuted, retryWithSameIdempotencyKey, unknown
    }
    fileprivate nonisolated func registeredTarget(for name: String) -> String? {
        targets[Data(name.utf8)]
    }
    private func acquire(_ file: URL) throws -> Int32? {
        let fd = open(file.path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw InferenceError("Tool ledger lock unavailable") }
        if flock(fd, LOCK_EX | LOCK_NB) == 0 { return fd }
        let reason = errno
        close(fd)
        if reason == EWOULDBLOCK { return nil }
        throw InferenceError("Tool ledger lock failed")
    }
    private func locked(_ id: UUID?) async throws -> Int32 {
        let file = root.appendingPathComponent((id?.uuidString ?? "registry") + ".lock")
        while true {
            try Task.checkCancellation()
            if let fd = try acquire(file) { return fd }
            try await Task.sleep(for: .milliseconds(20))
        }
    }
    private func store(_ record: Record) throws {
        let url = path(record.credential)
        try JSONEncoder().encode(record).write(to:url, options:.atomic)
        let file = try FileHandle(forWritingTo:url)
        defer { try? file.close() }
        try file.synchronize()
        let dir = open(root.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        guard dir >= 0 else { throw InferenceError("Ledger directory unavailable") }
        defer { close(dir) }
        guard fsync(dir) == 0 else { throw InferenceError("Ledger directory sync failed") }
    }
    // Foundation may collapse duplicate fields before the credential comparison.
    private static func checkedJSON(_ data: Data) throws -> Data {
        guard data.withUnsafeBytes({ ks_validate_json($0.baseAddress, $0.count) }) == 1 else {
            throw InferenceError("Invalid or duplicate tool JSON field")
        }
        return data
    }
    static func arguments(_ data: Data) throws -> [String: Any] {
        guard let object = try JSONSerialization.jsonObject(with: checkedJSON(data)) as? [String: Any] else {
            throw InferenceError("Invalid tool arguments")
        }
        return object
    }
    private static func credential(_ json: String) -> String? {
        guard !json.utf8.contains(0), let output = ks_tool_payload_credential(json,field) else { return nil }
        return String(cString:output)
    }
    private static func payload(_ json: Data, credential: String) throws -> String {
        guard let input = String(data:json,encoding:.utf8), !input.utf8.contains(0),
              let output = ks_tool_payload_json(input,field,credential)
        else { throw InferenceError("Invalid recorded arguments") }
        return String(cString:output)
    }
    private static func equal(_ lhs: String, _ rhs: String) -> Bool {
        guard !lhs.utf8.contains(0), !rhs.utf8.contains(0) else { return false }
        return ks_tool_payload_equal(lhs,rhs) == 1
    }
    private func load(_ id: UUID, data: Data? = nil) throws -> Record {
        let bytes = try data ?? Self.checkedJSON(Data(contentsOf:path(id)))
        let record = try JSONDecoder().decode(Record.self, from:bytes)
        guard record.credential == id, record.invocation.session == session,
              ["authorized","dispatching","completed"].contains(record.state),
              (record.state == "completed") == (record.result != nil)
        else { throw InferenceError("Invalid tool record") }
        return record
    }
    private func restore(_ request: UUID, _ scope: String) throws -> [UUID:Record] {
        var records = [UUID:Record]()
        var seen = Set<Data>()
        for file in try FileManager.default.contentsOfDirectory(at:root, includingPropertiesForKeys:nil)
            where file.pathExtension == "json" {
            guard let id = UUID(uuidString:file.deletingPathExtension().lastPathComponent) else {
                throw InferenceError("Invalid ledger entry")
            }
            // Older records lack a target. Never infer one for replay, but
            // don't block a different request from starting in the session.
            struct Binding: Decodable {
                struct Identity: Decodable { let request, session: UUID }
                let invocation: Identity
                let credential: UUID
            }
            let bytes = try Self.checkedJSON(Data(contentsOf:file))
            let binding = try JSONDecoder().decode(Binding.self,from:bytes)
            guard binding.credential == id, binding.invocation.session == session else {
                throw InferenceError("Invalid tool record")
            }
            if binding.invocation.request != request { continue }
            let entry = try load(id,data:bytes)
            guard entry.invocation.scope.utf8.elementsEqual(scope.utf8),
                  registeredTarget(for:entry.invocation.name)?.utf8.elementsEqual(entry.invocation.target.utf8) == true,
                  seen.insert(Data(entry.invocation.callID.utf8)).inserted else {
                throw InferenceError("Tool request binding conflict")
            }
            records[id] = entry
        }
        return records
    }

    // Targets are host-owned stable resource identifiers, never model arguments.
    public init(session: UUID, directory: URL, targets: [String:String]) throws {
        let host = directory.host?.lowercased() ?? ""
        guard directory.isFileURL, host.isEmpty || host == "localhost",
              !directory.path.isEmpty, !directory.path.utf8.contains(0) else {
            throw InferenceError("Expected a local tool ledger directory")
        }
        guard targets.allSatisfy({ !$0.key.isEmpty && !$0.value.isEmpty && !$0.value.utf8.contains(0) }) else {
            throw InferenceError("Invalid tool target")
        }
        self.targets = Dictionary(uniqueKeysWithValues:targets.map { (Data($0.key.utf8), $0.value) })
        self.session = session
        root = directory.appendingPathComponent(session.uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true,
                                                attributes:[.posixPermissions:0o700])
        let attrs = try FileManager.default.attributesOfItem(atPath: root.path)
        guard attrs[.type] as? FileAttributeType == .typeDirectory,
              attrs[.ownerAccountID] as? UInt32 == getuid(),
              let mode = attrs[.posixPermissions] as? Int, mode & 0o077 == 0 else {
            throw InferenceError("Private tool ledger directory required")
        }
    }
    public func start(request: UUID, scope: String) throws {
        guard active == nil, !scope.isEmpty else { throw InferenceError("Invalid tool request binding") }
        calls = try restore(request, scope)
        active = (request,scope)
    }
    public func finish(request: UUID) throws {
        guard active?.0 == request, running.isEmpty else { throw InferenceError("Outstanding tool request") }
        active = nil
        calls.removeAll()
    }
    nonisolated func registeredToolNames(_ tools: [any Tool]) throws -> Set<String> {
        var names = Set<String>()
        for tool in tools {
            guard let wrapper = tool as? KernstrideTool, wrapper.ledger === self else {
                throw InferenceError("Expected a tool wrapper for this ledger")
            }
            guard names.insert(wrapper.name).inserted else { throw InferenceError("Duplicate ledger tool name") }
        }
        return names
    }
    private func path(_ id: UUID) -> URL { root.appendingPathComponent(id.uuidString + ".json") }
    func authorize(callID: String, name: String, arguments: String) async throws -> String {
        guard let (request, scope) = active else { throw InferenceError("Tool request unavailable") }
        let id = UUID()
        let payload = try Self.payload(Data(arguments.utf8),credential:id.uuidString)
        let replay = try ToolHistory.arguments(arguments)
        guard let target = registeredTarget(for:name) else { throw InferenceError("Unbound tool target") }
        guard !callID.isEmpty else { throw InferenceError("Missing tool call ID") }
        let waiter = UUID()
        running.insert(waiter)
        defer { running.remove(waiter) }
        let lock = try await locked(nil)
        defer { close(lock) }
        calls = try restore(request, scope)
        let prior = calls.values.first(where: { $0.invocation.callID.utf8.elementsEqual(callID.utf8) })
        var canonical = Data(replay.utf8)
        if let prior, prior.nativeArguments != true {
            canonical = try JSONSerialization.data(withJSONObject:Self.arguments(canonical),options:.sortedKeys)
        }
        let call = Invocation(request:request,callID:callID,name:name,arguments:canonical,target:target,scope:scope,session:session)
        if let prior {
            guard prior.invocation == call, prior.replayArguments?.utf8.elementsEqual(replay.utf8) ?? true else {
                throw InferenceError("Conflicting tool replay")
            }
            return try Self.payload(prior.invocation.arguments,credential:prior.credential.uuidString)
        }
        let record = Record(invocation:call,credential:id,state:"authorized",replayArguments:replay,nativeArguments:true)
        try store(record)
        calls[id] = record
        return payload
    }
    // GeneratedContent may render an exact JSON integer through Double. Verify
    // the framework's representation, then use only the authorized original.
    private func verifiedPayload(name: String, callID: String?, generated: String) throws
        -> (record: Record, payload: String) {
        guard let key = Self.credential(generated), let id = UUID(uuidString:key) else {
            throw InferenceError("Missing tool credential")
        }
        let record = try load(id)
        let invocation = record.invocation
        guard invocation.name.utf8.elementsEqual(name.utf8),
              registeredTarget(for:name)?.utf8.elementsEqual(invocation.target.utf8) == true,
              callID.map({ invocation.callID.utf8.elementsEqual($0.utf8) }) ?? true
        else { throw InferenceError("Tool binding mismatch") }
        let payload = try Self.payload(invocation.arguments,credential:key)
        let projected = try GeneratedContent(json:payload).jsonString
        guard Self.equal(projected,generated)
        else { throw InferenceError("Modified tool arguments") }
        return (record, payload)
    }

    func originalPayload(name: String, callID: String? = nil, generated: String) throws -> String {
        try verifiedPayload(name:name,callID:callID,generated:generated).payload
    }

    func historyCall(name: String, callID: String, generated: String) throws -> (arguments: String, result: String) {
        let (record, payload) = try verifiedPayload(name:name,callID:callID,generated:generated)
        guard record.state == "completed", let result = record.result else {
            throw InferenceError("Tool history requires a completed ledger call")
        }
        if let exact = record.replayArguments {
            let bytes = Data(exact.utf8)
            // Legacy bindings were encoded through Foundation dictionaries.
            let bound = record.nativeArguments == true ? bytes :
                try JSONSerialization.data(withJSONObject:Self.arguments(bytes),options:.sortedKeys)
            guard bound == record.invocation.arguments
            else { throw InferenceError("Changed tool replay arguments") }
            return (exact, result)
        }
        return (try ToolHistory.arguments(payload,removing:Self.field), result)
    }

    public func dispatch(name: String, target: String, arguments: String,
                         operation: @escaping @Sendable (Invocation) async throws -> String) async throws -> String {
        guard let (request, scope) = active,
              let key = Self.credential(arguments), let id = UUID(uuidString:key),
              let expected = calls[id]?.invocation, expected.request == request,
              expected.scope.utf8.elementsEqual(scope.utf8), expected.name.utf8.elementsEqual(name.utf8),
              expected.target.utf8.elementsEqual(target.utf8),
              registeredTarget(for:name)?.utf8.elementsEqual(target.utf8) == true,
              Self.equal(try ToolHistory.arguments(arguments,removing:Self.field),
                         String(decoding:expected.arguments,as:UTF8.self))
        else { throw InferenceError("Invalid tool credential") }
        let waiter = UUID()
        running.insert(waiter)
        defer { running.remove(waiter) }
        let fd = try await locked(id)
        defer { close(fd) }
        var record = try load(id)
        guard record.invocation == expected else { throw InferenceError("Changed tool binding") }
        if let value = record.result { return value }
        guard record.state == "authorized" else { throw InferenceError("Tool outcome unknown. Reconcile before retry") }
        try Task.checkCancellation()
        record.state = "dispatching"
        try store(record)
        calls[id] = record
        let invocation = record.invocation
        let result = try await operation(invocation)
        record.result = result
        record.state = "completed"
        try store(record)
        calls[id] = record
        return result
    }

    // Recover the original binding without asking the model to generate a new call ID.
    public func resume(callID: String, target: String,
                       operation: @escaping @Sendable (Invocation) async throws -> String) async throws -> String {
        guard let (request,scope) = active,
              let prior = try restore(request, scope).values.first(where: { $0.invocation.callID.utf8.elementsEqual(callID.utf8) }) else {
            throw InferenceError("Unknown tool invocation")
        }
        let invocation = prior.invocation
        let payload = try Self.payload(invocation.arguments,credential:prior.credential.uuidString)
        calls[prior.credential] = prior
        return try await dispatch(name:invocation.name, target:target, arguments:payload, operation:operation)
    }

    public func unresolved() throws -> [Invocation] {
        guard let (request,scope) = active else { throw InferenceError("No active request") }
        calls = try restore(request, scope)
        var pending = [Invocation]()
        for (id, entry) in calls where entry.state == "dispatching" {
            // A live dispatch (including one in another process) owns the lock.
            guard let fd = try acquire(root.appendingPathComponent(id.uuidString + ".lock")) else { continue }
            defer { close(fd) }
            let current = try load(id)
            guard current.invocation == entry.invocation else { throw InferenceError("Changed tool binding") }
            if current.state == "dispatching" { pending.append(current.invocation) }
        }
        return pending
    }
    // Only the host may supply evidence from the original target. No tool is invoked here.
    public func reconcile(callID: String,
                          query: @Sendable (Invocation) async throws -> Resolution) async throws -> String? {
        guard let (request,scope) = active,
              let prior = try restore(request, scope).values.first(where: { $0.invocation.callID.utf8.elementsEqual(callID.utf8) })
        else { throw InferenceError("Unknown tool invocation") }
        let waiter = UUID()
        running.insert(waiter)
        defer { running.remove(waiter) }
        let fd = try await locked(prior.credential)
        defer { close(fd) }
        var record = try load(prior.credential)
        guard record.invocation == prior.invocation else { throw InferenceError("Changed tool binding") }
        if let result = record.result { return result }
        guard record.state == "dispatching" else { return nil }
        switch try await query(record.invocation) {
        case .completed(let value): record.state = "completed"; record.result = value
        case .notExecuted, .retryWithSameIdempotencyKey: record.state = "authorized"
        case .unknown: throw InferenceError("Tool outcome unknown. Reconcile before retry")
        }
        try store(record)
        calls[record.credential] = record
        return record.result
    }
}

@available(macOS 27.2, *)
public struct KernstrideTool: Tool {
    public let name, description: String
    public let parameters: GenerationSchema
    fileprivate let ledger: KernstrideToolLedger
    private let target: String
    private let operation: @Sendable (KernstrideToolLedger.Invocation) async throws -> String
    public init(name: String, target: String, description: String, schema: GenerationSchema, ledger: KernstrideToolLedger,
                operation: @escaping @Sendable (KernstrideToolLedger.Invocation) async throws -> String) throws {
        guard ledger.registeredTarget(for:name)?.utf8.elementsEqual(target.utf8) == true
        else { throw InferenceError("Tool target mismatch") }
        self.name = name
        self.target = target
        self.description = description
        self.ledger = ledger
        self.operation = operation
        let key = KernstrideToolLedger.field
        let encoded = try JSONEncoder().encode(schema)
        guard ks_foundation_check_tool_field(String(decoding:encoded,as:UTF8.self),key) == 1 else {
            throw InferenceError.current()
        }
        guard let obj = try JSONSerialization.jsonObject(with:encoded) as? [String:Any]
        else { throw InferenceError("Invalid tool schema") }
        guard obj["type"] as? String == "object" || obj["anyOf"] is [[String:Any]] else {
            throw InferenceError("Expected an object tool schema")
        }
        parameters = schema
    }
    public func call(arguments: GeneratedContent) async throws -> String {
        let exact = try await ledger.originalPayload(name:name, generated:arguments.jsonString)
        return try await ledger.dispatch(name:name,target:target,arguments:exact,operation:operation)
    }
}
