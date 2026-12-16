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
        public let scope: String
        public let session: UUID
    }
    private struct Record: Codable {
        let invocation: Invocation
        let credential: UUID
        var state: String
        var result: String?
    }
    private let root: URL
    public nonisolated let session: UUID
    private var active: (UUID,String)?
    private var calls = [UUID:Record]()
    private var running = Set<UUID>()
    public enum Resolution: Sendable {
        case completed(String), notExecuted, retryWithSameIdempotencyKey, unknown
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
    private func load(_ id: UUID) throws -> Record {
        let record = try JSONDecoder().decode(Record.self, from:Self.checkedJSON(Data(contentsOf:path(id))))
        guard record.credential == id, record.invocation.session == session,
              ["authorized","dispatching","completed"].contains(record.state),
              (record.state == "completed") == (record.result != nil)
        else { throw InferenceError("Invalid tool record") }
        return record
    }
    private func restore(_ request: UUID, _ scope: String) throws -> [UUID:Record] {
        var records = [UUID:Record]()
        var seen = Set<String>()
        for file in try FileManager.default.contentsOfDirectory(at:root, includingPropertiesForKeys:nil)
            where file.pathExtension == "json" {
            guard let id = UUID(uuidString:file.deletingPathExtension().lastPathComponent) else {
                throw InferenceError("Invalid ledger entry")
            }
            let entry = try load(id)
            if entry.invocation.request != request { continue }
            guard entry.invocation.scope == scope, seen.insert(entry.invocation.callID).inserted else {
                throw InferenceError("Tool request binding conflict")
            }
            records[id] = entry
        }
        return records
    }

    public init(session: UUID, directory: URL) throws {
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
    private func path(_ id: UUID) -> URL { root.appendingPathComponent(id.uuidString + ".json") }
    func authorize(callID: String, name: String, arguments: String) async throws -> String {
        var values = try Self.arguments(Data(arguments.utf8))
        guard let (request, scope) = active, values[Self.field] == nil else { throw InferenceError("Tool request unavailable") }
        let canonical = try JSONSerialization.data(withJSONObject:values,options:.sortedKeys)
        let call = Invocation(request:request,callID:callID,name:name,arguments:canonical,scope:scope,session:session)
        guard !callID.isEmpty else { throw InferenceError("Missing tool call ID") }
        let waiter = UUID()
        running.insert(waiter)
        defer { running.remove(waiter) }
        let lock = try await locked(nil)
        defer { close(lock) }
        calls = try restore(request, scope)
        let id: UUID
        if let prior = calls.values.first(where: { $0.invocation.callID == callID }) {
            guard prior.invocation == call else { throw InferenceError("Conflicting tool replay") }
            id = prior.credential
        } else {
            id = UUID()
            let record = Record(invocation:call,credential:id,state:"authorized")
            try store(record)
            calls[id] = record
        }
        values[Self.field] = id.uuidString
        return String(decoding:try JSONSerialization.data(withJSONObject:values,options:.sortedKeys),as:UTF8.self)
    }
    public func dispatch(name: String, arguments: String,
                         operation: @escaping @Sendable (Invocation) async throws -> String) async throws -> String {
        var obj = try Self.arguments(Data(arguments.utf8))
        guard let (request, scope) = active,
              let key = obj.removeValue(forKey:Self.field) as? String, let id = UUID(uuidString:key),
              let expected = calls[id]?.invocation, expected.request == request, expected.scope == scope,
              expected.name == name,
              try JSONSerialization.data(withJSONObject:obj,options:.sortedKeys) == expected.arguments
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
    public func resume(callID: String,
                       operation: @escaping @Sendable (Invocation) async throws -> String) async throws -> String {
        guard let (request,scope) = active,
              let prior = try restore(request, scope).values.first(where: { $0.invocation.callID == callID }) else {
            throw InferenceError("Unknown tool invocation")
        }
        let invocation = prior.invocation
        var values = try Self.arguments(invocation.arguments)
        guard values[Self.field] == nil else { throw InferenceError("Invalid recorded arguments") }
        values[Self.field] = prior.credential.uuidString
        calls[prior.credential] = prior
        let payload = String(decoding:try JSONSerialization.data(withJSONObject:values,options:.sortedKeys),as:UTF8.self)
        return try await dispatch(name:invocation.name, arguments:payload, operation:operation)
    }

    public func unresolved() throws -> [Invocation] {
        guard let (request,scope) = active else { throw InferenceError("No active request") }
        calls = try restore(request, scope)
        return calls.values.filter { $0.state == "dispatching" }.map { $0.invocation }
    }
    // Only the host may supply evidence from the original target. No tool is invoked here.
    public func reconcile(callID: String,
                          query: @Sendable (Invocation) async throws -> Resolution) async throws -> String? {
        guard let (request,scope) = active,
              let prior = try restore(request, scope).values.first(where: { $0.invocation.callID == callID })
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
    private let ledger: KernstrideToolLedger
    private let operation: @Sendable (KernstrideToolLedger.Invocation) async throws -> String
    public init(name: String, description: String, schema: GenerationSchema, ledger: KernstrideToolLedger,
                operation: @escaping @Sendable (KernstrideToolLedger.Invocation) async throws -> String) throws {
        self.name = name
        self.description = description
        self.ledger = ledger
        self.operation = operation
        let key = KernstrideToolLedger.field
        guard var obj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(schema)) as? [String:Any],
              var props = obj["properties"] as? [String:Any], props[key] == nil
        else { throw InferenceError("Tool schema collision") }
        props[key] = ["type":"string"]
        obj["properties"] = props
        obj["required"] = (obj["required"] as? [String] ?? []) + [key]
        obj["x-order"] = (obj["x-order"] as? [String] ?? props.keys.filter { $0 != key }) + [key]
        parameters = try JSONDecoder().decode(GenerationSchema.self,from:JSONSerialization.data(withJSONObject:obj))
    }
    public func call(arguments: GeneratedContent) async throws -> String {
        try await ledger.dispatch(name:name,arguments:arguments.jsonString,operation:operation)
    }
}
