import Foundation
@main struct ImageCheck {
    static func main() async throws {
        let args = CommandLine.arguments
        let runtime = try KernstrideRuntime(executable: URL(fileURLWithPath: args[1]), checkpoint: URL(fileURLWithPath: args[2]))
        var request = ImageRequest(output: args[3], prompt: "一朵花")
        request.steps = 2
        request.width = 128
        request.height = 128
        let manager = FileManager.default
        let parent = URL(fileURLWithPath: request.output).deletingLastPathComponent()
        let link = parent.appendingPathComponent("dangling")
        try manager.createSymbolicLink(at: link, withDestinationURL: parent.appendingPathComponent("absent"))
        for output in [parent.appendingPathComponent("missing/result"), link] {
            var invalid = request
            invalid.output = output.path
            do {
                _ = try runtime.prepare(.generate(invalid))
                fatalError("Accepted invalid output path")
            } catch is InferenceError {}
        }
        let task = InferenceRequest.generate(request)
        let count = try runtime.countInputTokens(task)
        precondition(count > 0)
        for try await bytes in runtime.events(task) {
            let obj = try JSONSerialization.jsonObject(with: bytes) as! [String:Any]
            precondition(obj["completed"] as? Int == 1)
            break
        }
        precondition(!FileManager.default.fileExists(atPath: request.output))
        let contents = try manager.contentsOfDirectory(atPath: parent.path)
        precondition(!contents.contains { $0.hasPrefix("result.partial.") })
        var types: [String] = []
        for try await bytes in runtime.events(task) {
            let obj = try JSONSerialization.jsonObject(with: bytes) as! [String:Any]
            types.append(obj["type"] as! String)
            if let path = obj["png"] as? String {
                precondition(FileManager.default.fileExists(atPath: path))
                precondition(obj["input_tokens"] as? Int == count)
            }
        }
        precondition(types == ["image.progress","image.progress","image.completed"])
    }
}
