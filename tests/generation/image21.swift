import Foundation
@main struct ImageCheck {
    static func integer(_ value: Any?, _ expected: Int) -> Bool {
        guard let number = value as? NSNumber,
              ["i", "q", "Q"].contains(String(cString: number.objCType)) else { return false }
        return number == NSNumber(value: expected)
    }

    static func progress(_ obj: [String:Any], step: Int, total: Int) -> Bool {
        obj["type"] as? String == "image.progress" &&
            integer(obj["completed"], step) && integer(obj["total"], total)
    }

    static func completed(_ obj: [String:Any], request: ImageRequest, tokens: Int) -> Bool {
        let output = URL(fileURLWithPath: request.output)
        guard let rgba = obj["rgba"] as? NSNumber, CFGetTypeID(rgba) == CFBooleanGetTypeID() else { return false }
        return obj["type"] as? String == "image.completed" &&
            obj["png"] as? String == output.appendingPathComponent("image.png").path &&
            obj["manifest"] as? String == output.appendingPathComponent("manifest.json").path &&
            integer(obj["width"], Int(request.width)) && integer(obj["height"], Int(request.height)) &&
            rgba.boolValue == request.rgba && integer(obj["input_tokens"], tokens)
    }

    static func main() async throws {
        let args = CommandLine.arguments
        let runtime = try KernstrideRuntime(executable: URL(fileURLWithPath: args[1]), checkpoint: URL(fileURLWithPath: args[2]))
        var request = ImageRequest(output: URL(fileURLWithPath: args[3]).path, prompt: "一朵花")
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
        let total = Int(request.steps)
        precondition(!progress(["type": "image.progress", "completed": true, "total": total], step: 1, total: total))
        precondition(!progress(["type": "image.progress", "completed": 2, "total": total], step: 1, total: total))
        precondition(!completed(["type": "image.completed", "rgba": false], request: request, tokens: count))
        var cancelledAfterProgress = false
        for try await bytes in runtime.events(task) {
            let obj = try JSONSerialization.jsonObject(with: bytes) as! [String:Any]
            precondition(progress(obj, step: 1, total: total))
            cancelledAfterProgress = true
            break
        }
        precondition(cancelledAfterProgress)
        precondition(!FileManager.default.fileExists(atPath: request.output))
        let contents = try manager.contentsOfDirectory(atPath: parent.path)
        precondition(!contents.contains { $0.hasPrefix("result.partial.") })
        var received = 0
        for try await bytes in runtime.events(task) {
            let obj = try JSONSerialization.jsonObject(with: bytes) as! [String:Any]
            if received < total {
                precondition(progress(obj, step: received + 1, total: total))
            } else {
                precondition(received == total && completed(obj, request: request, tokens: count))
                for key in ["png", "manifest"] {
                    let path = obj[key] as! String
                    let attributes = try manager.attributesOfItem(atPath: path)
                    precondition(attributes[.type] as? FileAttributeType == .typeRegular)
                    precondition((attributes[.size] as? NSNumber)?.intValue ?? 0 > 0)
                }
            }
            received += 1
        }
        precondition(received == total + 1)
    }
}
