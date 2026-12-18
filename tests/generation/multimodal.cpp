#include "model_lock.hpp"
#include "response_audit.hpp"
#include <boost/json.hpp>
#include <fstream>
#include <future>
#include <iostream>
#include <optional>
#include "kernstride/inference.hpp"
using namespace kernstride;
namespace fs = std::filesystem;
template <class T>
T take(Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
void check(bool ok, const char* what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}
std::string read(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    check(bool(f), "read");
    return {std::istreambuf_iterator<char>(f), {}};
}
namespace json = boost::json;

bool progress(const json::object& event, unsigned step, unsigned total) {
    return event.at("type") == "image.progress" && event.at("completed") == step && event.at("total") == total;
}

bool completed(const json::object& event, const ImageGenerationRequest& request, unsigned tokens) {
    return event.at("type") == "image.completed" && event.at("width") == request.width &&
           event.at("height") == request.height && event.at("rgba") == request.rgba &&
           event.at("input_tokens") == tokens && event.at("png").as_string() == (request.output / "image.png").string() &&
           event.at("manifest").as_string() == (request.output / "manifest.json").string();
}

bool reused(const json::object& report) {
    return report.at("dit_plan_hit") == true && report.at("dit_replays") == 2;
}

void test_records() {
    check(!progress({{"type", "wrong"}, {"note", "image.progress"}}, 1, 3), "misleading event");
    check(!progress({{"type", "image.progress"}, {"completed", true}, {"total", 3}}, 1, 3), "boolean step");
    check(!progress({{"type", "image.progress"}, {"completed", 2}, {"total", 3}}, 1, 3), "out of order");
    check(!completed({{"type", "wrong"}, {"note", "image.completed"}}, {}, 1), "misleading terminal");
    check(!reused({{"dit_plan_hit", true}, {"dit_replays", 20}}), "replay count prefix");
    check(!reused({{"dit_plan_hit", 1}, {"dit_replays", 2}}), "numeric plan hit");
}

// CLI, image checkpoint, new output directory, optional language checkpoint and Responses fixture.
int main(int argc, char** argv) try {
    test_records();
    if (argc == 2 && std::string_view(argv[1]) == "--check-records") return 0;
    if (argc != 4 && argc != 6) {
        return 2;
    }
    fs::path root = argv[3];
    check(fs::create_directory(root), "new audit directory");
    // Only the private copy is mutated in the stale-checkpoint test.
    const auto snapshot = root / "snapshot", source = fs::canonical(argv[2]);
    check(fs::create_directory(snapshot), "new snapshot");
    fs::copy_file(source / "model_index.json", snapshot / "model_index.json");
    for (auto part : {"processor", "text_encoder", "scheduler", "transformer", "vae"}) {
        fs::create_directory_symlink(source / part, snapshot / part);
    }
    ks_test::ModelLock model_lock;
    auto model = take(Model::open(argv[1], snapshot.string()));
    check(model.descriptor().json.contains("image.edit") && !model.prepare(ChatRequest::text("test")), "image capabilities");
    ImageGenerationRequest q;
    q.output = root / "cancelled";
    q.prompt = "一朵花";
    q.width = q.height = 128;
    q.steps = 3;
    auto p = take(model.prepare(q));
    check(p.countInputTokens() && p.estimatedBytes() && p.resources().steps == 3 && p.resources().latent_tokens == 64 &&
              !Runtime::admit(p, "wrong"),
          "image resources");
    q.output = root / "first";
    auto first = take(model.prepare(q));
    {
        auto idle = take(Runtime::begin(p, take(Runtime::admit(p))));
        idle.cancel();
        check(bool(Runtime::admit(first)), "cancel before first pull releases image slot");
    }
    {
        auto ticket = take(Runtime::admit(p));
        check(!Runtime::admit(first) && !Runtime::begin(first, std::move(ticket)), "exclusive permit");
        auto stream = take(Runtime::begin(p, std::move(ticket)));
        check(!Runtime::begin(p, std::move(ticket)), "permit replay");
        check(progress(json::parse(take(stream.next())).as_object(), 1, 3), "progress");
        stream.cancel();
        stream.cancel();
        check(bool(Runtime::admit(first)), "paused cancellation releases image slot");
        auto stop = stream.next();
        check(!stop && stop.error().code == 499 && !fs::exists(root / "cancelled"), "cancel");
    }
    std::optional<Model> text;
    if (argc == 6) {
        text = take(Model::open(argv[1], argv[4], 8192));
    }
    auto generate = [&](PreparedRequest& prepared, const ImageGenerationRequest& request) {
        auto ticket = take(Runtime::admit(prepared));
        auto stream = take(Runtime::begin(prepared, std::move(ticket)));
        for (unsigned i = 1; i <= request.steps; ++i) {
            check(progress(json::parse(take(stream.next())).as_object(), i, request.steps), "step");
        }
        auto event = json::parse(take(stream.next()));
        check(completed(event.as_object(), request, prepared.countInputTokens()), "terminal");
        check(fs::is_regular_file(request.output / "image.png") &&
                  fs::is_regular_file(request.output / "manifest.json"), "published artifacts");
        auto end = stream.next();
        check(!end && end.error().code == 410, "end of stream");
    };
    if (text) {
        check(!text->prepare(q), "language capabilities");
        // This audit takes a raw Responses fixture from disk, exercising the C ABI.
        const auto body = read(argv[5]);
        const auto fixture = boost::json::parse(body);
        const auto* tools = fixture.as_object().if_contains("tools");
        const bool allow_tools = tools && !tools->as_array().empty();
        PreparedRequest language(ks_prepare(text->handle.get(), KS_CHAT, body.c_str(), nullptr));
        check(bool(language.handle), "Responses fixture");
        auto ticket = take(Runtime::admit(language, "mixed"));
        auto mixed = std::async(std::launch::async, [&] {
            auto stream = take(Runtime::begin(language, std::move(ticket)));
            audit::read_response(stream, language.countInputTokens(), allow_tools);
        });
        generate(first, q);
        mixed.get();
    } else {
        generate(first, q);
    }
    q.output = root / "second";
    auto second = take(model.prepare(q));
    generate(second, q);
    check(read(root / "first/image.png") == read(root / "second/image.png"), "rebound image");
    auto report = read(root / "second/manifest.json");
    check(reused(json::parse(report).as_object()), "plan hit");
    ImageEditingRequest edit;
    static_cast<ImageGenerationRequest&>(edit) = q;
    edit.output = root / "edited";
    check(!model.prepare(edit), "empty edit");
    edit.images = {root / "second/image.png"};
    edit.reference_resolution = 256;
    edit.rgba = true;
    auto prepared = take(model.prepare(edit));
    fs::remove(edit.images.front());
    generate(prepared, edit);
    check(json::parse(read(root / "edited/manifest.json")).at("alpha") == "straight", "edit");
    q.output = root / "stale";
    auto stale = take(model.prepare(q));
    {
        auto invalidated = take(Runtime::admit(stale));
        auto extra = snapshot / "change.txt";
        std::ofstream(extra) << "temporary inventory change";
        auto failed = Runtime::begin(stale, std::move(invalidated));
        check(!failed && failed.error().code == 409, "reject changed inventory");
        fs::remove(extra);
        check(bool(Runtime::admit(stale)), "failed activation must release the image slot");
        check(!Runtime::begin(stale, std::move(invalidated)), "failed activation consumes the ticket");
    }
    auto ticket = take(Runtime::admit(stale));
    std::ofstream(snapshot / "model_index.json", std::ios::app) << ' ';
    auto rejected = Runtime::begin(stale, std::move(ticket));
    check(!rejected && rejected.error().code == 409 && !model.prepare(q) && !fs::exists(q.output),
          "changed checkpoint");
    std::cout
        << "Verified permits, cancellation, generation, plan reuse, immutable edits and stale artifact rejection\n";
    return 0;
}
catch (std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
