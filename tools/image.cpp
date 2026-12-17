#include <charconv>
#include <csignal>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string_view>

#include <boost/json.hpp>

#include "decimal_order.hpp"
#include "image_interrupt.hpp"
#include "kernstride/inference.hpp"

namespace {
using engine::cli::image_interrupted;
template <class T>
T number(std::string_view value) {
    T n{};
    auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (ec != std::errc{} || end != value.data() + value.size()) {
        throw std::invalid_argument("Invalid number");
    }
    return n;
}
} // namespace
int image_command(int argc, char** argv) {
    try {
        constexpr auto usage = "kernstride image generate|edit MODEL --prompt TEXT --output NEW_DIR [--image PATH ...] "
                               "[--width N --height N --steps N --seed N --rgba --negative-prompt TEXT --guidance N "
                               "--sigmas 1,...,0 --noise-f32 PATH --reference-resolution N]";
        if (argc == 3 && std::string_view(argv[2]) == "--help") {
            std::cout << usage << '\n';
            return 0;
        }
        if (argc < 4) {
            throw std::invalid_argument(usage);
        }
        kernstride::ImageEditingRequest q;
        bool edit = std::string_view(argv[2]) == "edit";
        if (!edit && std::string_view(argv[2]) != "generate") {
            throw std::invalid_argument(usage);
        }
        std::set<std::string_view> seen;
        for (int i = 4; i < argc; ++i) {
            std::string_view key = argv[i];
            if (key != "--image" && !seen.insert(key).second) {
                throw std::invalid_argument("Duplicate image option");
            }
            if (key == "--rgba") {
                q.rgba = true;
                continue;
            }
            if (++i == argc) {
                throw std::invalid_argument(usage);
            }
            std::string_view v = argv[i];
            if (key == "--prompt") {
                q.prompt = v;
            } else if (key == "--negative-prompt") {
                q.negative_prompt = v;
            } else if (key == "--guidance") {
                q.guidance = number<float>(v);
                if (!std::isfinite(q.guidance) || ks::decimal_order(v, 1) < 0 || ks::decimal_order(v, 1, 2) > 0) {
                    throw std::invalid_argument("Expected guidance in [1, 100]");
                }
            } else if (key == "--output") {
                q.output = v;
            } else if (key == "--image" && edit) {
                q.images.emplace_back(v);
            } else if (key == "--noise-f32") {
                q.noise_f32 = v;
            } else if (key == "--reference-resolution" && edit) {
                q.reference_resolution = number<unsigned>(v);
            } else if (key == "--width") {
                q.width = number<unsigned>(v);
            } else if (key == "--height") {
                q.height = number<unsigned>(v);
            } else if (key == "--seed") {
                q.seed = number<uint64_t>(v);
            } else if (key == "--steps") {
                q.steps = number<unsigned>(v);
            } else if (key == "--sigmas") {
                for (;;) {
                    auto j = v.find(',');
                    const auto literal = v.substr(0, j);
                    const auto sigma = number<float>(literal);
                    if (!std::isfinite(sigma) || ks::decimal_order(literal, 0) < 0 ||
                        ks::decimal_order(literal, 1) > 0) {
                        throw std::invalid_argument("Expected sigma in [0, 1]");
                    }
                    q.sigmas.push_back(sigma);
                    if (j == std::string_view::npos) {
                        break;
                    }
                    v.remove_prefix(j + 1);
                }
            } else {
                throw std::invalid_argument(usage);
            }
        }
        std::signal(SIGINT, [](int) { image_interrupted = true; });
        auto take = [](auto result) {
            if (!result) {
                throw std::runtime_error(result.error().message);
            }
            return std::move(*result);
        };
        using namespace kernstride;
        const auto model = take(Model::open(argv[0], argv[3]));
        auto prepared = take(model.prepare(edit ? InferenceRequest(q) : InferenceRequest(ImageGenerationRequest(q))));
        auto permit = take(Runtime::admit(prepared));
        auto stream = take(Runtime::begin(prepared, std::move(permit)));
        for (;;) {
            if (image_interrupted) {
                stream.cancel();
            }
            auto event = boost::json::parse(take(stream.next())).as_object();
            if (event.at("type") == "image.completed") {
                std::cout << event.at("png").as_string().c_str() << '\n';
                return 0;
            }
            std::cerr << "Denoising " << event.at("completed") << "/" << event.at("total") << "\n";
        }
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return image_interrupted ? 130 : 1;
    }
}
