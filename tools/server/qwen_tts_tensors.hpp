#pragma once
#include "native.hpp"
#include "../../src/metal/qwen/speech_layout.hpp"

namespace embedded {
using SpeechTensors = engine::gpu::SpeechLayout<ks::Error>;
}
