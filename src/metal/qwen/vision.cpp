#include "vision.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <fcntl.h>
#include <set>
#include <sys/mman.h>
#include <unistd.h>
#include "../tensor_vit.hpp"
#include "kernstride/json.hpp"
#include "kernstride/mapped_file.hpp"
namespace engine::gpu {
namespace {
    json::Value header(std::span<const std::byte> bytes) {
        return json::parse({reinterpret_cast<const char*>(bytes.data()), bytes.size()}).value();
    }
    unsigned checkedRows(const VisionInput& v) {
        ensure(v.h && v.w && !(v.h % 2) && !(v.w % 2) && uint64_t(v.h) * v.w <= 4096, "Invalid patch grid");
        return v.h * v.w;
    }
    // The media process and the resident process never share object handles.
    // Each maps the same private file for the duration of its command buffer.
    struct PatchMapping {
        void* data;
        size_t length;
        std::string pending;
        PatchMapping(const VisionInput& v, bool write) : pending(write ? v.file : "") {
            const size_t page = getpagesize(), bytes = size_t(checkedRows(v)) * 1536 * 2;
            length = (bytes + page - 1) / page * page;
            auto fd = open(v.file.c_str(), O_NOFOLLOW | (write ? O_CREAT | O_EXCL | O_RDWR : O_RDONLY), 0600);
            ensure(fd >= 0, "Patch open");
            bool ok = write ? ftruncate(fd, length) == 0 : lseek(fd, 0, SEEK_END) == off_t(length);
            data = ok ? mmap(nullptr, length, PROT_READ | PROT_WRITE, write ? MAP_SHARED : MAP_PRIVATE, fd, 0)
                      : MAP_FAILED;
            close(fd);
            if (data == MAP_FAILED && write)
                unlink(v.file.c_str());
            ensure(data != MAP_FAILED, "Patch mapping");
        }
        PatchMapping(const PatchMapping&) = delete;
        ~PatchMapping() {
            munmap(data, length);
            if (!pending.empty())
                unlink(pending.c_str());
        }
        Buffer bind(VisionTensor& t) {
            auto b = NS::TransferPtr(budgeted_buffer<BudgetFailure::signal>(t.device.get(), length, [&] {
                return t.device->newBuffer(data, length, MTL::ResourceStorageModeShared, nullptr);
            }));
            ensure(b.get(), "Metal patch mapping");
            return b;
        }
    };
} // namespace
struct PatchEncoder::Impl : VisionTensor {
    const uint64_t baseline = device->currentAllocatedSize();
    uint64_t limit, peak = 0;
    int lock;
    Impl(uint64_t bytes, int fd) : limit(bytes), lock(fd) {}
    // IOSurface and NoCopy resources need not appear in the driver counter.
    // Count distinct live resources as well, without adding them twice.
    void check(uint64_t resources) {
        const uint64_t current = device->currentAllocatedSize();
        peak = std::max({peak, resources, current - std::min(current, baseline)});
        if (peak > limit) throw DeviceLimit{};
    }
    void report(const char* stage, unsigned rows) {
        check(0);
        if (std::getenv("KS_VISION_AUDIT"))
            std::fprintf(stderr, "vision stage=%s groups=1 patches=%u gpu_ms=%.6f workspace_peak_bytes=%llu\n",
                         stage, rows, gpu_ms, (unsigned long long)peak);
    }
};
PatchEncoder::PatchEncoder(uint64_t limit, int lock) : impl(std::make_unique<Impl>(limit, lock)) {
}
PatchEncoder::~PatchEncoder() = default;
void* PatchEncoder::device() const {
    return impl->device.get();
}
std::array<unsigned, 4> PatchEncoder::statistics(void* texture) {
    auto image = static_cast<MTL::Texture*>(texture);
    ensure(image, "Statistics texture");
    const auto bytes = image->allocatedSize();
    impl->check(bytes + 4 * sizeof(unsigned));
    auto out = impl->buffer(4 * sizeof(unsigned));
    impl->check(bytes + out->allocatedSize());
    runtime::DeviceTurn turn(impl->lock);
    auto counts = impl->image_statistics(image, out);
    impl->report("preview", 0);
    return counts;
}
void PatchEncoder::encode(const VisionInput& v, void* first, void* second) {
    PatchMapping output(v, true);
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto a = static_cast<MTL::Texture*>(first), b = static_cast<MTL::Texture*>(second);
    ensure(a && b && a->width() == b->width() && a->height() == b->height(), "Texture pair");
    const auto textures = a->allocatedSize() + (a == b ? 0 : b->allocatedSize());
    impl->check(textures + output.length);
    auto mapped = output.bind(*impl);
    impl->check(textures + std::max<size_t>(output.length, mapped->allocatedSize()));
    runtime::DeviceTurn turn(impl->lock);
    impl->begin();
    impl->run("patches",
              {mapped},
              {unsigned(a->width()), unsigned(a->height()), v.w * 16, v.h * 16},
              checkedRows(v) * 512,
              128,
              0,
              0,
              {a, b});
    impl->finish();
    impl->report("patch", checkedRows(v));
    output.pending.clear();
}
struct VisionEncoder::Impl : ImageTensor {
    ViTConfig<0> config{"", {PatchOrder::CTHW, PatchOrder::THWC}, 2048, {}};
    struct Weight {
        View view;
        std::vector<uint64_t> shape;
    };
    std::map<std::string, Weight> weights;
    explicit Impl(const std::string& directory) {
        const std::filesystem::path root(directory);
        auto index = MappedFile::open(root / "model.safetensors.index.json").value();
        const auto manifest = header(index->slice(0, index->size()));
        const auto& names = manifest.at("weight_map").object();
        const bool official = names.contains("model.visual.patch_embed.proj.weight");
        ensure(official || names.contains("vision_tower.patch_embed.proj.weight"), "Missing patch weights");
        config.prefix = official ? "model.visual." : "vision_tower.";
        const auto other = official ? "vision_tower." : "model.visual.";
        config.layout.source = official ? PatchOrder::CTHW : PatchOrder::THWC;
        std::set<std::string> files;
        for (const auto& [name, file] : names) {
            ensure(!name.starts_with(other), "Mixed vision weight namespaces");
            if (name.starts_with(config.prefix)) {
                files.emplace(file.string());
            }
        }
        for (const auto& file : files) {
            ensure(std::filesystem::path(file).filename() == file, "Invalid shard name");
            auto data = MappedFile::open(root / file).value();
            uint64_t len;
            std::memcpy(&len, data->slice(0, 8).data(), 8);
            ensure(len <= data->size() - 8, "Invalid tensor header");
            const auto shard = header(data->slice(8, len));
            for (const auto& [name, item] : shard.object()) {
                if (!name.starts_with(config.prefix)) {
                    continue;
                }
                ensure(names.at(name).string() == file, "Invalid vision index");
                const auto& offsets = item.at("data_offsets").array();
                ensure(item.at("dtype").string() == "BF16" && offsets.size() == 2, "Expected BF16 vision tensor");
                auto lo = offsets[0].u64(), hi = offsets[1].u64();
                ensure(hi > lo && !(lo % 2) && !(hi % 2) && hi <= data->size() - 8 - len && hi - lo <= 64 * 1024 * 1024,
                       "Vision tensor extent");
                const bool patch = name == config.prefix + "patch_embed.proj.weight";
                std::vector<uint64_t> dims;
                auto remaining = (hi - lo) / 2;
                for (auto& dim : item.at("shape").array()) {
                    auto d = dim.u64();
                    ensure(d && remaining % d == 0, "Vision tensor shape");
                    remaining /= d;
                    dims.push_back(d);
                }
                ensure(remaining == 1, "Vision tensor size");
                auto src = data->slice(8 + len + lo, hi - lo);
                View view;
                if (patch) {
                    ensure(dims == PatchLayout::shape(config.layout.source), "Patch layout");
                    view = {std::make_shared<Buffer>(buffer(hi - lo))};
                    config.layout.pack(src, {static_cast<uint16_t*>(view->contents()), size_t(hi - lo) / 2});
                    dims = PatchLayout::shape(config.layout.raster);
                } else {
                    view = upload(src.data(), src.size());
                }
                ensure(weights.emplace(name, Weight{view, std::move(dims)}).second, "Duplicate vision tensor");
            }
        }
        ensure(weights.size() == 333, "Incomplete Qwen4 vision tower");
    }
    View get(const std::string& key, const std::vector<uint64_t>& shape) const {
        auto it = weights.find(key);
        ensure(it != weights.end() && it->second.shape == shape, "Vision tensor shape");
        return it->second.view;
    }
    ProjectionWeight projection(const std::string& key, unsigned k, unsigned n) const {
        return {get(key + ".weight", {n, k})};
    }
    void execute(std::span<const VisionInput> inputs, std::vector<std::vector<float>>& result) {
        std::vector<std::unique_ptr<PatchMapping>> mappings;
        std::vector<PatchGrid> grids;
        for (const auto& v : inputs) {
            auto& mapping = mappings.emplace_back(std::make_unique<PatchMapping>(v, false));
            grids.push_back({mapping->bind(*this), v.w, v.h, PatchOrder::THWC});
        }
        auto features = encode_vit(*this, *this, config, grids);
        auto out = static_cast<const uint16_t*>(features[0]->contents());
        for (const auto& v : inputs) {
            auto& data = result.emplace_back(v.h * v.w / 4 * config.output);
            for (auto& a : data) {
                a = std::bit_cast<float>(uint32_t(*out++) << 16);
            }
        }
        features = {};
        arena->clear(); // A resident worker may encounter many different grid sizes.
    }
};
VisionEncoder::VisionEncoder(const std::string& directory) : impl(std::make_unique<Impl>(directory)) {
}
VisionEncoder::~VisionEncoder() = default;
std::vector<std::vector<float>> VisionEncoder::encode(std::span<const VisionInput> inputs) {
    std::vector<std::vector<float>> result;
    while (!inputs.empty()) {
        size_t count = 0;
        unsigned rows = 0;
        while (count < inputs.size() && rows + checkedRows(inputs[count]) <= 4096) {
            rows += inputs[count].h * inputs[count].w;
            ++count;
        }
        // The ledger checks the actual allocations, including padding, while
        // other slots may be allocating. Retry only a pre-submit budget denial.
        for (;;) {
            const auto before = impl->device->currentAllocatedSize();
            impl->metal_sampled_peak_bytes = 0;
            try {
                impl->execute(inputs.first(count), result);
                if (std::getenv("KS_VISION_AUDIT")) {
                    const auto peak = impl->metal_sampled_peak_bytes;
                    std::fprintf(stderr, "vision stage=vit groups=%zu patches=%u gpu_ms=%.6f workspace_peak_bytes=%llu\n",
                                 count, rows, impl->gpu_ms, (unsigned long long)(peak - std::min<uint64_t>(peak, before)));
                }
                break;
            }
            catch (const DeviceBudgetExceeded&) {
                // All grid mappings and the unsubmitted command buffer have
                // unwound. Drop arena leases before measuring the next attempt.
                impl->commands = nullptr;
                impl->arena->clear();
                if (count == 1) throw;
                auto& memory = runtime::memory;
                memory.sample();
                {
                    runtime::WorkerMemory::Lease ledger(memory, 0);
                    memory.data->workers[memory.slot].record_denial(0);
                }
                if (std::getenv("KS_VISION_AUDIT"))
                    std::fprintf(stderr, "vision split groups=%zu patches=%u reason=device_budget\n", count, rows);
                const auto smaller = (count + 1) / 2;
                while (count > smaller) rows -= checkedRows(inputs[--count]);
            }
        }
        inputs = inputs.subspan(count);
    }
    return result;
}
} // namespace engine::gpu
