#pragma once
#include "nc_gguf.hpp"
#include <limits>

namespace strata::nemochonk {

// Only trunk output projections: no expert banks, embedding edits or MTP heads.
struct NcLoraAdapter {
    struct Pair {
        int k, n, rank;
        float scale;
        std::vector<float> a, b;
    };
    std::unordered_map<std::string, Pair> pairs;

    static bool matrix(const GgufTensorInfo* t) {
        return t && t->dims.size() >= 2 &&
               std::all_of(t->dims.begin() + 2, t->dims.end(), [](int64_t d){ return d == 1; });
    }

    static bool supported(const std::string& name) {
        if (name.compare(0, 4, "blk.") != 0) return false;
        auto dot = name.find_first_not_of("0123456789", 4);
        if (dot == 4 || dot == std::string::npos) return false;
        const auto suffix = name.substr(dot);
        return suffix == ".attn_output.weight" || suffix == ".ffn_down_shexp.weight" ||
               suffix == ".ffn_latent_up.weight";
    }

    bool load(const NcGgufDir& base, const std::string& path, float strength, std::string& err) {
        pairs.clear();
        if (path.empty()) return true;
        NcGgufDir src;
        if (!src.open(path, err)) return false;
        auto fail = [&](const std::string& why) { err = "LoRA: " + why; return false; };
        auto text = [&](const char* key) {
            const auto* v = src.get_meta(key);
            return v ? v->str : std::string{};
        };
        if (text("general.type") != "adapter" || text("adapter.type") != "lora" ||
            text("general.architecture") != "nemochonk")
            return fail("expected a NemoChonk GGUF LoRA adapter");
        const auto expected = text("hierophant.base_file");
        if (!expected.empty() && std::filesystem::path(expected).filename() !=
                                 std::filesystem::path(base.shard_paths().front()).filename())
            return fail("adapter requires base file " + expected);
        const auto* alpha_meta = src.get_meta("adapter.lora.alpha");
        const double alpha = alpha_meta ? alpha_meta->as_f64(-1) : 0;
        if (!std::isfinite(alpha) || alpha < 0 || !std::isfinite(strength))
            return fail("invalid alpha or strength");

        for (const auto& entry : src.tensors()) {
            const std::string& key = entry.first;
            if (key.size() < 7) return fail("unexpected tensor " + key);
            const auto suffix = key.substr(key.size() - 7);
            const auto name = key.substr(0, key.size() - 7);
            if (!supported(name) || (suffix != ".lora_a" && suffix != ".lora_b"))
                return fail("unsupported tensor " + key);
            if (suffix == ".lora_b") {
                if (!src.has(name + ".lora_a")) return fail("missing A for " + name);
                continue;
            }
            const auto* w = base.find(name);
            const auto* a = &entry.second;
            const auto* b = src.find(name + ".lora_b");
            if (!matrix(w) || !matrix(a) || !matrix(b) ||
                a->dims[0] != w->dims[0] || b->dims[1] != w->dims[1] ||
                a->dims[1] != b->dims[0] || a->dims[1] < 1 || a->dims[1] > 16 ||
                w->dims[0] > INT_MAX / 16 || w->dims[1] > INT_MAX / 16)
                return fail("missing or incompatible matrices (rank 1..16) for " + name);
            const int rank = int(a->dims[1]);
            const double scale = strength * (alpha > 0 ? alpha / rank : 1.0);
            if (std::abs(scale) > std::numeric_limits<float>::max()) return fail("scale overflow");
            Pair p{int(w->dims[0]), int(w->dims[1]), rank, float(scale), {}, {}};
            if (!src.read_tensor_f32(key, p.a, err) ||
                !src.read_tensor_f32(name + ".lora_b", p.b, err)) return false;
            auto finite = [](float x) { return std::isfinite(x); };
            if (!std::all_of(p.a.begin(), p.a.end(), finite) || !std::all_of(p.b.begin(), p.b.end(), finite))
                return fail("non-finite weights for " + name);
            pairs.emplace(name, std::move(p));
        }
        if (pairs.empty()) return fail("no projection pairs");
        auto* sites = src.get_meta("hierophant.sites");
        if (sites && sites->as_i64(-1) != int64_t(pairs.size())) return fail("incomplete Hierophant adapter");
        std::fprintf(stderr, "[nc] LoRA: validated %zu pairs, alpha=%g, scale=%g, %s\n",
                     pairs.size(), alpha, strength, path.c_str());
        return true;
    }
};
} // namespace strata::nemochonk
