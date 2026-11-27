// ink_picture_reuse.h (MoMoE): the pictures of a prompt as spans of its expanded ids - where each starts, how many tokens,
// a hash of its pixels.  A picture's tokens are all image_pad, so two different pictures read as the same ids: a slot's
// cached prefix or prompt checkpoint is reused for a prompt with pictures only where every picture inside it is the same
// one (picture_spans_agree).  Rec: a picture with grid_h, grid_w, pixel_values and num_lm_tokens() (ink_vision.h ImageRec).
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ink2 {

struct ImgSpan {
    int start = 0, len = 0;
    uint64_t hash = 0;
    bool operator==(const ImgSpan& o) const noexcept { return start == o.start && len == o.len && hash == o.hash; }
};

template <class Rec>
inline uint64_t picture_hash(const Rec& r) noexcept {
    uint64_t h = 1469598103934665603ull;                                  // FNV-1a 64 over the grid and the pixels
    auto mix = [&h](const void* p, size_t n) {
        const unsigned char* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    };
    mix(&r.grid_h, sizeof r.grid_h);
    mix(&r.grid_w, sizeof r.grid_w);
    mix(r.pixel_values.data(), r.pixel_values.size() * sizeof(float));
    return h;
}

// img_idx: per expanded id, its row of picture embeddings or -1 (expand_image_pads); recs: the pictures in prompt order
template <class Rec>
inline std::vector<ImgSpan> picture_spans(const std::vector<int32_t>& img_idx, const std::vector<Rec>& recs) {
    std::vector<ImgSpan> out;
    size_t k = 0;
    for (size_t i = 0; i < img_idx.size() && k < recs.size();) {
        if (img_idx[i] < 0) { ++i; continue; }
        ImgSpan sp;
        sp.start = static_cast<int>(i);
        sp.len = recs[k].num_lm_tokens();
        sp.hash = picture_hash(recs[k]);
        out.push_back(sp);
        i += static_cast<size_t>(sp.len);
        ++k;
    }
    return out;
}

// The pictures that start before `upto` are the same in both (the ids already agree up to there).
inline bool picture_spans_agree(const std::vector<ImgSpan>& cached, const std::vector<ImgSpan>& now, int upto) {
    std::vector<ImgSpan> a, b;
    for (const auto& x : cached) if (x.start < upto) a.push_back(x);
    for (const auto& x : now) if (x.start < upto) b.push_back(x);
    return a == b;
}

}  // namespace ink2
