// MoMoE: a slot's cached prefix is reused for a prompt with pictures only where the pictures inside it are the same
// (ink_vision.h picture_spans / picture_spans_agree).  No GPU, no model.
#include "../../src/inkling2/ink_picture_reuse.h"
#include <cstdio>
#include <string>

using namespace ink2;

struct Pic {
    int grid_h = 0, grid_w = 0;
    std::vector<float> pixel_values;
    int num_lm_tokens() const { return grid_h * grid_w; }
};


static int fails = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++fails; } } while (0)

static Pic pic(int gh, int gw, float v) {
    Pic r;
    r.grid_h = gh; r.grid_w = gw;
    r.pixel_values.assign(static_cast<size_t>(gh * gw) * 40 * 40 * 3, v);
    return r;
}

int main() {
    const int PAD = 200054;
    auto expand = [&](const std::vector<int32_t>& ids, const std::vector<Pic>& recs, std::vector<int32_t>& out, std::vector<int32_t>& idx, std::string&) {
        out.clear(); idx.clear(); size_t k = 0; int32_t row = 0;
        for (int32_t t : ids) { if (t != PAD) { out.push_back(t); idx.push_back(-1); } else { for (int i = 0; i < recs[k].num_lm_tokens(); ++i) { out.push_back(PAD); idx.push_back(row++); } ++k; } }
        return true;
    };
    std::vector<Pic> a = {pic(2, 3, 0.25f)}, b = {pic(2, 3, 0.5f)}, two = {pic(2, 3, 0.25f), pic(1, 2, 0.75f)};
    std::vector<int32_t> ids = {1, 2, PAD, 3, 4}, ids2 = {1, 2, PAD, 3, PAD, 5};
    std::vector<int32_t> out, idx, out_b, idx_b, out2, idx2;
    std::string err;
    CHECK(expand(ids, a, out, idx, err));
    CHECK(expand(ids, b, out_b, idx_b, err));
    CHECK(expand(ids2, two, out2, idx2, err));
    auto sa = picture_spans(idx, a), sb = picture_spans(idx_b, b), s2 = picture_spans(idx2, two);
    CHECK(sa.size() == 1 && sa[0].start == 2 && sa[0].len == 6);
    CHECK(s2.size() == 2 && s2[1].start == 9 && s2[1].len == 2);
    CHECK(out == out_b);                                       // the ids alone cannot tell the two pictures apart
    CHECK(!picture_spans_agree(sa, sb, static_cast<int>(out.size())));   // ... the spans can
    CHECK(picture_spans_agree(sa, sa, static_cast<int>(out.size())));
    CHECK(picture_spans_agree(sa, sb, 2));                     // a prefix that ends before the picture: text only
    CHECK(picture_spans_agree(sa, s2, 9));                     // the next turn adds a second picture after the reused part
    CHECK(!picture_spans_agree(sa, s2, 11));
    CHECK(picture_spans_agree({}, {}, 100));                   // text prompts as before
    if (fails == 0) std::printf("ink_picture_reuse_test: ok\n");
    return fails ? 1 : 0;
}
