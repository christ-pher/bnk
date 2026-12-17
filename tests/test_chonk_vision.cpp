// test_chonk_vision MMPROJ IMAGE.rgb H W OUT.bin
// Encodes one image with Mistral 5 Nano's vision encoder (projector nemochonk) and writes the merged cells'
// embeddings (float32 [cells][out_dim], row-major over the merged grid, the row markers left out) for
// tools/chonk_vision_ref.py's comparison.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "vision/vision.h"

using namespace bnk;

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: test_chonk_vision MMPROJ IMAGE.rgb H W OUT.bin\n");
        return 1;
    }
    const int H = atoi(argv[3]), W = atoi(argv[4]);
    std::vector<uint8_t> rgb((size_t) H * W * 3);
    FILE * f = fopen(argv[2], "rb");
    if (!f || fread(rgb.data(), 1, rgb.size(), f) != rgb.size()) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
    fclose(f);
    VisionEncoder enc;
    enc.load(argv[1], 0, nullptr, true);
    const VisionConfig & c = enc.cfg();
    enc.set_markers(std::vector<float>((size_t) 2 * c.out_dim, 0.f));
    int gh, gw;
    c.grid(H, W, &gh, &gw);
    std::vector<float> span((size_t) c.cells(H, W) * c.out_dim);
    enc.encode(rgb.data(), H, W, span.data());
    enc.encode(rgb.data(), H, W, span.data());   // a second time: the timing without first-use costs
    printf("encoded %dx%d: %d x %d cells, %.1f ms (two encodes)\n", H, W, gh, gw, enc.ms);
    f = fopen(argv[5], "wb");
    for (int r = 0; r < gh; ++r) fwrite(span.data() + (size_t) r * (gw + 1) * c.out_dim, 4, (size_t) gw * c.out_dim, f);
    fclose(f);
    return 0;
}
