#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "bridge.cuh"
#include "keep.cuh"
#include "paint.cuh"
#include "water.cuh"

namespace journey {
using Byte = unsigned char;
constexpr int bytes = 1024 * 640 * 3, fps = 24, end = 1161;
enum Shot { London, Dordrecht, Tiel, Koblenz, Danube, Platform, Budapest };

struct Cue {
    const char* title;
    const char* file;
    int center, radius;
    int stride = bytes;
    int frames = 1;
};

// Centers mark piano attacks. The station's fades fit within its original
// footage so the wing phase stays locked to the performance at 153.125 s.
constexpr Cue shots[] = {
    {"01 London", "london", 0, 0},
    {"02 Towards Dordrecht", "quay", 139, 29},
    {"03 Beyond Tiel", "meadow", 280, 30, bytes, 102},
    {"04 Beyond Koblenz", "keep", 419, 30, 1080*1326*3},
    {"05 The Danube valley", "valley", 557, 30, bytes, 134},
    {"06 Platform reverie", "magpies", 720, 23, bytes, 279},
    {"07 Budapest, imagined", "bridge", 953, 23, 1080*1157*3}
};
constexpr int count = std::size(shots);

void chapters(const std::string& folder) {
    std::ofstream file(folder + "/chapters");
    file << ";FFMETADATA1\ntitle=A Time of Gifts\n";
    for (int i = 0; i < count; ++i) {
        file << "[CHAPTER]\nTIMEBASE=1/24\nSTART=" << shots[i].center
             << "\nEND=" << (i+1 == count ? end : shots[i+1].center)
             << "\ntitle=" << shots[i].title << "\n";
    }
    if (!file) throw std::runtime_error("Could not write chapter marks");
}

__global__ void interpolate(const Byte* first, const Byte* second, Byte* out, float weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = first[i] + (second[i] - first[i]) * weight + .5f;
}

struct Source {
    std::ifstream file;
    std::vector<Byte> host;
    Device<Byte> image{1080*1326*3}, next{bytes}, frame{bytes};
    int loaded = -1, index = -1;

    void open(int shot, const std::string& folder) {
        index = shot;
        loaded = -1;
        const auto& cue = shots[index];
        host.resize(cue.stride);
        file = std::ifstream(folder + "/" + cue.file, std::ios::binary | std::ios::ate);
        if (file.tellg() != std::streamoff(cue.frames) * cue.stride)
            throw std::runtime_error(std::string("Check source dimensions for ") + cue.title);
        file.seekg(0);
    }

    void read(Byte* dst) {
        if (!file.read(reinterpret_cast<char*>(host.data()), host.size()))
            throw std::runtime_error(std::string("Could not read ") + shots[index].title);
        check(cudaMemcpy(dst, host.data(), host.size(), cudaMemcpyHostToDevice));
    }

    const Byte* footage(double position) {
        int last = shots[index].frames - 1;
        while (loaded < int(position)) {
            if (loaded < 0) read(image.data());
            else check(cudaMemcpy(image.data(),next.data(),bytes,cudaMemcpyDeviceToDevice));
            if (++loaded < last) read(next.data());
        }
        if (position == loaded) return image.data();
        interpolate<<<bytes/256,256>>>(image.data(),next.data(),frame.data(),position-loaded);
        return frame.data();
    }

    const Byte* draw(int i, int n, const std::string& folder) {
        if (i != index) open(i, folder);
        int start = shots[i].center - shots[i].radius;
        int stop = i+1 == count ? end : shots[i+1].center + shots[i+1].radius;
        float t = float(n-start)/fps;
        double p = double(n-start)/(stop-start);
        if (i == Platform) return footage(std::min(n-start, shots[i].frames-1));
        if (i == Tiel || i == Danube) return footage(p * (shots[i].frames-1));
        const Byte* src = footage(0);
        if (i == London || i == Dordrecht) water::draw(i==London, src, frame.data(), t, p);
        if (i == Koblenz) keep::draw<<<dim3(64,40),dim3(16,16)>>>(src, frame.data(), t, p);
        if (i == Budapest) bridge::draw(src, frame.data(), t, p);
        check(cudaGetLastError());
        return frame.data();
    }
};

void render(const std::string& folder) {
    Source slot[2];
    paint::Wash wash;
    Device<Byte> mix{bytes};
    std::vector<Byte> pixels(bytes);
    int i = 0;
    for (int n = 0; n < end; ++n) {
        if (i+1 < count && n >= shots[i+1].center + shots[i+1].radius) ++i;
        auto* result = slot[i%2].draw(i, n, folder);
        if (i+1 < count && n >= shots[i+1].center - shots[i+1].radius) {
            auto& cue = shots[i+1];
            float p = .5f + .5f*(n-cue.center)/cue.radius;
            auto* incoming = slot[(i+1)%2].draw(i+1, n, folder);
            wash.apply(i+1, result, incoming, mix.data(), p);
            check(cudaGetLastError());
            result = mix.data();
        }
        check(cudaMemcpy(pixels.data(),result,bytes,cudaMemcpyDeviceToHost));
        if (std::fwrite(pixels.data(),1,bytes,stdout) != bytes)
            throw std::runtime_error("Encoder stopped");
    }
}
} // namespace journey

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("Expected the path to the decoded shots");
    journey::chapters(argv[1]);
    journey::render(argv[1]);
    return std::fflush(stdout) == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Journey failed: %s\n", e.what());
    return 1;
}
