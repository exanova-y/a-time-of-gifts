#include "../magpies/device.cuh"
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using Byte = unsigned char;
constexpr int width = 1024, height = 640, bytes = width * height * 3;
constexpr int landscapes = 744, flight = 279;
// The flight keeps the frame that puts its first wingbeat on 153.125 s.
constexpr int takeoff = 698, total = takeoff + flight;
// The turn settles on the second piano phrase, as the first birds cross the hall.
constexpr int depart = 662, settle = 745;
constexpr float gap = 160, travel = width + gap;

__host__ __device__ float ease(float x) {
    x = fminf(1, fmaxf(0, x));
    return x * x * x * (x * (6 * x - 15) + 10);
}

// Canvas position of the left edge: the station starts at 0, the valley at `travel`.
__host__ __device__ float heading(float n) { return travel * (1 - ease((n - depart) / (settle - depart))); }

__device__ float3 sample(const Byte* image, float x, int y) {
    x = fminf(width - 1.001f, fmaxf(0, x));
    int i = x;
    float f = x - i;
    const Byte* p = image + 3 * (y * width + i);
    return make_float3(p[0] + f * (p[3] - p[0]), p[1] + f * (p[4] - p[1]), p[2] + f * (p[5] - p[2]));
}

__device__ float hash(int x, int y) {
    unsigned h = x * 374761393u + y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return ((h ^ (h >> 16)) & 0xffff) / 65535.f;
}

__device__ float noise(float x, float y) {
    int i = floorf(x), j = floorf(y);
    float u = ease(x - i), v = ease(y - j);
    float a = hash(i, j) + u * (hash(i + 1, j) - hash(i, j));
    float b = hash(i, j + 1) + u * (hash(i + 1, j + 1) - hash(i, j + 1));
    return a + v * (b - a);
}

// The valley's sunlit right side, set beyond its left edge, carries the slope towards the hall.
__device__ float3 slopes(const Byte* valley, float x, int y, float onset) {
    constexpr float offset = 860, overlap = width - offset;
    float mix = 1 - onset * (1 - ease(x / overlap));
    float3 a = sample(valley, x + offset, y), b = sample(valley, x, y);
    return make_float3(a.x + mix * (b.x - a.x), a.y + mix * (b.y - a.y), a.z + mix * (b.z - a.z));
}

__global__ void turn(const Byte* valley, const Byte* station, Byte* out, float n) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    constexpr int shutter = 24;
    float from = heading(n - .25f), to = heading(n + .25f);
    float onset = ease((n - depart) / 8), dawn = ease((n - depart) / 26);
    // The join slides off the hall's right edge before the camera stops.
    float join = width - 270 + 370 * ease((n - 718) / (settle - 718));
    float3 sum = make_float3(0, 0, 0);
    for (int i = 0; i < shutter; ++i) {
        float c = x + from + (to - from) * (i + .5f) / shutter;
        // Long slanted marks break up the join so it reads as paint.
        float mark = noise(c / 130 + y / 210.f, y / 34.f - c / 260) - .5f;
        mark += .5f * (noise(c / 46, y / 11.f) - .5f);
        float mix = ease((c - join + 90 * mark) / 260);
        // Fold the few columns past the hall's edge that show through the join.
        float hall = c < width ? c : 2 * width - c;
        float3 a = sample(station, hall, y), b = slopes(valley, c - travel, y, onset);
        // Sunlight from the hall reaches the nearest slopes before the hall appears.
        float glow = .5f * dawn * __expf(-fmaxf(0, c - width) / 330);
        b.x += glow * (150 - b.x) * .55f;
        b.y += glow * (205 - b.y) * .8f;
        b.z += glow * (250 - b.z);
        sum.x += a.x + mix * (b.x - a.x);
        sum.y += a.y + mix * (b.y - a.y);
        sum.z += a.z + mix * (b.z - a.z);
    }
    Byte* p = out + 3 * (y * width + x);
    p[0] = sum.x / shutter + .5f;
    p[1] = sum.y / shutter + .5f;
    p[2] = sum.z / shutter + .5f;
}

struct Clip {
    FILE* file;
    std::vector<Byte> host = std::vector<Byte>(bytes);
    Device<Byte> image{bytes};

    explicit Clip(const char* path) : file(std::fopen(path, "rb")) {
        if (!file) throw std::runtime_error(std::string("Could not open ") + path);
    }
    ~Clip() { std::fclose(file); }
    void next() {
        if (std::fread(host.data(), 1, bytes, file) != bytes) throw std::runtime_error("A source clip is short");
        check(cudaMemcpy(image.data(), host.data(), bytes, cudaMemcpyHostToDevice));
    }
};

int main(int argc, char** argv) try {
    if (argc != 3) throw std::invalid_argument("Usage: pan LANDSCAPES MAGPIES (raw bgr24)");
    Clip valley(argv[1]), station(argv[2]);
    Device<Byte> view{bytes};
    std::vector<Byte> pixels(bytes);
    station.next();
    for (int n = 0; n < total; ++n) {
        if (n < landscapes) valley.next();
        if (n > takeoff) station.next();
        const auto* frame = n <= depart ? valley.host.data() : station.host.data();
        if (n > depart && n < settle) {
            turn<<<dim3(64, 40), dim3(16, 16)>>>(valley.image.data(), station.image.data(), view.data(), n);
            check(cudaGetLastError());
            check(cudaMemcpy(pixels.data(), view.data(), bytes, cudaMemcpyDeviceToHost));
            frame = pixels.data();
        }
        if (std::fwrite(frame, 1, bytes, stdout) != bytes) throw std::runtime_error("Encoder stopped");
    }
    return std::fflush(stdout) == 0 ? 0 : 1;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Pan failed: %s\n", error.what());
    return 1;
}
