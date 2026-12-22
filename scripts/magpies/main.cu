#include "concourse.hpp"
#include "light.cuh"
#include "plumage.cuh"
#include "station.cuh"
#include <cstdio>
#include <png.h>
#include <string_view>

using Byte = unsigned char;
constexpr int bytesPerFrame = 1024 * 640 * 3;

void loadStation(Byte* photo) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_file(&image, "originals/dusk-station.png"))
        throw std::runtime_error(image.message);
    if (image.width != 736 || image.height != 981) {
        png_image_free(&image);
        throw std::runtime_error("Station geometry requires the original 736 × 981 photo");
    }
    image.format = PNG_FORMAT_BGR;
    std::vector<Byte> pixels(PNG_IMAGE_SIZE(image));
    if (!png_image_finish_read(&image, nullptr, pixels.data(), 0, nullptr))
        throw std::runtime_error(image.message);
    cleanStation(pixels);
    check(cudaMemcpy(photo, pixels.data(), pixels.size(), cudaMemcpyHostToDevice));
}

struct Scene {
    Device<Byte> photo{736 * 981 * 3}, base{bytesPerFrame}, plate{bytesPerFrame};
    Device<Byte> lit{bytesPerFrame}, output{bytesPerFrame};
    Device<uchar4> shutter{3 * plumage::pixels};
    Station station;
    Plumage feathers;
    air::Wind wind;

    Scene() { loadStation(photo.data()); }

    void frame(double t, Byte* pixels, bool halfRate, bool locked) {
        float* fluid = wind.step(flight::flock(t, halfRate), t);
        for (int i = 0; i < 3; ++i) {
            double sample = t + (i - 1) * .186 / flight::fps;
            feathers.draw(flight::flock(sample, halfRate), shutter.data() + i * plumage::pixels);
        }
        float top = station.draw(t, photo.data(), base.data(), plate.data(), locked);
        dim3 grid(64, 40), block(16, 16);
        float phase = t * 2 * flight::pi / flight::length;
        sweep<<<grid, block>>>(base.data(), lit.data(), phase, top, plate.data());
        check(cudaGetLastError());
        composite<<<grid, block>>>(lit.data(), fluid, shutter.data(), output.data(),
                                   t, (top - 56) / .71875f);
        check(cudaGetLastError());
        check(cudaMemcpy(pixels, output.data(), bytesPerFrame, cudaMemcpyDeviceToHost));
    }
};

int main(int argc, char** argv) try {
    std::string_view preset = argc > 1 ? argv[1] : "";
    bool locked = preset == "--locked";
    bool halfRate = locked || preset == "--half-rate";
    if (argc > 2 || (argc == 2 && !halfRate))
        throw std::invalid_argument("Usage: magpies [--half-rate | --locked]");
    Scene scene;
    std::vector<Byte> pixels(bytesPerFrame);
    for (int i = 0; i < std::lround(flight::length * flight::fps); ++i) {
        scene.frame(double(i) / flight::fps, pixels.data(), halfRate, locked);
        if (std::fwrite(pixels.data(), 1, pixels.size(), stdout) != pixels.size())
            throw std::runtime_error("Could not write frame");
    }
    return std::fflush(stdout) == 0 ? 0 : 1;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Magpies failed: %s\n", error.what());
    return 1;
}
