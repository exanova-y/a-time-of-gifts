#include "flock.hpp"
#include "view.cuh"
#include "../magpies/plumage.cuh"
#include <cstdio>
#include <fstream>
#include <string>

using namespace aerial;
constexpr int bytes = pixels*3, fps = 24, landscapes = 744;
// The first wingbeat meets the downbeat at 153.125 s of the recording.
constexpr int depart = 652, takeoff = 698, total = takeoff+279;

// Remove the tilted plane from the depth estimate. The rest is the shape of the hills.
std::vector<float> loadRelief() {
    std::vector<float> near(pixels);
    std::ifstream file(".dusk/aerial/near", std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(near.data()), pixels*sizeof(float)))
        throw std::runtime_error("Run scripts/aerial/depth.py first");
    double x = 0, y = 0, xx = 0, xy = 0;
    auto plane = [](int i) { return sinf(tilt) + cosf(tilt)*(i/width-height/2)/focal; };
    for (int i = 0; i < pixels; ++i) {
        double a = near[i], b = plane(i);
        x += a; y += b; xx += a*a; xy += a*b;
    }
    double slope = (pixels*xy-x*y)/(pixels*xx-x*x), offset = (y-slope*x)/pixels;
    for (int i = 0; i < pixels; ++i) near[i] = std::clamp(.9*(slope*near[i]+offset-plane(i)), -.03, .12);
    return near;
}

template <typename T> void upload(Device<T>& to, const std::vector<T>& from) {
    check(cudaMemcpy(to.data(), from.data(), from.size()*sizeof(T), cudaMemcpyHostToDevice));
}

struct Film {
    FILE* file;
    int index = -1;
    std::vector<Byte> host = std::vector<Byte>(bytes);
    Device<Byte> image[2] = {Device<Byte>{bytes}, Device<Byte>{bytes}};

    explicit Film(const char* path) : file(std::fopen(path,"rb")) {
        if (!file) throw std::runtime_error("Could not open the landscapes");
    }
    ~Film() { std::fclose(file); }
    void seek(int n) {
        while (index < n) {
            if (std::fread(host.data(),1,bytes,file) != bytes) throw std::runtime_error("The landscapes end early");
            upload(image[++index%2], host);
        }
    }
};

struct Studio {
    Device<float> relief{pixels}, reach{pixels};
    Device<float4> marks{span*span/2};
    Device<float3> image{pixels};
    Device<uchar4> shutter{3*plumage::pixels};
    Device<Byte> out{bytes};
    Plumage feathers;
    Camera stage = circle((takeoff-depart)/float(fps)+5);

    Studio() {
        upload(relief, loadRelief());
        upload(marks, strokes());
    }

    void frame(int n, Film& film, std::vector<Byte>& result) {
        float time = (n-depart)/float(fps);
        // Let the painted weather run on past its last frame, ever more slowly.
        float rest = landscapes-2-depart, position = depart + rest*(1-expf(-(n-depart)/rest));
        film.seek(int(position)+1);
        Scene scene{film.image[int(position)%2].data(), film.image[(int(position)+1)%2].data(),
                    position-int(position), relief.data(), marks.data(), {time, ramp(0,4.2f,time)}};
        Camera cam = circle(time);
        dim3 grid(width/16,height/16), block(16,16);
        backdrop<<<grid,block>>>(scene, cam, image.data(), reach.data());
        float far = 40;
        double t = double(n-takeoff)/fps;
        auto exposure = [&](int i) { return flock(t+(i-1)*.11/fps, stage, cam); };
        // Birds already on the wing reach the frame while the camera is still turning.
        Flock flocks[] = {exposure(0),exposure(1),exposure(2)};
        for (int k = 0; k < int(flocks[1].size()); ++k) {
            const auto& squad = flocks[1][k];
            if (squad.birds.empty()) continue;
            march<<<grid,block>>>(scene, cam, squad.distance, far, reach.data(), image.data());
            for (int i = 0; i < 3; ++i) feathers.draw(flocks[i][k].birds, shutter.data()+i*plumage::pixels);
            perch<<<grid,block>>>(shutter.data(), squad.distance, scene.air.cover, image.data());
            far = squad.distance;
        }
        march<<<grid,block>>>(scene, cam, .12f, far, reach.data(), image.data());
        expose<<<grid,block>>>(image.data(), out.data());
        check(cudaGetLastError());
        check(cudaMemcpy(result.data(), out.data(), bytes, cudaMemcpyDeviceToHost));
    }
};

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("Usage: aerial LANDSCAPES (raw bgr24)");
    Film film(argv[1]);
    Studio studio;
    std::vector<Byte> pixels(bytes);
    for (int n = 0; n < total; ++n) {
        if (n <= depart) {
            film.seek(n);
            pixels = film.host;
        } else {
            studio.frame(n, film, pixels);
        }
        if (std::fwrite(pixels.data(),1,bytes,stdout) != bytes) throw std::runtime_error("Encoder stopped");
    }
    film.seek(landscapes-1);
    return std::fflush(stdout) == 0 ? 0 : 1;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Aerial failed: %s\n", error.what());
    return 1;
}
