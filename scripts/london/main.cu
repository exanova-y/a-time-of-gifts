#include "../magpies/device.cuh"
#include "thames.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using london::Byte;
constexpr int pixels = 1024*640, field = 512*320, samples = 120, frames = 168;

template<class T> std::vector<T> readArray(const char* name, int count) {
    std::string path = std::string(".dusk/london/") + name;
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != std::streamoff(count*sizeof(T)))
        throw std::runtime_error("Missing or incomplete " + path);
    std::vector<T> data(count);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(data.data()), count*sizeof(T)))
        throw std::runtime_error("Cannot read " + path);
    return data;
}

template<class T> void upload(const char* name, Device<T>& target, int count) {
    auto data = readArray<T>(name, count);
    check(cudaMemcpy(target.data(), data.data(), count*sizeof(T), cudaMemcpyHostToDevice));
}

london::Frame sampleFrame(int i, const float4* flow, const float2* weather, london::Controls c) {
    float time = i * float(samples-1) / (frames-1);
    int j = std::min(int(time), samples-2);
    float f = time-j;
    float2 a = weather[j], b = weather[j+1];
    return {flow+j*field, flow+(j+1)*field, f, i/24.f,
            a.x+f*(b.x-a.x), a.y+f*(b.y-a.y), c};
}

void render(london::Controls controls) {
    Device<Byte> plate(pixels*3), oil(pixels*3), output(pixels*3);
    Device<float4> ground(pixels), flow(samples*field);
    upload("plate", plate, pixels*3);
    upload("surface", ground, pixels);
    upload("fields", flow, samples*field);
    auto weather = readArray<float2>("weather", samples);
    dim3 grid(64,40), tile(16,16);
    Device<float4> river(controls.river ? pixels : 1);
    if (controls.river) stream::clear<<<grid,tile>>>(plate.data(),ground.data());
    pigment::paint<<<grid,tile>>>(plate.data(), ground.data(), oil.data());
    check(cudaGetLastError());
    std::vector<Byte> bgr(pixels*3);
    for (int i=0; i<frames; ++i) {
        auto frame = sampleFrame(i, flow.data(), weather.data(), controls);
        if (controls.river) {
            float m = controls.motion;
            stream::light<<<grid,tile>>>(oil.data(),river.data(),frame.t*m,frame.gust*m);
            check(cudaGetLastError());
        }
        london::develop<<<grid,tile>>>(oil.data(), ground.data(), output.data(), frame, river.data());
        check(cudaGetLastError());
        check(cudaMemcpy(bgr.data(), output.data(), bgr.size(), cudaMemcpyDeviceToHost));
        if (fwrite(bgr.data(), 1, bgr.size(), stdout) != bgr.size())
            throw std::runtime_error("Encoder stopped");
    }
}

float control(const std::string& arg) {
    size_t end;
    float value = std::stof(arg, &end);
    if (end != arg.size() || !(value >= 0 && value <= 1))
        throw std::invalid_argument("Expected a control between 0 and 1");
    return value;
}

int main(int argc, char** argv) {
    try {
        bool height = argc == 5 && std::string(argv[4]) == "--height";
        bool river = argc == 5 && std::string(argv[4]) == "--river";
        if (argc != 4 && !height && !river)
            throw std::invalid_argument("Usage: london camera motion light [--height | --river]");
        render({control(argv[1]), control(argv[2]), control(argv[3]), height, river});
    } catch (const std::exception& e) {
        fprintf(stderr, "London: %s\n", e.what());
        return 1;
    }
}
