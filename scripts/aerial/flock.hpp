#pragma once
#include "camera.cuh"
#include "../magpies/flight.hpp"
#include <array>
#include <vector>

// Study 50's flight, lifted off the screen and into the air over the valley.
namespace aerial {
constexpr float wingspan = .052f;

struct Squad {
    float distance = 0;
    std::vector<Pose> birds;
};
using Flock = std::array<Squad,5>;

struct Bird { flight::Path path; bool entering; float depth; };

inline float3 place(const Camera& stage, float x, float y, float z) { return stage.eye + stage.ray(x,y)*z; }

// Read the screen path as seen from a fixed stage, then photograph it with the moving camera.
inline Pose shoot(const Camera& stage, const Camera& cam, Pose a, Pose b, float z, float dz, double h) {
    float3 p = cam.project(place(stage,a.x,a.y,z)), q = cam.project(place(stage,b.x,b.y,z+dz*h));
    Pose bird = a;
    bird.x = p.x; bird.y = p.y;
    bird.vx = (q.x-p.x)/h; bird.vy = (q.y-p.y)/h;
    bird.size = focal*wingspan/p.z;
    float across = std::hypot(bird.vx,bird.vy)*p.z/focal;
    bird.reach = std::max(.55f, across/std::hypot(across,dz));
    // Seen from above, the far wing opens on the other side of the back.
    bird.bank = .92 + .42*a.bank;
    bird.shine = .30;
    return bird;
}

inline Flock flock(double t, const Camera& stage, const Camera& cam) {
    Flock squads;
    auto m = flight::motion(t,true);
    constexpr double h = 1./48;
    auto add = [&](int squad, float z, float dz, auto pose) {
        Pose bird = shoot(stage,cam,pose(t),pose(t+h),z,dz,h);
        if (bird.x < -260 || bird.x > width+260) return;
        squads[squad].distance += z;
        squads[squad].birds.push_back(bird);
    };
    int i = 0;
    auto cross = [&](const flight::Path& path, bool entering) {
        constexpr float depth[] = {1.6f,1.9f,1.75f,2.9f,1.62f,2.1f,1.7f,3.2f,1.65f,1.8f,2.7f};
        // The returning birds pass closer, once the camera has drawn back.
        float z = (depth[i%11]-(entering ? 0 : .5f))*(1+.06f*sinf(float(path.seed+.7*t)));
        int squad = z < 1.7f ? 2 : z < 2.4f ? 1 : 0;
        add(squad, z, .1f*cosf(float(path.seed)), [&](double u) { return flight::cross(u,path,entering,m); });
        ++i;
    };
    for (auto path : flight::arrivals) cross(path,true);
    for (auto path : flight::returning) cross(path,false);
    // Two stragglers keep the sky alive to the last note.
    add(0, 3.1f, .1f, [&](double u) { return flight::cross(u,{7.6,176,-96,24,1.1},true,m); });
    add(0, 3.3f, .1f, [&](double u) { return flight::cross(u,{8.3,182,-40,24,3.9},true,m); });
    for (int side : {0,1}) {
        // The pair wheels towards the lens and away again.
        double u = t-8.4;
        float z = .44f + .075f*float(u*u), dz = .15f*float(u);
        if (std::abs(u) < 4) add(3+side, z+.05f*side, dz, [&](double v) { return flight::pair(v,side,m); });
    }
    for (auto& squad : squads) if (!squad.birds.empty()) squad.distance /= squad.birds.size();
    std::sort(squads.begin(),squads.end(),[](const Squad& a, const Squad& b) { return a.distance > b.distance; });
    return squads;
}
} // namespace aerial
