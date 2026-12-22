#pragma once

#include "flight.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <vector>

namespace plumage {
struct Point {
    double x, y;
    Point operator+(Point p) const { return {x+p.x, y+p.y}; }
    Point operator-(Point p) const { return {x-p.x, y-p.y}; }
    Point operator*(double k) const { return {k*x, k*y}; }
};

struct Pigment {
    double b, g, r;
    Pigment operator+(Pigment p) const { return {b+p.b, g+p.g, r+p.r}; }
    Pigment operator*(double k) const { return {b*k, g*k, r*k}; }
};

constexpr Pigment ink{35,26,23}, blue{116,75,24}, teal{121,121,32};
constexpr Pigment white{221,238,246}, fire{44,183,255}, gold{138,233,255};

inline Pigment mix(Pigment a, Pigment b, double t) {
    return a*(1-t) + b*t;
}

struct Polygon {
    float2 points[16];
    int count;
    uchar4 color;
};

struct Bird {
    const Pose& p;
    std::vector<Polygon>& shapes;
    Point heading, normal;

    Bird(const Pose& pose, std::vector<Polygon>& list) : p(pose), shapes(list) {
        double angle = std::atan2(p.vy, p.vx);
        heading = {p.size*std::cos(angle), p.size*std::sin(angle)};
        normal = {-heading.y, heading.x};
        heading = heading * p.reach;
    }

    void paint(const Point* pts, int count, Pigment color) {
        auto& patch = shapes.emplace_back();
        patch.count = count;
        for (int i = 0; i < count; ++i) {
            Point v = heading*pts[i].x + normal*pts[i].y;
            patch.points[i] = make_float2(2*(p.x+v.x), 2*(p.y+v.y));
        }
        auto c = mix(color, {176,208,221}, std::clamp(.47-.012*p.size, 0., .41));
        patch.color = make_uchar4(std::round(c.b), std::round(c.g), std::round(c.r), 255);
    }

    void paint(std::initializer_list<Point> pts, Pigment color) {
        paint(pts.begin(), pts.size(), color);
    }

    void ellipse(Point center, Point radius, Pigment color) {
        Point ring[16];
        for (int i = 0; i < 16; ++i) {
            double a = i*3.141592653589793/8;
            ring[i] = center + Point{radius.x*std::cos(a), radius.y*std::sin(a)};
        }
        paint(ring, 16, color);
    }

    void body() {
        paint({{-.52,.02},{-.25,-.113},{.2,-.115},{.31,-.07},
               {.25,.078},{.1,.143},{-.12,.128},{-.38,.055}}, ink);
        paint({{-.37,.038},{-.18,-.018},{.035,.065},{.07,.14},
               {-.09,.14},{-.26,.09}}, white*.88);
        ellipse({.316,-.069}, {.148,.123}, ink);
        paint({{.41,-.102},{.535,-.07},{.6,-.035},{.45,-.019},{.406,-.036}}, ink);
        if (p.size > 55) {
            paint({{.20,-.16},{.31,-.198},{.379,-.185},{.31,-.18}}, gold*.85);
            ellipse({.38,-.095}, {.012,.012}, white*.8);
        }
    }

    void feather(Point root, Point tip, double width, Pigment tone, double shine = 0) {
        Point v = tip-root;
        Point w = Point{-v.y,v.x} * (width / std::max(.025, std::hypot(v.x,v.y)));
        Point a = root+v*.38, b = root+v*.78;
        paint({root,a+w,b+w*.83,tip+w*.36,tip+v*.014,tip-w*.36,b-w*.92,a-w}, tone);
        if (p.size < 48) return;
        paint({root,a+w*.3,b+w*.45,tip,b-w*.43,a-w*.42}, tone*.78);
        if (shine > 0)
            paint({a,b+w*.65,tip,tip-v*.08-w*.46,b-w*.55}, mix(tone,gold,shine));
        paint({root,b,tip,b-w*.12}, ink*.8);
    }

    void tail() {
        double axis = .056 + .025*std::sin(p.phase-.5);
        for (int j : {-3,3,-2,2,-1,1,0}) {
            Point tip{-1.34+.038*j*j, axis*j+.018};
            auto color = mix(ink, teal, .49+.27*std::sin(j+2*p.bank));
            feather({-.27,.03*j}, tip, .067, color);
        }
    }

    Pigment vane(double u, double lit, int j) const {
        auto tint = mix(teal, fire, .5+.5*std::sin(p.phase*.6+u*5.4));
        auto base = u < .61 ? white*.87 : blue*.73;
        return mix(base, tint, lit) * (.91+.09*std::cos(j));
    }

    void wing(double side) {
        // The elbow lags the shoulder on recovery and straightens in a glide.
        double beat = (1-p.glide)*std::sin(p.phase);
        double lift = (1-p.glide)*std::cos(p.phase);
        double flex = std::max(0., lift);
        double a = .24+.83*beat+side*p.bank, b = a-.32*lift-.4*flex;
        Point wrist{.16-.13*flex, -.42*std::sin(a)};
        Point span{.21-.23*flex, -.62*std::sin(b)};
        double lit = p.shine*std::min(1., std::abs(span.y)*1.86);
        paint({{.17,0},wrist,wrist+span*.43-Point{.16,0},wrist-Point{.37,0},{-.32,.01}}, ink);
        int count = p.size > 55 ? 16 : 8;
        for (int j = count-1; j >= 0; --j) {
            double u = double(j)/(count-1);
            Point root = wrist*(1-.84*u*u)-Point{.18*u,0};
            double length = 1.12-.72*std::pow(u,1.4)-.19*std::max(0.,1-4*u);
            Point tip = root+span*length-Point{.05+.54*std::sin(1.83*u),0};
            feather(root, tip, .86/count, vane(u,lit,j), lit*.73);
            feather(root, root+(tip-root)*(.32+.32*u), .68/count,
                    mix(ink, blue, .43+.27*std::sin(9*u)));
        }
        paint({{.12,0},wrist,wrist-Point{.17,0},{-.29,.02}}, ink);
        paint({{.1,0},wrist*.72,wrist*.84-Point{.07,0},
               wrist*.7-Point{.15,0},{-.2,.02}}, white*.85);
    }

    void draw() {
        tail();
        wing(-1);
        wing(1);
        body();
    }
};
} // namespace plumage
