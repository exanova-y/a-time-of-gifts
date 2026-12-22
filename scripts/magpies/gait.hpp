#pragma once

#include <algorithm>
#include <cmath>
#include <initializer_list>

namespace commuters {

struct Walker {
    double x, z, vx, vz, height, period, start;
    int coat;
};

// Metres on the station floor. The first four start at the head positions in the photo.
constexpr Walker traffic[] = {
    {-0.32, 2.22, -0.06, 1.08, 1.70, 1.14, 0.09, 0},
    {-0.12, 2.97, 0.11, 1.24, 1.86, 1.09, 0.67, 1},
    {0.91, 4.94, 0.38, 1.02, 1.74, 1.04, 0.41, 2},
    {-0.97, 2.64, -0.26, 1.02, 1.88, 1.12, 0.23, 3},
    {5.39, 13.2, -1.26, -0.15, 1.81, 1.08, 0.91, 3},
    {6.32, 13.7, -1.23, -0.17, 1.65, 0.99, 0.54, 0},
    {-2.82, 10.95, 0.03, -1.15, 1.78, 1.14, 0.62, 2},
    {-6.81, 8.47, 1.31, 0.02, 1.77, 1.01, 0.12, 1},
    {8.64, 6.2, -1.21, -0.04, 1.68, 1.03, 0.34, 0},
    {4.64, 16.58, -0.15, -1.15, 1.83, 1.17, 0.47, 3},
    {-14.05, 7.4, 1.34, 0.04, 1.83, 1.07, 0.13, 2},
};

struct Ring {
    double side, height, forward, width, depth;
};

struct Gait {
    static constexpr double pi = 3.141592653589793;
    static constexpr int fabrics[] = {41, 28, 76, 19};
    double phase, stride;
    int coat;
    double beat = 2 * pi * (phase - .295);
    double sway = .024 * cos(beat), hip = .913 + .016 * cos(2 * beat);
    double bob = hip - .92, turn = .047 * sin(beat);
    int cloth = fabrics[coat];
    bool overcoat = coat == 0;

    template<class Draw>
    void leg(Draw& draw, int side) const {
        // Each foot stays planted for 59% of the stride. Solve the two-link knee in profile.
        double p = fmod(phase + (side < 0 ? .5 : 0.), 1.);
        double swing = std::max(0., (p - .59) / .41);
        double z = stride * (.295 - p + swing * swing * (3 - 2 * swing));
        double lift = sin(pi * swing);
        double y = .074 + .11 * lift * lift * (1.34 - swing);
        double length = hypot(z, hip - y);
        double bend = sqrt(std::max(0., .439 * .439 - length * length * .25)) / length;
        double ky = (y + hip) / 2 + z * bend, kz = z / 2 + (hip - y) * bend;
        double offset = .096 * side, x = offset * .79, roll = (y - .074) * .74;
        draw(14, {{x, y - .073 - roll, z + .056 - roll, .05, .132},
                  {x, y - .035 - roll, z + .058 - roll, .057, .14},
                  {x, y + .021, z, .046, .06}});
        draw(23, {{x, y, z, .054, .067},
                  {x, y + .05, z, .061, .067},
                  {offset, .63 * ky + .37 * y, .63 * kz + .37 * z, .069, .08},
                  {offset, ky, kz, .068, .077},
                  {offset + sway * .6, .5 * (ky + hip), .5 * (kz + z * .12), .09, .107},
                  {offset + sway, hip + .075, z * .12, .098, .124}});
    }

    template<class Draw>
    void arm(Draw& draw, int side) const {
        double x = side * (overcoat ? .181 : .198);
        bool bag = overcoat && side < 0;
        double swing = side * sin(beat) * (bag ? .11 : .23);
        double wrist = x * 1.23 + sway;
        double y = .805 + bob + 1.5 * swing * swing, z = swing + .073;
        draw(57, {{wrist, y - .112, z, .02, .025},
                  {wrist, y - .06, z, .036, .047},
                  {wrist, y + .04, z, .032, .037}});
        draw(cloth - 4, {{wrist, y, z, .046, .054},
                         {x * 1.18 + sway, y + .094, z - .042, .057, .062},
                         {x * 1.14 + sway, 1.125 + bob, swing * .61 - .027, .064, .074},
                         {x + sway, 1.34 + bob, side * turn + .024, .072, .089},
                         {x * .98 + sway, 1.388 + bob, side * turn + .032, .056, .079},
                         {x * .86 + sway, 1.419 + bob, side * turn + .038, .039, .061},
                         {x * .78 + sway, 1.428 + bob, side * turn + .037, .019, .031}});
        if (bag) {
            draw(15, {{wrist - .034, y - .374, z, .063, .188},
                      {wrist - .034, y - .14, z, .065, .162},
                      {wrist - .034, y - .109, z, .052, .15},
                      {wrist - .034, y - .056, z, .012, .065}});
        }
    }

    template<class Draw>
    void head(Draw& draw) const {
        double hair = sway * .82 + .012 * sin(beat + coat), tilt = .082 + .012 * cos(beat);
        for (int side : {-1, 1}) {
            double ear = hair + side * .093;
            draw(46, {{ear, 1.566 + bob, tilt, .006, .012},
                      {ear, 1.594 + bob, tilt, .014, .019},
                      {ear, 1.622 + bob, tilt, .009, .012}});
        }
        draw(51, {{hair, 1.578 + bob, tilt + .102, .014, .012},
                  {hair, 1.592 + bob, tilt + .117, .016, .026},
                  {hair, 1.635 + bob, tilt + .101, .014, .011}});
        draw(56, {{hair, 1.415 + bob, .052, .065, .07},
                  {hair, 1.54 + bob, tilt, .062, .07},
                  {hair, 1.558 + bob, tilt + .029, .076, .091},
                  {hair, 1.617 + bob, tilt + .022, .084, .098},
                  {hair, 1.692 + bob, tilt, .077, .087}});
        draw(22, {{hair, (overcoat ? 1.417 : 1.536) + bob, tilt - .067, overcoat ? .109 : .071, .065},
                  {hair, 1.56 + bob, tilt - .051, .084, .077},
                  {hair, 1.591 + bob, tilt - .023, .096, .101},
                  {hair, 1.623 + bob, tilt - .009, .1, .109},
                  {hair, 1.656 + bob, tilt, .101, .117},
                  {hair, 1.683 + bob, tilt, .095, .112},
                  {hair, 1.704 + bob, tilt, .083, .102},
                  {hair, 1.725 + bob, tilt, .066, .082},
                  {hair, 1.738 + bob, tilt, .048, .06},
                  {hair, 1.748 + bob, tilt, .001, .001}});
    }

    template<class Draw>
    void pose(Draw draw) const {
        for (int side : {-1, 1}) {
            leg(draw, side);
            arm(draw, side);
        }
        double waist = overcoat ? .151 : .183;
        draw(cloth, {{sway, (overcoat ? .667 : .837) + bob, -.028, .22, .164},
                     {sway, .93 + bob, 0, .197, .143},
                     {sway, 1.115 + bob, .018, waist + .013, .128},
                     {sway, 1.32 + bob, .029, .195, .143},
                     {sway, 1.405 + bob, .031, .189, .123},
                     {sway, 1.443 + bob, .036, .138, .115},
                     {sway, 1.459 + bob, .036, .107, .111},
                     {sway, 1.501 + bob, .041, .104, .102},
                     {sway, 1.512 + bob, .041, .088, .089}});
        if (coat == 1 || coat == 2)
            draw(18, {{sway, .93 + bob, -.125, .119, .053},
                      {sway, 1.04 + bob, -.154, .145, .091},
                      {sway, 1.30 + bob, -.139, .134, .074},
                      {sway, 1.365 + bob, -.11, .09, .041}});
        head(draw);
    }
};

} // namespace commuters
