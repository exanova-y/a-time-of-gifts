"""Articulate passengers in metres on the station floor."""

from math import cos, hypot, pi, sin, sqrt

# Initial ground position, velocity, height, seconds per stride, phase, coat.
# The first four start at the head positions measured in the station photo.
TRAFFIC = (
    (-0.32, 2.22, -0.06, 1.08, 1.70, 1.14, 0.09, 0),
    (-0.12, 2.97, 0.11, 1.24, 1.86, 1.09, 0.67, 1),
    (0.91, 4.94, 0.38, 1.02, 1.74, 1.04, 0.41, 2),
    (-0.97, 2.64, -0.26, 1.02, 1.88, 1.12, 0.23, 3),
    (5.39, 13.2, -1.26, -0.15, 1.81, 1.08, 0.91, 3),
    (6.32, 13.7, -1.23, -0.17, 1.65, 0.99, 0.54, 0),
    (-2.82, 10.95, 0.03, -1.15, 1.78, 1.14, 0.62, 2),
    (-6.81, 8.47, 1.31, 0.02, 1.77, 1.01, 0.12, 1),
    (8.64, 6.2, -1.21, -0.04, 1.68, 1.03, 0.34, 0),
    (4.64, 16.58, -0.15, -1.15, 1.83, 1.17, 0.47, 3),
    (-14.05, 7.4, 1.34, 0.04, 1.83, 1.07, 0.13, 2),
)


def step(phase, stride, hip):
    # A foot is stationary in world space for 59% of a stride. Interpolate
    # between successive footholds and solve the two-link knee in profile.
    swing = max(0, (phase - 0.59) / 0.41)
    reach = stride * (0.295 - phase + swing * swing * (3 - 2 * swing))
    lift = 0.11 * sin(pi * swing) ** 2 * (1.34 - swing)
    ankle = 0.074 + lift
    length = hypot(reach, hip - ankle)
    bend = sqrt(max(0, 0.439**2 - (length / 2) ** 2)) / length
    return (ankle, reach), (
        (ankle + hip) / 2 + reach * bend,
        reach / 2 + (hip - ankle) * bend,
    )


def pose(phase, stride, coat):
    """Each section is (side, height, forward, half width, half depth)."""
    beat = 2 * pi * (phase - 0.295)
    sway = 0.024 * cos(beat)
    hip = 0.913 + 0.016 * cos(2 * beat)
    bob = hip - 0.92
    turn = 0.047 * sin(beat)
    cloth = (41, 28, 76, 19)[coat]
    long = coat == 0
    for side in (-1, 1):
        offset = 0.096 * side
        foot, knee = step((phase + (side < 0) * 0.5) % 1, stride, hip)
        y, z = foot
        ky, kz = knee
        x = offset * 0.79
        roll = (y - 0.074) * 0.74
        yield (
            14,
            [
                (x, y - 0.073 - roll, z + 0.056 - roll, 0.05, 0.132),
                (x, y - 0.035 - roll, z + 0.058 - roll, 0.057, 0.14),
                (x, y + 0.021, z, 0.046, 0.06),
            ],
        )
        yield (
            23,
            [
                (x, y, z, 0.054, 0.067),
                (x, y + 0.05, z, 0.061, 0.067),
                (offset, 0.63 * ky + 0.37 * y, 0.63 * kz + 0.37 * z, 0.069, 0.08),
                (offset, ky, kz, 0.068, 0.077),
                (
                    offset + sway * 0.6,
                    0.5 * (ky + hip),
                    0.5 * (kz + z * 0.12),
                    0.09,
                    0.107,
                ),
                (offset + sway, hip + 0.075, z * 0.12, 0.098, 0.124),
            ],
        )
        arm = side * (0.181 if long else 0.198)
        swing = side * sin(beat) * (0.11 if long and side == -1 else 0.23)
        wrist = arm * 1.23 + sway
        wy = 0.805 + bob + 1.5 * swing**2
        wz = swing + 0.073
        yield (
            57,
            [
                (wrist, wy - 0.112, wz, 0.02, 0.025),
                (wrist, wy - 0.06, wz, 0.036, 0.047),
                (wrist, wy + 0.04, wz, 0.032, 0.037),
            ],
        )
        yield (
            cloth - 4,
            [
                (wrist, wy, wz, 0.046, 0.054),
                (arm * 1.18 + sway, wy + 0.094, wz - 0.042, 0.057, 0.062),
                (arm * 1.14 + sway, 1.125 + bob, swing * 0.61 - 0.027, 0.064, 0.074),
                (arm + sway, 1.34 + bob, side * turn + 0.024, 0.072, 0.089),
                (arm * 0.98 + sway, 1.388 + bob, side * turn + 0.032, 0.056, 0.079),
                (arm * 0.86 + sway, 1.419 + bob, side * turn + 0.038, 0.039, 0.061),
                (arm * 0.78 + sway, 1.428 + bob, side * turn + 0.037, 0.019, 0.031),
            ],
        )
        if long and side == -1:
            bag = wrist - 0.034
            yield (
                15,
                [
                    (bag, wy - 0.374, wz, 0.063, 0.188),
                    (bag, wy - 0.14, wz, 0.065, 0.162),
                    (bag, wy - 0.109, wz, 0.052, 0.15),
                    (bag, wy - 0.056, wz, 0.012, 0.065),
                ],
            )
    waist = 0.151 if long else 0.183
    yield (
        cloth,
        [
            (sway, (0.667 if long else 0.837) + bob, -0.028, 0.22, 0.164),
            (sway, 0.93 + bob, 0, 0.197, 0.143),
            (sway, 1.115 + bob, 0.018, waist + 0.013, 0.128),
            (sway, 1.32 + bob, 0.029, 0.195, 0.143),
            (sway, 1.405 + bob, 0.031, 0.189, 0.123),
            (sway, 1.443 + bob, 0.036, 0.138, 0.115),
            (sway, 1.459 + bob, 0.036, 0.107, 0.111),
            (sway, 1.501 + bob, 0.041, 0.104, 0.102),
            (sway, 1.512 + bob, 0.041, 0.088, 0.089),
        ],
    )
    if coat in (1, 2):
        yield (
            18,
            [
                (sway, 0.93 + bob, -0.125, 0.119, 0.053),
                (sway, 1.04 + bob, -0.154, 0.145, 0.091),
                (sway, 1.30 + bob, -0.139, 0.134, 0.074),
                (sway, 1.365 + bob, -0.11, 0.09, 0.041),
            ],
        )
    hair = sway * 0.82 + 0.012 * sin(beat + coat)
    tilt = 0.082 + 0.012 * cos(beat)
    for side in (-1, 1):
        ear = hair + side * 0.093
        yield (
            46,
            [
                (ear, 1.566 + bob, tilt, 0.006, 0.012),
                (ear, 1.594 + bob, tilt, 0.014, 0.019),
                (ear, 1.622 + bob, tilt, 0.009, 0.012),
            ],
        )
    yield (
        51,
        [
            (hair, 1.578 + bob, tilt + 0.102, 0.014, 0.012),
            (hair, 1.592 + bob, tilt + 0.117, 0.016, 0.026),
            (hair, 1.635 + bob, tilt + 0.101, 0.014, 0.011),
        ],
    )
    yield (
        56,
        [
            (hair, 1.415 + bob, 0.052, 0.065, 0.07),
            (hair, 1.54 + bob, tilt, 0.062, 0.07),
            (hair, 1.558 + bob, tilt + 0.029, 0.076, 0.091),
            (hair, 1.617 + bob, tilt + 0.022, 0.084, 0.098),
            (hair, 1.692 + bob, tilt, 0.077, 0.087),
        ],
    )
    yield (
        22,
        [
            (
                hair,
                (1.417 if long else 1.536) + bob,
                tilt - 0.067,
                0.109 if long else 0.071,
                0.065,
            ),
            (hair, 1.56 + bob, tilt - 0.051, 0.084, 0.077),
            (hair, 1.591 + bob, tilt - 0.023, 0.096, 0.101),
            (hair, 1.623 + bob, tilt - 0.009, 0.1, 0.109),
            (hair, 1.656 + bob, tilt, 0.101, 0.117),
            (hair, 1.683 + bob, tilt, 0.095, 0.112),
            (hair, 1.704 + bob, tilt, 0.083, 0.102),
            (hair, 1.725 + bob, tilt, 0.066, 0.082),
            (hair, 1.738 + bob, tilt, 0.048, 0.06),
            (hair, 1.748 + bob, tilt, 0.001, 0.001),
        ],
    )


def passengers(t):
    for x, z, vx, vz, height, period, start, coat in TRAFFIC:
        x, z = x + t * vx, z + t * vz
        if abs(x) > z * 0.46 + 0.55 or z < 1:
            continue
        speed = hypot(vx, vz)
        scale = height / 1.748
        rings = pose((t / period + start) % 1, speed * period / scale, coat)
        yield (x, z, vx / speed, vz / speed, scale), list(rings)
