// CPU instance labels from optical-space triangles. Pixel centres are integers.
// Input transform maps a local vertex to homogeneous (pixel x, pixel y, optical z).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {
struct Vertex { double x, y, z; };

Vertex project(const Vertex& v) {
    return {v.x / v.z, v.y / v.z, 1.0 / v.z};
}

void triangle(const Vertex a, const Vertex b, const Vertex c,
              int width, int height, std::uint16_t id,
              float* inverse_depth, std::uint16_t* labels) {
    double bx = b.x - a.x, by = b.y - a.y;
    double cx = c.x - a.x, cy = c.y - a.y;
    double area = bx * cy - by * cx;
    if (std::abs(area) < 1e-12) return;
    double xmin = std::max(0., std::ceil(std::min({a.x, b.x, c.x})));
    double ymin = std::max(0., std::ceil(std::min({a.y, b.y, c.y})));
    double xmax = std::min(width - 1., std::floor(std::max({a.x, b.x, c.x})));
    double ymax = std::min(height - 1., std::floor(std::max({a.y, b.y, c.y})));
    if (xmin > xmax || ymin > ymax) return;
    for (int y = int(ymin); y <= ymax; ++y) {
        for (int x = int(xmin); x <= xmax; ++x) {
            double u = ((x - a.x) * cy - (y - a.y) * cx) / area;
            double v = (bx * (y - a.y) - by * (x - a.x)) / area;
            if (u < -1e-9 || v < -1e-9 || u + v > 1.000000001) continue;
            float z = float(a.z + u * (b.z - a.z) + v * (c.z - a.z));
            std::size_t i = std::size_t(y) * width + x;
            if (z > inverse_depth[i]) {
                inverse_depth[i] = z;
                labels[i] = id;
            }
        }
    }
}
} // namespace

extern "C" void draw_labels(const float* vertices, std::size_t triangles,
                            const double* projection, double near_z, int width, int height,
                            std::uint16_t id, float* inverse_depth, std::uint16_t* labels) {
    for (std::size_t i = 0; i < triangles; ++i, vertices += 9) {
        Vertex vs[3], clipped[4];
        auto transform = [&](const float* p, int row) {
            auto m = projection + 4 * row;
            return m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3];
        };
        for (int j = 0; j < 3; ++j) {
            auto p = vertices + 3 * j;
            vs[j] = {transform(p, 0), transform(p, 1), transform(p, 2)};
        }
        // Clip at the camera's near plane before dividing by Z.
        int n = 0;
        for (int j = 0; j < 3; ++j) {
            Vertex a = vs[j], b = vs[(j + 1) % 3];
            if (a.z >= near_z) clipped[n++] = project(a);
            if ((a.z >= near_z) != (b.z >= near_z)) {
                double d = (near_z - a.z) / (b.z - a.z);
                clipped[n++] = project({a.x + d * (b.x - a.x), a.y + d * (b.y - a.y), near_z});
            }
        }
        for (int j = 2; j < n; ++j)
            triangle(clipped[0], clipped[j - 1], clipped[j],
                     width, height, id, inverse_depth, labels);
    }
}
