#pragma once
#include <Kokkos_Core.hpp>

namespace symmetrix::simulation {
// Row lattice, Cartesian row vectors. Right multiplication applies strain.
struct Matrix {
    double a[9]{};
    KOKKOS_FUNCTION double &operator()(int i, int j) { return a[3 * i + j]; }
    KOKKOS_FUNCTION double operator()(int i, int j) const { return a[3 * i + j]; }
    KOKKOS_FUNCTION static Matrix read(const double *p) {
        Matrix m;
        for (int i = 0; i < 9; i++)
            m.a[i] = p[i];
        return m;
    }
    KOKKOS_FUNCTION void write(double *p) const {
        for (int i = 0; i < 9; i++)
            p[i] = a[i];
    }
    KOKKOS_FUNCTION double det() const {
        return a[0] * (a[4] * a[8] - a[5] * a[7]) + a[1] * (a[5] * a[6] - a[3] * a[8]) +
               a[2] * (a[3] * a[7] - a[4] * a[6]);
    }
    KOKKOS_FUNCTION Matrix inverse() const {
        Matrix b;
        double d = det();
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                int k = (i + 1) % 3, l = (i + 2) % 3, u = (j + 1) % 3, v = (j + 2) % 3;
                b(j, i) = ((*this)(k, u) * (*this)(l, v) - (*this)(l, u) * (*this)(k, v)) / d;
            }
        return b;
    }
    KOKKOS_FUNCTION Matrix operator*(Matrix b) const {
        Matrix c;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                for (int k = 0; k < 3; k++)
                    c(i, j) += (*this)(i, k) * b(k, j);
        return c;
    }
    KOKKOS_FUNCTION double dot(const double *v, int j) const {
        return v[0] * a[j] + v[1] * a[3 + j] + v[2] * a[6 + j];
    }
    KOKKOS_FUNCTION double norm() const {
        double s = 0;
        for (double x : a)
            s += x * x;
        return Kokkos::sqrt(s);
    }
};
} // namespace symmetrix::simulation
