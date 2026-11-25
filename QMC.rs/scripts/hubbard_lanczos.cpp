// Half-filled centered Hubbard model at t=1, U=2 and mu=0.
// The square uses simultaneous translations of the two Fock masks in the
// zero-momentum sector. The four-site ring uses its entire fixed-filling basis.
// Build: g++ -O3 -march=native -fopenmp hubbard_lanczos.cpp -llapack -lblas -o hubbard_lanczos
// Run: OMP_NUM_THREADS=12 OMP_DYNAMIC=FALSE ./hubbard_lanczos square 145 581032
// Control: ./hubbard_lanczos ring 20 581032
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

extern "C" void dstev_(const char*, const int*, double*, double*, double*, const int*, double*, int*);

using Mask = unsigned;
int pop(Mask mask) { return __builtin_popcount(mask); }

struct Hop { int target, sign; };
struct UpHop { int row, group, sign; };
struct Row {
    int up;
    std::vector<int> stabilizer;
    std::vector<UpHop> hops;
    std::vector<int> down;
    int begin;
};
struct Canon { int row, group; };

class Hubbard {
    int sites, side, n, groups;
    double interaction;
    std::vector<Mask> basis;
    std::vector<int> index;
    std::vector<std::vector<int>> shift;
    std::vector<std::vector<int>> sign;
    std::vector<std::pair<int, int>> bonds;
    std::vector<std::vector<Hop>> hops;
    std::vector<Row> rows;
    std::vector<Canon> canonical;
    std::vector<int> lookup;
    std::vector<double> root_orbit;
    std::vector<double> diagonal;
    std::vector<double> raw;

public:
    Hubbard(int width, bool ring, double u)
        : sites(ring ? width : width * width), side(width), n(0), groups(ring ? 1 : sites),
          interaction(u), index(1U << sites, -1) {
        for (Mask mask = 0; mask < index.size(); ++mask) {
            if (pop(mask) == sites / 2) {
                index[mask] = basis.size();
                basis.push_back(mask);
            }
        }
        n = basis.size();
        for (int site = 0; site < sites; ++site) {
            if (ring) {
                bonds.emplace_back(site, (site + 1) % sites);
            } else {
                const int x = site % side, y = site / side;
                bonds.emplace_back(site, (x + 1) % side + side * y);
                bonds.emplace_back(site, x + side * ((y + 1) % side));
            }
        }
        build_hops();
        build_translations();
        build_orbits();
        raw.resize(dimension());
    }

    int dimension() const { return root_orbit.size(); }
    int lattice_sites() const { return sites; }

    double double_occupancy(const std::vector<double>& state, double norm) const {
        double interaction_energy = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:interaction_energy)
        for (int i = 0; i < dimension(); ++i) {
            interaction_energy += state[i] * state[i] * diagonal[i];
        }
        return 0.25 + interaction_energy / (norm * interaction * sites);
    }

    void describe() const {
        std::cout << "sites " << sites << " bonds " << bonds.size() << " up/down " << sites / 2
                  << " full " << (long long)n * n << " translation_group " << groups
                  << " up_orbits " << rows.size() << " reduced " << dimension() << '\n';
    }

    void apply(const std::vector<double>& input, std::vector<double>& output) {
        const int dimension_ = dimension();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < dimension_; ++i) raw[i] = input[i] / root_orbit[i];
        #pragma omp parallel for schedule(static)
        for (int row_index = 0; row_index < (int)rows.size(); ++row_index) {
            const Row& row = rows[row_index];
            const int* const row_lookup = lookup.data() + row_index * n;
            const int size = row.down.size();
            for (int i = 0; i < size; ++i) {
                const int j = row.begin + i, down = row.down[i];
                double sum = diagonal[j] * raw[j];
                for (const Hop& hopping : hops[down]) {
                    sum -= hopping.sign * read_raw(row_lookup[hopping.target]);
                }
                for (const UpHop& hopping : row.hops) {
                    const int group = hopping.group;
                    const int code = lookup[hopping.row * n + shift[group][down]];
                    sum -= hopping.sign * sign[group][down] * read_raw(code);
                }
                output[j] = root_orbit[j] * sum;
            }
        }
    }

private:
    double read_raw(int code) const {
        if (code > 0) return raw[code - 1];
        if (code < 0) return -raw[-code - 1];
        return 0.0;
    }

    void build_hops() {
        hops.resize(n);
        for (int i = 0; i < n; ++i) {
            const Mask mask = basis[i];
            for (auto [a, b] : bonds) {
                if (a > b) std::swap(a, b);
                const Mask ab = (1U << a) | (1U << b);
                if (pop(mask & ab) != 1) continue;
                const Mask between = (1U << b) - (1U << (a + 1));
                const int parity = pop(mask & between) % 2 ? -1 : 1;
                hops[i].push_back({index[mask ^ ab], parity});
            }
        }
    }

    void build_translations() {
        shift.assign(groups, std::vector<int>(n));
        sign.assign(groups, std::vector<int>(n));
        for (int g = 0; g < groups; ++g) {
            for (int i = 0; i < n; ++i) {
                Mask image = 0;
                int parity = 0;
                for (int site = 0; site < sites; ++site) {
                    if (!(basis[i] & (1U << site))) continue;
                    const int x = site % side, y = site / side;
                    const int target = (x + g % side) % side + side * ((y + g / side) % side);
                    parity ^= pop(image >> target) % 2;
                    image |= 1U << target;
                }
                shift[g][i] = index[image];
                sign[g][i] = parity ? -1 : 1;
            }
        }
    }

    void build_orbits() {
        canonical.resize(n);
        for (int up = 0; up < n; ++up) {
            int best_group = 0;
            for (int g = 1; g < groups; ++g) {
                if (shift[g][up] < shift[best_group][up]) best_group = g;
            }
            if (best_group == 0) {
                Row row{up, {}, {}, {}, 0};
                for (int g = 0; g < groups; ++g) {
                    if (shift[g][up] == up) row.stabilizer.push_back(g);
                }
                canonical[up] = {(int)rows.size(), 0};
                rows.push_back(std::move(row));
            } else {
                canonical[up] = {canonical[shift[best_group][up]].row, best_group};
            }
        }
        lookup.assign(rows.size() * n, 0);
        for (int r = 0; r < (int)rows.size(); ++r) {
            Row& row = rows[r];
            row.begin = dimension();
            for (const Hop& hopping : hops[row.up]) {
                const Canon target = canonical[hopping.target];
                row.hops.push_back({target.row, target.group,
                                    hopping.sign * sign[target.group][hopping.target]});
            }
            int* const row_lookup = lookup.data() + r * n;
            for (int down = 0; down < n; ++down) {
                int best_group = 0, unchanged = 0;
                bool forbidden = false;
                for (const int g : row.stabilizer) {
                    if (shift[g][down] < shift[best_group][down]) best_group = g;
                    if (shift[g][down] == down) {
                        ++unchanged;
                        if (sign[g][down] * sign[g][row.up] < 0) forbidden = true;
                    }
                }
                if (forbidden) continue;
                if (best_group == 0) {
                    row.down.push_back(down);
                    const int code = dimension() + 1;
                    row_lookup[down] = code;
                    root_orbit.push_back(std::sqrt(groups / unchanged));
                    diagonal.push_back(interaction * (pop(basis[row.up] & basis[down]) - sites / 4.0));
                } else {
                    const int representative = shift[best_group][down];
                    const int code = row_lookup[representative];
                    assert(code > 0);
                    row_lookup[down] = code * sign[best_group][row.up] * sign[best_group][down];
                }
            }
        }
    }
};

double dot(const std::vector<double>& x, const std::vector<double>& y) {
    double sum = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:sum)
    for (int i = 0; i < (int)x.size(); ++i) sum += x[i] * y[i];
    return sum;
}

void init(std::vector<double>& x, int seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gaussian;
    for (double& value : x) value = gaussian(rng);
    const double inverse = 1.0 / std::sqrt(dot(x, x));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < (int)x.size(); ++i) x[i] *= inverse;
}

struct Ritz { double energy, error; std::vector<double> eigenvector; };
Ritz lowest_ritz(const std::vector<double>& alphas, const std::vector<double>& betas) {
    const int m = alphas.size();
    std::vector<double> eig(alphas), offdiag(betas), vectors(m*m), work(2*m);
    int status = 0;
    dstev_("V", &m, eig.data(), offdiag.data(), vectors.data(), &m, work.data(), &status);
    if (status) throw std::runtime_error("dstev failed");
    return {eig[0], std::abs(betas.back() * vectors[m - 1]), {vectors.begin(), vectors.begin() + m}};
}

void solve(Hubbard& h, int max_iterations, int seed, bool cached) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const int n = h.dimension();
    std::vector<double> previous(n), current(n), next(n), alphas, betas;
    std::vector<std::vector<double>> saved;
    init(current, seed);
    // Quick Hermiticity check on two independent vectors.
    init(previous, seed + 166);
    h.apply(current, next);
    const double left = dot(previous, next);
    h.apply(previous, next);
    const double right = dot(current, next);
    std::cout << "hermiticity_lhs " << left << " rhs " << right << " diff " << std::abs(left - right) << '\n';
    assert(std::abs(left - right) < 1e-10);
    std::fill(previous.begin(), previous.end(), 0.0);
    Ritz ritz{};
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        if (cached) saved.push_back(current);
        h.apply(current, next);
        const double alpha = dot(current, next);
        const double last = betas.empty() ? 0.0 : betas.back();
        double norm = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:norm)
        for (int i = 0; i < n; ++i) {
            next[i] -= alpha * current[i] + last * previous[i];
            norm += next[i] * next[i];
        }
        const double beta = std::sqrt(norm);
        alphas.push_back(alpha);
        betas.push_back(beta);
        if (iteration % 5 == 4 || iteration + 1 == max_iterations || beta < 1e-13) {
            ritz = lowest_ritz(alphas, betas);
            const double time = std::chrono::duration<double>(Clock::now() - started).count();
            std::cout << "iter " << iteration + 1 << " Ritz " << ritz.energy
                      << " resid_est " << ritz.error << " seconds " << time << '\n';
            if (ritz.error < 5e-10 || beta < 1e-13 || iteration + 1 == max_iterations) break;
        }
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) next[i] /= beta;
        previous.swap(current);
        current.swap(next);
    }
    std::vector<double> state(n, 0.0);
    if (!cached) init(current, seed);
    std::fill(previous.begin(), previous.end(), 0.0);
    const int m = alphas.size();
    for (int iteration = 0; iteration < m; ++iteration) {
        const double coefficient = ritz.eigenvector[iteration];
        if (cached) {
            const auto& basis_vector = saved[iteration];
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) state[i] += coefficient * basis_vector[i];
        } else {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) state[i] += coefficient * current[i];
            if (iteration + 1 == m) break;
            h.apply(current, next);
            const double alpha = alphas[iteration];
            const double last = iteration ? betas[iteration - 1] : 0.0;
            const double beta = betas[iteration];
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) {
                next[i] -= alpha * current[i] + last * previous[i];
                next[i] /= beta;
            }
            previous.swap(current);
            current.swap(next);
        }
    }
    const double norm = dot(state, state);
    h.apply(state, next);
    const double rayleigh = dot(state, next) / norm;
    double residual = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:residual)
    for (int i = 0; i < n; ++i) {
        const double diff = next[i] - rayleigh * state[i];
        residual += diff * diff;
    }
    std::cout << "result E " << rayleigh << " E/site " << rayleigh / h.lattice_sites()
              << " D/site " << h.double_occupancy(state, norm)
              << " Ritz " << ritz.energy << " norm " << norm
              << " residual " << std::sqrt(residual / norm)
              << " seconds " << std::chrono::duration<double>(Clock::now() - started).count() << '\n';
}

int main(int argc, char** argv) {
    const bool ring = argc > 1 && std::string(argv[1]) == "ring";
    const int iterations = argc > 2 ? std::atoi(argv[2]) : 100;
    const int seed = argc > 3 ? std::atoi(argv[3]) : 77517;
    const bool cached = ring || (argc > 4 && std::string(argv[4]) == "cache");
    std::cout.precision(16);
    std::cout.setf(std::ios::unitbuf);
    Hubbard h(4, ring, 2.0);
    h.describe();
    solve(h, iterations, seed, cached);
}
