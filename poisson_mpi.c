/*
 * MPI-версия программы (а если собрать с -qsmp=omp, то гибрид MPI+OpenMP).
 * Сетку делим между процессами на прямоугольные куски примерно одного
 * размера, близкие к квадрату.
 *
 * Запуск: mpiexec -n P ./prog_mpi M N [delta] [файл_решения]
 */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include "problem.h"
#ifdef _OPENMP
#include <omp.h>
#endif

// Выбираем, на сколько частей бить сетку по x и по y
static void choose_grid(int P, int M, int N, int *Px, int *Py)
{
    int px, best = 1;
    double best_score = 1e300;

    for (px = 1; px <= P; px++) {
        double ratio, score;
        if (P % px) {
            continue;
        }
        ratio = ((double)(M - 1) / px) / ((double)(N - 1) / (P / px));
        score = fabs(log(ratio));
        if (score < best_score) {
            best_score = score;
            best = px;
        }
    }
    *Px = best;
    *Py = P / best;
}

// Считаем, какой диапазон узлов достался этой части
static void split(int n, int np, int c, int *lo, int *hi)
{
    int base = n / np, rest = n % np;
    *lo = 1 + c * base + (c < rest ? c : rest);
    *hi = *lo + base + (c < rest ? 1 : 0) - 1;
}

int main(int argc, char **argv)
{
    int M, N, P, rank, Px, Py, dims[2], periods[2] = {0, 0}, coords[2];
    int left, right, down, up, i0, i1, j0, j1, nx, ny, ld;
    int i, j, iter, max_iter, nthreads = 1, provided;
    double h1, h2, h, eps, inv_eps2, hh, delta, t0, t1;
    double *w, *r, *z, *p, *Ap, *Q, *B, *Dinv;
    double zr, pAp, alpha, beta, diff = 0.0, s0, s1, loc[2], glob[2];
    MPI_Comm cart;
    MPI_Datatype column;
    size_t sz;
    const char *out = NULL;

#ifdef USE_MPI_INIT
    MPI_Init(&argc, &argv);
    MPI_Query_thread(&provided);
#else
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
#endif
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc < 3) {
        fprintf(stderr, "usage: %s M N [delta] [out_file]\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    M = atoi(argv[1]);
    N = atoi(argv[2]);
    delta = argc > 3 ? atof(argv[3]) : 1e-6;
    if (argc > 4) {
        out = argv[4];
    }
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif

    // Раскладываем процессы в решётку и находим соседей
    choose_grid(P, M, N, &Px, &Py);
    dims[0] = Px;
    dims[1] = Py;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 2, coords);
    MPI_Cart_shift(cart, 0, 1, &left, &right);
    MPI_Cart_shift(cart, 1, 1, &down, &up);

    // Определяем, какие узлы считает этот процесс
    split(M - 1, Px, coords[0], &i0, &i1);
    split(N - 1, Py, coords[1], &j0, &j1);
    nx = i1 - i0 + 1;
    ny = j1 - j0 + 1;
    ld = ny + 2;

    h1 = (B1 - A1) / M;
    h2 = (B2 - A2) / N;
    h = h1 > h2 ? h1 : h2;
    eps = h * h;
    inv_eps2 = 1.0 / (eps * eps);
    hh = h1 * h2;
    max_iter = (M - 1) * (N - 1);

    // Свой кусок с запасом по краю под значения от соседей
    sz = (size_t)(nx + 2) * ld;
    w    = calloc(sz, sizeof(double));
    r    = calloc(sz, sizeof(double));
    z    = calloc(sz, sizeof(double));
    p    = calloc(sz, sizeof(double));
    Ap   = calloc(sz, sizeof(double));
    Q    = calloc(sz, sizeof(double));
    B    = calloc(sz, sizeof(double));
    Dinv = calloc(sz, sizeof(double));
    if (!w || !r || !z || !p || !Ap || !Q || !B || !Dinv) {
        fprintf(stderr, "rank %d: out of memory\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Тип данных для пересылки столбца соседу
    MPI_Type_vector(nx, 1, ld, MPI_DOUBLE, &column);
    MPI_Type_commit(&column);

#define ID(i, j) ((size_t)(i) * ld + (j))
// Обмен краями с четырьмя соседями
#define EXCHANGE(a)                                                          \
    do {                                                                     \
        MPI_Sendrecv(&a[ID(nx, 1)], ny, MPI_DOUBLE, right, 0,                \
                     &a[ID(0, 1)], ny, MPI_DOUBLE, left, 0, cart,            \
                     MPI_STATUS_IGNORE);                                     \
        MPI_Sendrecv(&a[ID(1, 1)], ny, MPI_DOUBLE, left, 1,                  \
                     &a[ID(nx + 1, 1)], ny, MPI_DOUBLE, right, 1, cart,      \
                     MPI_STATUS_IGNORE);                                     \
        MPI_Sendrecv(&a[ID(1, ny)], 1, column, up, 2,                        \
                     &a[ID(1, 0)], 1, column, down, 2, cart,                 \
                     MPI_STATUS_IGNORE);                                     \
        MPI_Sendrecv(&a[ID(1, 1)], 1, column, down, 3,                       \
                     &a[ID(1, ny + 1)], 1, column, up, 3, cart,              \
                     MPI_STATUS_IGNORE);                                     \
    } while (0)

    MPI_Barrier(cart);
    t0 = MPI_Wtime();

    // Считаем коэффициенты в своих узлах. На границе прямоугольника сразу
    // ставим граничные значения, остальные края придут от соседей обменом
#pragma omp parallel for private(j)
    for (i = 0; i <= nx + 1; i++) {
        for (j = 0; j <= ny + 1; j++) {
            int gi = i0 + i - 1, gj = j0 + j - 1;
            double x = A1 + gi * h1, y = A2 + gj * h2;
            if (gi == 0 || gi == M || gj == 0 || gj == N) {
                w[ID(i, j)] = phi(x, y);
            } else if (i >= 1 && i <= nx && j >= 1 && j <= ny) {
                double S = cell_area(x - 0.5 * h1, x + 0.5 * h1,
                                     y - 0.5 * h2, y + 0.5 * h2);
                double q = (1.0 - S / hh) * inv_eps2;
                Q[ID(i, j)] = q;
                B[ID(i, j)] = S / hh * f_rhs(x, y) + q * phi(x, y);
                Dinv[ID(i, j)] = 1.0 / (2.0 / (h1 * h1) + 2.0 / (h2 * h2) + q);
            }
        }
    }
    EXCHANGE(w);

    // Первый шаг метода
    s0 = 0.0;
#pragma omp parallel for private(j) reduction(+:s0)
    for (i = 1; i <= nx; i++) {
        for (j = 1; j <= ny; j++) {
            size_t k = ID(i, j);
            double Aw = -(w[k + ld] - 2.0 * w[k] + w[k - ld]) / (h1 * h1)
                        - (w[k + 1] - 2.0 * w[k] + w[k - 1]) / (h2 * h2)
                        + Q[k] * w[k];
            r[k] = B[k] - Aw;
            z[k] = Dinv[k] * r[k];
            p[k] = z[k];
            s0 += z[k] * r[k];
        }
    }
    loc[0] = s0;
    MPI_Allreduce(loc, glob, 1, MPI_DOUBLE, MPI_SUM, cart);
    zr = glob[0] * hh;

    for (iter = 1; iter <= max_iter; iter++) {
        EXCHANGE(p);

        // Применяем оператор к направлению спуска
        s0 = 0.0;
#pragma omp parallel for private(j) reduction(+:s0)
        for (i = 1; i <= nx; i++) {
            for (j = 1; j <= ny; j++) {
                size_t k = ID(i, j);
                Ap[k] = -(p[k + ld] - 2.0 * p[k] + p[k - ld]) / (h1 * h1)
                        - (p[k + 1] - 2.0 * p[k] + p[k - 1]) / (h2 * h2)
                        + Q[k] * p[k];
                s0 += Ap[k] * p[k];
            }
        }
        loc[0] = s0;
        MPI_Allreduce(loc, glob, 1, MPI_DOUBLE, MPI_SUM, cart);
        pAp = glob[0] * hh;
        alpha = zr / pAp;

        // Делаем шаг: обновляем решение и невязку
        s0 = s1 = 0.0;
#pragma omp parallel for private(j) reduction(+:s0,s1)
        for (i = 1; i <= nx; i++) {
            for (j = 1; j <= ny; j++) {
                size_t k = ID(i, j);
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                z[k] = Dinv[k] * r[k];
                s0 += p[k] * p[k];
                s1 += z[k] * r[k];
            }
        }
        loc[0] = s0;
        loc[1] = s1;
        MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, cart);

        // Решение почти перестало меняться — заканчиваем
        diff = fabs(alpha) * sqrt(glob[0] * hh);
        if (diff < delta) {
            break;
        }

        // Готовим следующее направление спуска
        beta = glob[1] * hh / zr;
        zr = glob[1] * hh;
#pragma omp parallel for private(j)
        for (i = 1; i <= nx; i++) {
            for (j = 1; j <= ny; j++) {
                size_t k = ID(i, j);
                p[k] = z[k] + beta * p[k];
            }
        }
    }
    if (iter > max_iter) {
        iter = max_iter;
    }

    t1 = MPI_Wtime();

    {
        // Контрольные числа, чтобы сверить версии между собой
        double s[2], g[2], tmax, dt = t1 - t0;
        double c = (i0 <= M / 2 && M / 2 <= i1 && j0 <= N / 2 && N / 2 <= j1)
                       ? w[ID(M / 2 - i0 + 1, N / 2 - j0 + 1)] : 0.0;
        double wc;
        s[0] = 0.0;
        s[1] = -1e300;
        for (i = 1; i <= nx; i++) {
            for (j = 1; j <= ny; j++) {
                s[0] += w[ID(i, j)] * hh;
                if (w[ID(i, j)] > s[1]) {
                    s[1] = w[ID(i, j)];
                }
            }
        }
        MPI_Reduce(&s[0], &g[0], 1, MPI_DOUBLE, MPI_SUM, 0, cart);
        MPI_Reduce(&s[1], &g[1], 1, MPI_DOUBLE, MPI_MAX, 0, cart);
        MPI_Reduce(&c, &wc, 1, MPI_DOUBLE, MPI_SUM, 0, cart);
        MPI_Reduce(&dt, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
        if (rank == 0) {
            printf("M=%d N=%d procs=%d (%dx%d, domain %dx%d) threads=%d "
                   "delta=%g iters=%d time=%.4f s last_diff=%.3e "
                   "sum=%.10f max=%.10f w(0,0)=%.10f mpi_thread=%d\n",
                   M, N, P, Px, Py, nx, ny, nthreads, delta, iter, tmax, diff,
                   g[0], g[1], wc, provided);
        }
    }

    // Собираем всё решение на нулевом процессе
    if (out) {
        if (rank == 0) {
            double *all = calloc((size_t)(M + 1) * (N + 1), sizeof(double));
            int src, ii, jj;

            // Границу нулевой процесс заполняет сам
            for (ii = 0; ii <= M; ii++) {
                for (jj = 0; jj <= N; jj++) {
                    if (ii == 0 || ii == M || jj == 0 || jj == N) {
                        all[(size_t)ii * (N + 1) + jj] =
                            phi(A1 + ii * h1, A2 + jj * h2);
                    }
                }
            }

            // Забираем кусок у каждого процесса и ставим на место
            for (src = 0; src < P; src++) {
                int cc[2], a0, a1, b0, b1, bx, by;
                double *buf;
                MPI_Cart_coords(cart, src, 2, cc);
                split(M - 1, Px, cc[0], &a0, &a1);
                split(N - 1, Py, cc[1], &b0, &b1);
                bx = a1 - a0 + 1;
                by = b1 - b0 + 1;
                buf = malloc((size_t)bx * by * sizeof(double));
                if (src == 0) {
                    for (ii = 0; ii < bx; ii++) {
                        for (jj = 0; jj < by; jj++) {
                            buf[ii * by + jj] = w[ID(ii + 1, jj + 1)];
                        }
                    }
                } else {
                    MPI_Recv(buf, bx * by, MPI_DOUBLE, src, 9, cart,
                             MPI_STATUS_IGNORE);
                }
                for (ii = 0; ii < bx; ii++) {
                    for (jj = 0; jj < by; jj++) {
                        all[(size_t)(a0 + ii) * (N + 1) + b0 + jj] =
                            buf[ii * by + jj];
                    }
                }
                free(buf);
            }

            {
                FILE *fp = fopen(out, "w");
                if (fp) {
                    for (ii = 0; ii <= M; ii++) {
                        for (jj = 0; jj <= N; jj++) {
                            fprintf(fp, "%.6f %.6f %.10f\n", A1 + ii * h1,
                                    A2 + jj * h2, all[(size_t)ii * (N + 1) + jj]);
                        }
                    }
                    fclose(fp);
                }
            }
            free(all);
        } else {
            // Остальные процессы шлют свой кусок нулевому
            double *buf = malloc((size_t)nx * ny * sizeof(double));
            for (i = 0; i < nx; i++) {
                for (j = 0; j < ny; j++) {
                    buf[i * ny + j] = w[ID(i + 1, j + 1)];
                }
            }
            MPI_Send(buf, nx * ny, MPI_DOUBLE, 0, 9, cart);
            free(buf);
        }
    }

    free(w);
    free(r);
    free(z);
    free(p);
    free(Ap);
    free(Q);
    free(B);
    free(Dinv);
    MPI_Type_free(&column);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
