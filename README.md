# Distributed Conjugate Gradient

An implementation and evaluation of the Conjugate Gradient algorithm using MPI
and BLAS.

`cgrad` solves $Ax = b$ for a sparse, symmetric positive definite matrix $A$
read from a Matrix Market file. The rows of $A$ are split across MPI ranks;
each rank stores its rows in the Blocked-ELL format and multiplies them with
BLAS.

## Requirements

- CMake 4.2 or newer
- A C++23 compiler (tested with GCC 15)
- MPI (tested with Open MPI 5)
- OpenBLAS, found through `pkg-config`

## Building

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The executable is `build/src/cgrad`. Use the `Release` build type for
benchmarks: without it, CMake compiles without optimizations.

## Test matrices

The solver reads real, symmetric matrices in Matrix Market coordinate format,
such as the ones from the [SuiteSparse Matrix Collection](https://sparse.tamu.edu).
The benchmark used these three:

| Matrix | Rows | Stored entries |
|---|---:|---:|
| [Boeing/bcsstk34](https://sparse.tamu.edu/Boeing/bcsstk34) | 588 | 11 003 |
| [Boeing/msc10848](https://sparse.tamu.edu/Boeing/msc10848) | 10 848 | 620 313 |
| [Oberwolfach/gyro](https://sparse.tamu.edu/Oberwolfach/gyro) | 17 361 | 519 260 |

Download them into `data/`, one directory per matrix:

```sh
cd data
for m in Boeing/bcsstk34 Boeing/msc10848 Oberwolfach/gyro; do
    curl -L "https://sparse.tamu.edu/MM/$m.tar.gz" | tar xz
done
```

This creates `data/<name>/<name>.mtx`.

## Running

```sh
mpirun -np 4 build/src/cgrad -b 8 -n 10000 -t 1e-6 data/msc10848/msc10848.mtx
```

| Option | Meaning | Default |
|---|---|---|
| `-b`, `--block-size N` | Blocked-ELL block size | 4 |
| `-n`, `--max-iter N` | maximum number of iterations | 1000 |
| `-t`, `--tol EPS` | tolerance on the relative residual $\|r\| / \|b\|$ | 1e-8 |
| `-o`, `--output FILE` | write the solution $x$ to FILE (Matrix Market array) | |

The right-hand side is $b = A x^*$ with the known solution
$x^* = (1, \dots, 1)$, and the solver starts from $x = 0$. Rank 0 prints:

```
matrix:     data/bcsstk34/bcsstk34.mtx (588 x 588, 11003 stored entries)
ranks:      128, block size 16
converged:  yes after 466 iterations
residual:   8.344e-07 (||r|| / ||b||)
error:      5.507e-04 (max |x - x*|)
time:       0.032206 s (6.911e-05 s/iteration)
```

The time covers only the solve, not reading the file. It is measured between
a barrier and the slowest rank. The exit code is 0 if the solver converged,
2 if it reached the iteration limit, and 1 on error.

## Benchmark

`scripts/benchmark.pbs` is an OpenPBS job that runs the solver over every
combination of node count, ranks per node and block size. It repeats each
combination several times and collects the results in one CSV file. It assumes
Open MPI and loads the `openmpi` and `openblas` environment modules. Adjust the
`module load` lines, and the queue and project directives, for your cluster.

Build `cgrad` on the cluster, then submit the job from the repository root,
once per matrix:

```sh
qsub -v DATA_DIR=data/gyro scripts/benchmark.pbs
```

The job runs every `*.mtx` in `DATA_DIR`. To narrow or widen the sweep, set
these variables with `qsub -v`, without editing the script:

| Variable | Meaning | Default |
|---|---|---|
| `DATA_DIR` | directory with the `.mtx` files | `data` |
| `NODES` | node counts | `1 2 3 4` |
| `RANKS_PER_NODE` | MPI ranks per node | `1 2 4 8 16 32 64 128` |
| `BLOCK_SIZES` | Blocked-ELL block sizes | `1 2 4 8 16` |
| `REPS` | repetitions of each combination | 3 |
| `MAX_ITER` | maximum number of iterations | 10000 |
| `TOL` | relative residual tolerance | `1e-8` |
| `RUN_TIMEOUT` | time limit of each run, in seconds | 900 |
| `CORES_PER_NODE` | cores per node | 128 |

For example:

```sh
qsub -v DATA_DIR=data/gyro,RANKS_PER_NODE="1 2 8 32 64",BLOCK_SIZES="1 2 4 8 16 32",TOL=1e-6,RUN_TIMEOUT=120 \
    scripts/benchmark.pbs
```

The `select` line at the top of the script asks for 4 nodes with 128 cores
each. Change it if `NODES` or `CORES_PER_NODE` change.

Each job writes to `results/<job id>/`:

- `results.csv`: one row per run, with matrix, size, nodes, ranks per node,
  block size, repetition, status (`ok`, `timeout` or `error`), whether it
  converged, iterations, residual, error and time;
- `logs/`: the output of each run;
- `info.txt`: date, commit, hosts, the sweep parameters and the MPI version.

Each rank runs one BLAS thread (`OPENBLAS_NUM_THREADS=1`) and is bound to a
core (`--bind-to core`), so all the parallelism comes from MPI.

## Implementation

| File | Contents |
|---|---|
| `src/cgrad.cpp` | command line, test problem, timing and output |
| `src/solver.{hpp,cpp}` | the distributed conjugate gradient |
| `src/linalg.{hpp,cpp}` | partitioning, Blocked-ELL matrix, matrix-vector product, dot product and vector gather |
| `src/mmio.{hpp,cpp}` | Matrix Market reader and vector writer |

### Data distribution

The matrix is split by rows into contiguous ranges aligned to whole block
rows (`partition`). The block rows are spread evenly across the ranks, and the
first ranks get one more when they don't divide evenly. Each rank reads the
file and keeps only the entries of its own rows. Symmetric files store one
triangle, so an entry $(i, j)$ also yields $(j, i)$. The full matrix is never
assembled on a single rank.

The vectors are distributed as follows:

- `b` and `p` are full on every rank. The local matrix-vector product reads
  every column, so it needs all of `p`.
- `r`, `Ap` and `x` hold only the rank's own rows.

### Blocked-ELL storage

Each rank stores its rows in the
[Blocked-ELL](https://docs.nvidia.com/cuda/archive/12.2.0/cusparse/storage-formats.html#blocked-ellpack-blocked-ell)
format (`sparse_matrix`):

- rows are grouped into block rows of `b` rows;
- every block row stores the same number of dense `b x b` blocks: the most
  any block row of the rank needs. Block rows with fewer blocks are padded;
- `col_ind` holds the block column of each slot, or a padding marker;
- `values` is one dense, row-major array in which each block is a submatrix
  with leading dimension `blocks_per_row * b`.

The matrix-vector product calls `cblas_dgemv` once per block, directly on the
submatrix inside `values`, without copying it. It skips padded slots, so the
padding costs memory but no computation.

### Conjugate gradient

Each iteration does one local matrix-vector product, three `axpy`-type updates
and the following communication:

| Operation | MPI call | Data |
|---|---|---|
| $p^T A p$ | `MPI_Allreduce` | 1 double |
| $r^T r$ | `MPI_Allreduce` | 1 double |
| complete `p` on every rank | `MPI_Allgatherv` (`MPI_IN_PLACE`) | $n$ doubles in total |

The first iteration needs no gather, because $p_0 = b$ is already full on
every rank. `x` is gathered once, after the loop. If $p^T A p \le 0$, the
matrix is not positive definite, and every rank throws at the same time. The
value comes from an allreduce, so all ranks see the same one and none is left
waiting in a collective.
