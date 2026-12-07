# Benchmarks and Frozen Performance Budgets

This directory holds the runtime, first-use (TTFX), and v2-vs-v3 differential benchmark harnesses together with the frozen performance and compiler budgets enforced in CI.

## Harnesses and Commands

```sh
# End-to-end solve benchmarks (elapsed time + accepted/rejected step counts)
make benchmark-solve
julia --project=benchmark -t 1 --gcthreads=1 benchmark/runtime/solve.jl --samples 5

# Same-run interleaved base-vs-head comparison (used by .github/workflows/Benchmarks.yml on PRs)
julia --project=benchmark -t 1 --gcthreads=1 benchmark/runtime/compare.jl \
  --base origin/main --head . --repeats 2 --samples 5 --threads 1 --fail-on-regression

# Isolated v2 vs v3 differential comparison (separate environments and processes)
julia --project=benchmark -t 1 --gcthreads=1 benchmark/v2_comparison/compare_v2.jl \
  --v2-source git:upstream/main --samples 5 --ttfx-repeats 2 --threads 1

# Fresh-process first-use latency across workloads/
make ttfx

# Microbenchmarks (primitives, interpreter, core, tracking, compile modes)
make benchmark

# Load-time invalidation ceiling and retargeting / ResultIterator budgets
make invalidations
make budgets
```

## CI Regression Policy

Pull requests compare PR base against PR head on the same runner instead of comparing against cached cross-runner history:

- **Runtime (`.github/workflows/Benchmarks.yml`)**: Runs `benchmark/runtime/compare.jl` on 10 representative end-to-end cases (`total_degree_katsura4_interpreted`, `total_degree_katsura4_compiled`, `polyhedral_cyclic5_interpreted`, `polyhedral_cyclic5_compiled`, `parameter_continuation_katsura4`, `parameter_sweep_katsura3`, `subspace_sweep_intrinsic`, `monodromy_katsura3_serial`, `regeneration_sphere_plane`, `certify_cyclic5`) with 2 interleaved rounds of 5 steady samples at `-t 1 --gcthreads=1`. Warns at `1.3x`, fails at `1.7x`, and fails on any solution-count mismatch or non-finite ratio. Publishes the full markdown table to `$GITHUB_STEP_SUMMARY`.
- **TTFX (`.github/workflows/TTFX.yml`)**: Runs `julia-actions/julia-ttfx-check` on `benchmark/ttfx/ttfx_check.jl` (total degree, polyhedral, and parameter continuation).
- **Static, invalidation, and allocation gates (`.github/workflows/Quality.yml`)**: Runs `aqua`, `allocations`, `budgets`, `concrete_types`, `explicit_imports`, `inference`, `instruction_count`, `invalidations`, `specialization`, and `StrictMode`.

## Isolated v2 vs v3 Comparison

Measured on Julia `1.13.4` (`-t 1 --gcthreads=1`), comparing v2 `v2.24.1` (`upstream/main` `cfe6f044`, default `mixed` compilation) against v3 `v3.0.0-DEV` (`049046e5`, default `interpreted` evaluation, zero per-system codegen) in isolated environments and separate processes (`5` steady samples, `2` fresh-process TTFX samples):

| Workload | v2 TTFX (s) | v3 TTFX (s) | TTFX v2/v3 | v2 steady (ms) | v3 steady (ms) | Steady v2/v3 | Steps (v2/v3) | Sols (v2/v3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `total_degree_katsura4` | 42.414 | 1.088 | 38.98x | 9.10 | 7.08 | 1.29x | 759 / 838 | 16 / 16 |
| `total_degree_katsura5` | 37.442 | 1.058 | 35.40x | 14.89 | 19.87 | 0.75x | 1572 / 1910 | 32 / 32 |
| `polyhedral_cyclic5` | 63.317 | 1.823 | 34.73x | 33.29 | 32.53 | 1.02x | 4558 / 3739 | 70 / 70 |
| `polyhedral_cyclic6` | 71.042 | 2.013 | 35.29x | 195.66 | 130.29 | 1.50x | 13182 / 10588 | 156 / 156 |
| `parameter_continuation_katsura4` | 53.795 | 2.338 | 23.01x | 7.57 | 1.63 | 4.64x | 238 / 237 | 16 / 16 |
| `monodromy_katsura3` | 50.028 | 12.157 | 4.12x | 8.93 | 6.60 | 1.35x | 32 / 32 | 8 / 8 |
| `certify_katsura4` | 59.086 | 9.035 | 6.54x | 4.56 | 0.34 | 13.39x | - / - | 16 / 16 |

Key observations:
- Solution counts match v2 identically on all 7 workloads.
- First-solve TTFX is `4.1x` to `39.0x` faster in v3 (`1.06 s` to `2.34 s` on core continuation routes vs `37.4 s` to `71.0 s` in v2).
- Steady-state runtime in v3's default `interpreted` mode beats v2 (`mixed`) on 6 of 7 workloads (`1.02x` to `13.39x`). On `total_degree_katsura5`, v3 takes `1910` vs `1572` steps (`1.21x` more steps), accounting for most of the `0.75x` ratio against v2's compiled evaluation.

## Net Benefit of `src/precompile.jl`

Measured on Julia `1.13.4` (`-t 1 --gcthreads=1`, median of 3 fresh processes per workload) comparing `src/precompile.jl` disabled (`OFF`) against the shipped workload (`ON`). Standalone `using HomotopyContinuation` load time increases from `1.493 s` (`OFF`) to `2.254 s` (`ON`, `+0.761 s`), while first-solve latency drops by `38.3 s` to `76.0 s`:

| Workload | OFF load (s) | OFF first (s) | OFF total (s) | ON load (s) | ON first (s) | ON total (s) | Net delta (s) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `total_degree_interpreted_serial` | 1.436 | 48.065 | 49.501 | 1.634 | 0.351 | 2.005 | -47.496 | 24.69x |
| `polyhedral_interpreted_serial` | 1.382 | 77.749 | 79.185 | 2.252 | 0.856 | 3.160 | -76.025 | 25.06x |
| `parameter_interpreted_serial` | 1.407 | 39.223 | 40.612 | 1.560 | 0.721 | 2.274 | -38.338 | 17.86x |
| `monodromy_serial` | 1.383 | 43.200 | 44.600 | 1.514 | 0.697 | 2.201 | -42.399 | 20.26x |
| `ttfx_check (3 default routes)` | 1.363 | 63.021 | 64.424 | 1.579 | 1.511 | 3.090 | -61.334 | 20.85x |

Because `src/precompile.jl` reduces total load-plus-first-solve latency by `17.9x` to `25.1x` for less than `0.8 s` of load overhead, it is retained.

## Frozen Compiler, Invalidation, and Allocation Budgets

### Load-Time Method Invalidations (`test/quality/invalidations.jl`)

Measured on `using HomotopyContinuation` after preloading all direct dependencies and weak dependencies (`deps` and `weakdeps` in `Project.toml`):

| Metric | Measured (Julia 1.13.4) | Enforced Ceiling |
| --- | ---: | ---: |
| Package-owned invalidation groups (`src/`, `ext/`) | 0 | `== 0` |
| Package-owned invalidated backedges | 0 | `== 0` |
| Total invalidated backedges (incl. Moshi `@data` `variants`) | 3 | `<= 3` |
| Total root method-table invalidations | 3 | `<= 3` |

### Retargeting, Sweep-Step, and `ResultIterator` Budgets (`test/quality/budgets.jl`)

Measured on Julia `1.13.4` inside typed functions after warmup:

| Operation | Measured (bytes) | Enforced Ceiling |
| --- | ---: | ---: |
| `start_parameters!` / `target_parameters!` / `set_parameters!` (`ParameterHomotopy` & `AffineChartHomotopy`) | 0 | `== 0` |
| `set_parameters!` + `track!` on `Tracker` and `EndgameTracker` | 0 | `== 0` (Julia >= 1.11) |
| `Sweep` marginal allocation per extra target (2 paths, 1 vs 10 targets) | 7,823 | `<= 16,384` (and `a10 < 5 * a1`) |
| `target_parameters!` on cached `IntrinsicSubspaceHomotopy` / `ExtrinsicSubspaceHomotopy` | 0 | `== 0` (Julia >= 1.11) |
| `set_subspaces!` on cached subspace homotopy (`gamma = 1`) | 0 | `== 0` (Julia >= 1.11) |
| `set_subspaces!` on cached subspace homotopy (non-unit `gamma`) | 13,304 | `<= 32,768` |
| `target_parameters!` on uncached subspace homotopy (Grassmannian SVD, 3D codim-2) | 72,072 / 75,248 | `<= 128,000` |
| `ResultIterator` first `iterate` (`N = 4` vs `N = 256` start paths) | 15,472 / 15,472 | `<= 65,536` and `<= first4 + 1,024` |
| `ResultIterator` subsequent `iterate` (`N = 4` vs `N = 256` start paths) | 496 / 496 | `<= 2,048` and `<= next4 + 256` |
| `ResultIterator` first / next `iterate` on 81-path `TotalDegree` system | 21,056 / 656 | `<= 65,536` / `<= 2,048` |

### Tracking Specialization and Code-Size Contracts

- **Specialization invariance (`test/quality/specialization.jl`)**: After warming up on `workloads/`, solving fresh systems across varying identities, dimensions (`n = 2, 3, 4`), front ends (`@polyvar` vs `@var`), compile modes (`INTERPRETED`, `COMPILED`, `COMPILED_ALL`), and routes compiles `0` new `Core.MethodInstance`s in `src/tracking/`.
- **Tape instruction counts (`test/quality/instruction_count.jl`)**: Enforces exact per-system upper bounds across 26 cyclic, chain, dense quadratic, and random sparse polynomial systems alongside ground-truth evaluation and Jacobian checks.
