* Minimal LP (2 rows, 6 columns) on which the dual simplex cycled forever with period 4.
* Shrunk from a branch-and-bound node of neos-911970. Cycling needs the unscaled model and the
* warm-start basis {x4, x1} with x2, x3, x5 at their upper bounds; see
* crates/edt-solver-core/tests/dual_simplex_termination.rs, which embeds the same data.
NAME          dual_simplex_harris_cycle
ROWS
 N  obj
 E  r0
 E  r1
COLUMNS
    x0        r0                   1
    x1        r1                   1
    x2        obj           -9.1e-08
    x2        r0               0.461
    x2        r1               0.418
    x3        obj          -3.53e-08
    x3        r0              -0.216
    x3        r1               0.929
    x4        obj           -4.4e-07
    x4        r0                 3.2
    x4        r1              -0.384
    x5        obj          -4.31e-07
    x5        r0              -0.713
    x5        r1                5.07
RHS
    rhs       r0                4.49
    rhs       r1                5.34
BOUNDS
 UP bnd       x0                   2
 UP bnd       x1                   2
 UP bnd       x2                   2
 UP bnd       x3                   2
 MI bnd       x4
 UP bnd       x4                 1.5
 MI bnd       x5
 UP bnd       x5                   1
ENDATA
