NAME          bnb_general_int_branch
ROWS
 N  obj
 L  r_a
 L  r_b
 E  bal
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    x0        obj       -19.0           r_a       7.0
    x0        r_b       15.0           bal       1.0
    x1        obj       -24.0           r_a       9.0
    x1        r_b       13.0           bal       1.0
    x2        obj       -29.0           r_a       11.0
    x2        r_b       11.0           bal       1.0
    x3        obj       -34.0           r_a       13.0
    x3        r_b       9.0           bal       1.0
    x4        obj       -39.0           r_a       15.0
    x4        r_b       7.0           bal       1.0
    x5        obj       -21.0           r_a       8.0
    x5        r_b       14.0           bal       -1.0
    x6        obj       -26.0           r_a       10.0
    x6        r_b       12.0           bal       -1.0
    x7        obj       -31.0           r_a       12.0
    x7        r_b       10.0           bal       -1.0
    x8        obj       -36.0           r_a       14.0
    x8        r_b       8.0           bal       -1.0
    x9        obj       -41.0           r_a       16.0
    x9        r_b       6.0           bal       -1.0
    MARK0001  'MARKER'                 'INTEND'
    s_pos     obj       3.5            bal       1.0
    s_neg     obj       3.5            bal       -1.0
RHS
    rhs       r_a       87.0           r_b       83.0
    rhs       bal       1.0
BOUNDS
 UI bnd       x0        4.0
 UI bnd       x1        4.0
 UI bnd       x2        4.0
 UI bnd       x3        4.0
 UI bnd       x4        4.0
 UI bnd       x5        4.0
 UI bnd       x6        4.0
 UI bnd       x7        4.0
 UI bnd       x8        4.0
 UI bnd       x9        4.0
 UP bnd       s_pos     5.0
 UP bnd       s_neg     5.0
ENDATA
