NAME          bnb_pigeonhole_infeas
ROWS
 N  obj
 G  demand
 L  e_0_1
 L  e_0_2
 L  e_1_2
 L  e_3_4
 L  e_3_5
 L  e_4_5
 L  e_6_7
 L  e_6_8
 L  e_7_8
 L  e_9_10
 L  e_9_11
 L  e_10_11
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    x0        obj       1.0            demand    1.0
    x0        e_0_1      1.0
    x0        e_0_2      1.0
    x1        obj       1.0            demand    1.0
    x1        e_0_1      1.0
    x1        e_1_2      1.0
    x2        obj       1.0            demand    1.0
    x2        e_0_2      1.0
    x2        e_1_2      1.0
    x3        obj       1.0            demand    1.0
    x3        e_3_4      1.0
    x3        e_3_5      1.0
    x4        obj       1.0            demand    1.0
    x4        e_3_4      1.0
    x4        e_4_5      1.0
    x5        obj       1.0            demand    1.0
    x5        e_3_5      1.0
    x5        e_4_5      1.0
    x6        obj       1.0            demand    1.0
    x6        e_6_7      1.0
    x6        e_6_8      1.0
    x7        obj       1.0            demand    1.0
    x7        e_6_7      1.0
    x7        e_7_8      1.0
    x8        obj       1.0            demand    1.0
    x8        e_6_8      1.0
    x8        e_7_8      1.0
    x9        obj       1.0            demand    1.0
    x9        e_9_10     1.0
    x9        e_9_11     1.0
    x10       obj       1.0            demand    1.0
    x10       e_9_10     1.0
    x10       e_10_11    1.0
    x11       obj       1.0            demand    1.0
    x11       e_9_11     1.0
    x11       e_10_11    1.0
    MARK0001  'MARKER'                 'INTEND'
RHS
    rhs       demand    5.0
    rhs       e_0_1      1.0
    rhs       e_0_2      1.0
    rhs       e_1_2      1.0
    rhs       e_3_4      1.0
    rhs       e_3_5      1.0
    rhs       e_4_5      1.0
    rhs       e_6_7      1.0
    rhs       e_6_8      1.0
    rhs       e_7_8      1.0
    rhs       e_9_10     1.0
    rhs       e_9_11     1.0
    rhs       e_10_11    1.0
BOUNDS
 BV bnd       x0
 BV bnd       x1
 BV bnd       x2
 BV bnd       x3
 BV bnd       x4
 BV bnd       x5
 BV bnd       x6
 BV bnd       x7
 BV bnd       x8
 BV bnd       x9
 BV bnd       x10
 BV bnd       x11
ENDATA
