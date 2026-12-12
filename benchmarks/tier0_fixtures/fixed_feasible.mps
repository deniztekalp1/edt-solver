NAME          fixed_feasible
ROWS
 N  obj
 L  c1
 G  c2
 E  c3
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    x1        obj       3.0            c1        1.0
    x1        c2        1.0            c3        2.0
    MARK0001  'MARKER'                 'INTEND'
    y1        obj      -2.0            c1        1.0
    y1        c2        1.0            c3        1.0
RHS
    rhs1      c1        5.0            c2        2.0
    rhs1      c3        3.5
BOUNDS
 FX bnd1      x1        1.0
 FX bnd1      y1        1.5
ENDATA
