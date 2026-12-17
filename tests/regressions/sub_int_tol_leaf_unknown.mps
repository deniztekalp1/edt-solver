NAME          sub_int_tol_leaf_unknown
ROWS
 N  obj
 L  c1
 L  c2
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    x         obj       -1.0
    x         c1        1000000.0
    x         c2        1.0
    y         obj       1.0
    y         c1        -1000000.0
    y         c2        -1.0
    MARK0001  'MARKER'                 'INTEND'
    s         obj       0.5
    s         c1        -1.0
    s         c2        1.0
RHS
    rhs1      c1        999999.5
    rhs1      c2        5.0
BOUNDS
 UI BND1      x         10
 UI BND1      y         10
 UP BND1      s         100.0
ENDATA
