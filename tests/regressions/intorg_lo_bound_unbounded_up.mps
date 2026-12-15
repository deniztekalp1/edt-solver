NAME          intorg_lo_bound_unbounded_up
* Expected OPTIMAL = 10 (x = 1, y = 10).
* Regression for solver-mps clobbering ub to 1.0 on INTORG integer variables
* that specify LO <= 1.0 with no explicit UP bound (root cause of neos-2746589-doon).
ROWS
 N  obj
 L  r1
 G  r2
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    x         r1        10
    x         r2        1
    y         obj       1
    y         r1        -1
    MARK0001  'MARKER'                 'INTEND'
RHS
    rhs       r1        0
    rhs       r2        1
BOUNDS
 UP BND       x         1
 LO BND       y         -5
ENDATA
