NAME          mps_nameless_bounds
* Expected OPTIMAL = -8 (x = 7, y = 1).
* Regression for nameless 3-token (UP x 7) and 2-token (BV y) BOUNDS entries.
ROWS
 N  obj
 L  c1
 L  c2
COLUMNS
    x         obj       -1
    x         c1        1
    y         obj       -1
    y         c2        1
RHS
    rhs1      c1        50
    rhs1      c2        50
BOUNDS
 UP x         7
 BV y
ENDATA
