NAME          mps_mi_unbounded_up
* Expected OPTIMAL = -5 (x = 5).
* Regression for MI bound setting ub = 0.0 instead of leaving ub = +inf.
ROWS
 N  obj
 L  c1
COLUMNS
    x         obj       -1
    x         c1        1
RHS
    rhs1      c1        5
BOUNDS
 MI BND1      x
ENDATA
