NAME          mps_large_inf_bound
* Expected UNBOUNDED.
* Regression for treating large MPS infinity sentinel bounds (>= 1e20) as finite.
ROWS
 N  obj
 L  c1
COLUMNS
    x         obj       -1
    x         c1        1
RHS
    rhs1      c1        1e25
BOUNDS
 UP BND1      x         1e20
ENDATA
