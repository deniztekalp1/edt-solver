NAME          mps_neg_up_infeasible
* Expected INFEASIBLE (default lb = 0 > ub = -5).
* Regression for negative UP bound overriding default lb = 0 to -inf.
ROWS
 N  obj
 L  c1
COLUMNS
    x         obj       -1
    x         c1        1
RHS
    rhs1      c1        50
BOUNDS
 UP BND1      x         -5
ENDATA
