NAME          near_parallel_rows
* Expected OPTIMAL = 5e9 (x = 5e9, y = 5e9).
* Regression for merge_parallel_rows erroneously merging near-parallel rows
* on unbounded variables (diff = 5e-11, diff * y = 0.25).
ROWS
 N  obj
 E  r1
 E  r2
COLUMNS
    x         r1        1
    x         r2        1
    y         obj       1
    y         r1        1
    y         r2        1.00000000005
RHS
    rhs       r1        10000000000
    rhs       r2        10000000000.25
ENDATA
