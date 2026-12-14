NAME          inf_unbd
* Expected INFEASIBLE. Each binary triangle admits at most one selection.
* Demand requires three. The LP admits all halves with z unbounded above.
ROWS
 N  obj
 G  demand
 L  r01
 L  r02
 L  r12
 L  r34
 L  r35
 L  r45
COLUMNS
    x0        demand    1
    x0        r01       1
    x0        r02       1
    x1        demand    1
    x1        r01       1
    x1        r12       1
    x2        demand    1
    x2        r02       1
    x2        r12       1
    x3        demand    1
    x3        r34       1
    x3        r35       1
    x4        demand    1
    x4        r34       1
    x4        r45       1
    x5        demand    1
    x5        r35       1
    x5        r45       1
    z         obj       -1
RHS
    rhs       demand    3
    rhs       r01       1
    rhs       r02       1
    rhs       r12       1
    rhs       r34       1
    rhs       r35       1
    rhs       r45       1
BOUNDS
 BV bnd       x0
 BV bnd       x1
 BV bnd       x2
 BV bnd       x3
 BV bnd       x4
 BV bnd       x5
ENDATA
