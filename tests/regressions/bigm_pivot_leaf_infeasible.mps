NAME bigm_pivot_leaf_infeasible
ROWS
 N obj
 L m1_5
 G l1_5
 L a1_6
 L m1_6
 G s1_6
 E D5
COLUMNS
    M1 'MARKER' 'INTORG'
    z1_5 m1_5 -10000000000.0
    z1_5 l1_5 -10000000000.0
    z1_5 s1_6 1.0
    z1_6 m1_6 -10000000000.0
    z1_6 s1_6 -1.0
    s1_6 obj 10000.0
    s1_6 s1_6 1.0
    M2 'MARKER' 'INTEND'
    P1 l1_5 -0.5
    P1 a1_6 -1.0
    p1_5 obj 5.0
    p1_5 m1_5 1.0
    p1_5 l1_5 1.0
    p1_5 D5 1.0
    p1_6 obj -3.0
    p1_6 a1_6 1.0
    p1_6 m1_6 1.0
    x5 obj 60.0
    x5 D5 1.0
RHS
    RHS l1_5 -10000000000.0
    RHS D5 6493.0
BOUNDS
 UP BND P1 6551.0
 UP BND z1_5 1.0
 UP BND z1_6 1.0
 UP BND s1_6 1.0
ENDATA
