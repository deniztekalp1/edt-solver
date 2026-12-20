NAME single_lock_tiny_unfavorable_cost
OBJSENSE
 MIN
ROWS
 N  OBJ
 L  R1
 G  R2
 G  R3
 G  R4
 G  R5
COLUMNS
    M1        'MARKER'                 'INTORG'
    X4        OBJ                  1.0
    X4        R2                   1
    X4        R4                   1
    X5        OBJ                  1.0
    X5        R5                   1
    X5        R4                   1
    M2        'MARKER'                 'INTEND'
    X1        OBJ                  1e-13
    X1        R1                   1
    X1        R2                   1
    X1        R5                   1
    X2        OBJ                  1e-12
    X2        R1                  -1
    X2        R3                   1
    X3        OBJ                  1e-11
    X3        R3                   1
    X3        R4                   1
RHS
    RHS1      R1                   0
    RHS1      R2                   1
    RHS1      R3                   1e14
    RHS1      R4                   0.5
    RHS1      R5                   1
BOUNDS
 UP BND       X1                   1e14
 UP BND       X2                   1e14
 UP BND       X3                   1
 UP BND       X4                   1
 UP BND       X5                   1
ENDATA
