NAME          probe_lift_lost_term
* Expected OPTIMAL = 11 (v0=v1=v7=1). Exhaustively enumerated.
* Regression: probe lift leaves an explicit 0.0 entry, substitute_col_in_rows
* merges into it without updating col_rows, and a later substitution skips the row.
ROWS
 N  obj
 E  r0
 E  r1
 L  r2
 L  r3
 E  r4
 G  r5
 E  r6
COLUMNS
    M0  'MARKER'  'INTORG'
    v0 obj 3
    v0 r3 1
    v0 r5 1
    v0 r6 1
    v1 obj 2
    v1 r1 1
    v1 r4 1
    v1 r5 1
    v2 obj 11
    v2 r1 1
    v3 obj 10
    v3 r0 1
    v3 r3 1
    v3 r4 1
    v3 r5 1
    v4 obj 4
    v4 r0 1
    v4 r3 1
    v4 r4 1
    v4 r6 1
    v5 obj 9
    v5 r3 1
    v5 r4 1
    v5 r6 1
    v6 obj 9
    v6 r1 1
    v6 r2 1
    v6 r5 1
    v6 r6 1
    v7 obj 6
    v7 r0 1
    v7 r2 1
    M1  'MARKER'  'INTEND'
RHS
    rhs r0 1
    rhs r1 1
    rhs r2 1
    rhs r3 1
    rhs r4 1
    rhs r5 1
    rhs r6 1
BOUNDS
 LO bnd v0 0
 UP bnd v0 1
 LO bnd v1 0
 UP bnd v1 1
 LO bnd v2 0
 UP bnd v2 1
 LO bnd v3 0
 UP bnd v3 1
 LO bnd v4 0
 UP bnd v4 1
 LO bnd v5 0
 UP bnd v5 1
 LO bnd v6 0
 UP bnd v6 1
 LO bnd v7 0
 UP bnd v7 1
ENDATA
