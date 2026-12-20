NAME          VUB_DUAL_AGG_NEG_TINY_COST
ROWS
 N  OBJ
 L  R_VUB
 L  R_DN
 G  R_Y
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    X0        OBJ        1.0e-10
    X0        R_VUB      1.0
    X0        R_DN      -1.0
    Y         OBJ        0.0
    Y         R_VUB     -1.0
    Y         R_Y        1.0
    Z         OBJ        0.0
    Z         R_DN       1.0
    MARK0001  'MARKER'                 'INTEND'
RHS
    RHS1      R_Y        1.0
BOUNDS
 BV BND1      X0
 BV BND1      Y
 BV BND1      Z
ENDATA
