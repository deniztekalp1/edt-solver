NAME          vub_tiny_coeff_large_range
ROWS
 N  OBJ
 L  CAP
 L  VUB0
 L  VUB1
 L  LOCK_S
 L  ONE
COLUMNS
    Y0        OBJ      -2.0
    Y0        CAP       1.0
    Y0        VUB0      1.0
    Y0        LOCK_S    1.0
    Y1        OBJ      -2.0
    Y1        CAP       1.0
    Y1        VUB1      1.0
    Y1        LOCK_S    1.0
    S         VUB0     -1e-12
    S         LOCK_S    1e-12
    MARKER    'MARKER'                 'INTORG'
    Z0        OBJ       1.5
    Z0        VUB0     -4.0
    Z0        ONE       1.0
    Z1        OBJ       2.0
    Z1        VUB1     -4.0
    Z1        ONE       1.0
    MARKER    'MARKER'                 'INTEND'
RHS
    RHS       CAP       5.0
    RHS       VUB0      0.0
    RHS       VUB1      0.0
    RHS       LOCK_S    8.0
    RHS       ONE       1.0
BOUNDS
 UP BND       Y0        4.0
 UP BND       Y1        6.0
 UP BND       S         2e12
 BV BND       Z0
 BV BND       Z1
ENDATA
