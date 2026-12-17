"""Generate a deterministic MPS stress case for presolve and c-MIR aggregation.

    python3 benchmarks/shared_column.py 20000 > /tmp/shared.mps
    target/release/edt-solver solve /tmp/shared.mps --seed 42 --threads 1 --json-out /tmp/shared.json

Each equality shares X and links two adjacent binary variables on a cycle.
All zeros attain the lower bound of zero. At 15,000 rows and above, the
pre-LP feasibility heuristic can find that incumbent before the root solve.
"""


def generate(n: int) -> None:
    if n < 3:
        raise ValueError("a cycle needs at least three rows")
    print("NAME STAR\nROWS\n N OBJ")
    for i in range(n):
        print(f" E R{i}")
    print("COLUMNS\n X OBJ -1")
    for i in range(n):
        print(f" X R{i} 1")
    for i in range(n):
        print(f" Y{i} R{i} 1 R{(i + 1) % n} 1\n Y{i} OBJ 1")
    print("RHS\nBOUNDS\n LO B X -2\n UP B X 0")
    for i in range(n):
        print(f" BV B Y{i}")
    print("ENDATA")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=int)
    generate(parser.parse_args().rows)
