"""Exercise overlapping FMCS calls in one process. See benchmarks/README.md."""

import argparse
from concurrent.futures import ThreadPoolExecutor

from rdkit import Chem

from fastmapper.atoms import heavy_view
from fastmapper.mcs import Search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=150)
    args = parser.parse_args()
    if min(args.iterations, args.workers) < 1:
        parser.error("iterations and workers must be positive")

    groups = [
        "C",
        "CC",
        "CCC",
        "OC",
        "OCC",
        "CN",
        "CCN",
        "N",
        "F",
        "Cl",
        "Br",
        "c3ccccc3",
        "c3ccncc3",
    ]
    inputs = [
        heavy_view(Chem.MolFromSmiles(f"c1ccc2[nH]c({group})nc2c1")).ToBinary() for group in groups
    ]
    with ThreadPoolExecutor(args.workers) as pool:
        for step in range(args.iterations):
            # Rebuild fresh ring caches each time, sharing molecules within
            # a single search across charge-class and scaffold seed groups.
            search = Search([Chem.Mol(blob) for blob in inputs], 1, pool)
            if len(search.groups[0]) < 2:
                raise RuntimeError("Expected two overlapping seed groups")
            if step % 50 == 0:
                search.evaluate([(0, j) for j in range(1, len(inputs))])


if __name__ == "__main__":
    main()
