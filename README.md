# FastMapper

[English](README.md) | [日本語](README.ja.md)

[![CI](https://github.com/ytworks/FastMapper/actions/workflows/ci.yml/badge.svg)](https://github.com/ytworks/FastMapper/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

FastMapper plans ligand transformations for relative binding free energy (RBFE) calculations. It takes a CSV of IDs and SMILES, a 3D SDF of one bound reference ligand and a receptor PDB in the same coordinate frame. It writes the selected ligand pairs, an all-atom pose for every ligand and an atom map for every pair. For [OpenFE](docs/openfe.md) and [cuFEP](docs/cufep.md) it can also build both legs of every pair, check them and run a short test simulation. Each ligand keeps one pose and one atom order across the whole network.

## Overview

A run has four stages.

1. Read the inputs, match the reference SDF to a CSV row by structure and check charge, stereochemistry and the receptor frame.
2. Search common cores among fingerprint neighbors and build each ligand's pose in the receptor frame, restrained to the reference.
3. Score the candidate pairs, select a spanning forest and add cycles within a pair budget. Virtual intermediates are added where they join components or replace a difficult transformation.
4. Optionally, `fastmapper-fep prepare` builds the complex and solvent legs for OpenFE or cuFEP, checks them and writes launchers. It never starts a production run.

There are three ways to set the number of pairs.

- **Fewest calculations**: `--tree-only` builds a maximum-weight spanning forest from the input ligands alone. A connected series of N ligands needs N−1 pairs.
- **Cycles for checking**: this is the default. Before any intermediate is added, the budget is fixed at N−C plus 25% of that number, rounded up, for N input ligands in C components. The budget goes first to joining components and improving difficult transformations. The rest is spent on cycles.
- **Fixed budget**: pass a number such as `--budget 30`. The run can end below the budget when too few candidates meet the quality criteria. A budget below the minimum needed to connect each component is an error.

The budget counts ligand transformations. The number of jobs, including complex and solvent legs, λ windows and repeats, depends on the simulation protocol.

Main features:

- **All-atom poses in the receptor frame.** The heavy-atom coordinates and supplied hydrogens of the reference are kept. Each ligand has one pose that all its pairs share.
- **Sparse search.** Maximum common substructure (MCS) searches run only for fingerprint neighbors, and a core shared by a series is reused as a seed.
- **Strict atom maps.** Element, formal charge, isotope, aromaticity, bond order, ring membership, tetrahedral stereo and double-bond geometry are checked. A map never cuts a ring system.
- **Auditable network.** Only ligands of equal net charge are connected. The report lists components, isolates, bridges and an atom-map check for every cycle.
- **Virtual intermediates** that join components or replace difficult transformations within the same budget.
- **Optional NVIDIA GPU search** through nvMolKit. GPU results are candidates. They are validated on CPU, and the CPU takes over if the GPU stalls.
- **Engine preparation** for OpenFE and cuFEP with endpoint energy checks and a short test simulation on representative pairs.

## Status, validation and limits

The current version is 0.2.2. The following has been checked on three series (TYK2, p38 and HIF2α, 79 ligands) from the [OpenFF Protein-Ligand Benchmark](https://github.com/openforcefield/protein-ligand-benchmark). These series were also used during development. The [benchmark report](benchmarks/README.md) (Japanese) gives the conditions and the full results.

- **Poses.** Starting from one reference ligand per target, 73 of the 76 other ligands were placed within 2 Å heavy-atom RMSD of the benchmark coordinates (TYK2 12/12, p38 25/28, HIF2α 36/36). The benchmark coordinates of these ligands were not used until scoring.
- **Network.** The defaults selected 88 pairs with 11 independent cycles. TYK2 and p38 are each connected. HIF2α remains split into 3 components.
- **Engines.** OpenFE prepared 88 pairs and cuFEP prepared 85, including replacements from alternative pairs. All 346 systems were built, all 692 endpoint energies were finite, and 10 representative pairs ran short CPU dynamics. For TYK2, p38 and HIF2α the prepared networks have 1, 2 and 3 components with OpenFE and 1, 2 and 15 with cuFEP.
- **Tests.** CI runs the CPU test suite in both RDKit stereo perception modes.

The following has not been checked or is known to fail.

- Binding poses have not been validated on independent series, and the accuracy of ΔΔG has not been evaluated. Production simulations are outside the tests.
- On an RTX PRO 6000 Blackwell with nvMolKit 0.8.0, no GPU candidate was adopted for the three series. The GPU batches timed out or ended with a CUDA error. FastMapper finished on CPU and selected the same 88 pairs. Use `--backend cpu` on this setup. The cause is unknown.
- AM1-BCC charge assignment sometimes fails for one HIF2α ligand, which changes the prepared pairs. Partial charges of one p38 ligand differed by up to 0.0591 e between runs. Compare the saved charges before a production run.

FastMapper is intended for a series of analogs that share one binding mode. Keep these limits in mind.

- The receptor is static and its repulsion is simplified. Contributions of crystal waters, protein rearrangement and metal coordination are not modeled.
- Scores are heuristics for choosing pairs. FastMapper does not guarantee the exact maximum common substructure, the correct binding pose or the smallest free-energy error.
- Transformations between ligands of different net charge are not planned. cuFEP preparation accepts neutral ligands only.
- The test simulation checks the execution path and the initial state. Judging ΔΔG needs enough sampling, convergence and overlap checks and a comparison with independent measurements.
- Virtual intermediates are unmeasured molecules. Review their protonation state, binding mode and stability before use.

## Installation

FastMapper needs Python 3.11 or later. The CPU version also runs on macOS with Apple Silicon. Install it from a clone of this repository. The example uses Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ytworks/FastMapper.git
cd FastMapper
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[dev]'
```

In an existing environment, `python -m pip install .` also works. The dependencies are RDKit, NumPy, SciPy and NetworkX.

The optional parts are installed separately, and each engine needs its own environment. Their guides are in Japanese, and the commands in them can be copied as they are.

| Part | Requirements | Guide |
|---|---|---|
| GPU search | Linux x86_64, an NVIDIA GPU with compute capability 7.0 or later, a driver for CUDA 12.6 or later, nvMolKit 0.8.0 | [docs/gpu.md](docs/gpu.md) |
| OpenFE | OpenFE 1.13.0 exactly, OpenMM, PDBFixer, AmberTools | [docs/openfe.md](docs/openfe.md) |
| cuFEP | The cuFEP RBFE environment with OpenMM, OpenFF Toolkit, PDBFixer, AmberTools, Kartograf and LOMAP | [docs/cufep.md](docs/cufep.md) |

### Docker

The [Dockerfile](docker/Dockerfile) of the official images is in this repository. No pre-built image is published.

`fastmapper:cufep` goes on top of an image of cuFEP, which you build first. The checks of FastMapper ran on cuFEP revision [9a7fbe9](https://github.com/ytworks/cuFEP/tree/9a7fbe9896a4dcee34b9a0a01d0c9c5dc7a8f7ba). Its image installs its packages from a lock. Build that revision outside this repository. The [cuFEP README](https://github.com/ytworks/cuFEP#installation) explains the options of this build and the NVIDIA runtime it downloads. Skip this step if you do not use cuFEP.

```bash
git clone https://github.com/ytworks/cuFEP.git
git -C cuFEP checkout 9a7fbe9896a4dcee34b9a0a01d0c9c5dc7a8f7ba
docker build -f cuFEP/docker/Dockerfile -t cufep:9a7fbe9 cuFEP
```

Then build the images of FastMapper from the root of this repository.

```bash
docker build -f docker/Dockerfile -t fastmapper:cpu .
docker build -f docker/Dockerfile --target openfe -t fastmapper:openfe .
docker build -f docker/Dockerfile --target cufep \
  --build-arg CUFEP_IMAGE=cufep:9a7fbe9 -t fastmapper:cufep .
```

| Image | Contents | Platform |
|---|---|---|
| `fastmapper:cpu` | FastMapper for pose generation and planning on CPU. About 0.6 GB | linux/amd64, linux/arm64 |
| `fastmapper:openfe` | FastMapper in the OpenFE 1.13.0 environment, for preparation and production with OpenFE. About 7.6 GB | linux/amd64 |
| `fastmapper:cufep` | FastMapper on top of the cuFEP image named by `CUFEP_IMAGE` | linux/amd64 |

The packages of `fastmapper:cpu` and `fastmapper:openfe` are fixed by locks with checksums. The packages of `fastmapper:cufep` are those of the cuFEP image below it. With another image in `CUFEP_IMAGE`, the versions and how far they are fixed follow that image, and the checks of FastMapper do not cover it. The build stops if that image lacks the packages for relative binding free energies. The build of `fastmapper:openfe` stops on an architecture other than amd64. On ARM, `--platform linux/amd64` builds and runs it under emulation, which was not tested. The GPU search with nvMolKit is not in the images.

The images have no entry point, so the commands of this README run unchanged behind `docker run`. The function below mounts the current folder at `/work` and runs as the calling user, so the results belong to you.

```bash
fm() { docker run --rm --init -u "$(id -u):$(id -g)" -v "$PWD":/work fastmapper:cpu "$@"; }
fm fastmapper --csv ligands.csv --reference reference.sdf --pdb protein.pdb \
  --out results/run01 --backend cpu --workers 4
```

- Keep the inputs in the mounted folder and give `--out` as a new folder below it. The output cannot be the mounted folder itself.
- The exit codes 0, 3 and 2 are returned unchanged. Docker reports its own failures with 125 to 127.
- With [rootless Docker](https://docs.docker.com/engine/security/rootless/), where your own user runs the daemon, replace `-u "$(id -u):$(id -g)"` with `-u 0:0`. User 0 in the container is then your user on the host, and any other user cannot write to your folder. The same holds for the functions in the engine guides.
- For engine preparation, use `fastmapper:openfe` with `--engine openfe` and `fastmapper:cufep` with `--engine cufep`. The guides for [OpenFE](docs/openfe.md) and [cuFEP](docs/cufep.md) give the commands. With cuFEP, the backend is chosen during preparation, so the guide shows when to pass the GPU.

## Quick start

Run FastMapper on your own inputs like this. The output directory must be new or empty.

```bash
fastmapper --csv ligands.csv --reference reference.sdf --pdb protein.pdb \
  --out results/run01 --backend cpu --workers 4
```

To try it without your own data, run the commands below from the repository root. They download the three OpenFF series at a fixed revision and plan TYK2, which has 13 ligands. Check the terms of use of the data at [its source](https://github.com/openforcefield/protein-ligand-benchmark).

```bash
python benchmarks/openff.py prepare results/quickstart
d=results/quickstart/tyk2
fastmapper --csv "$d/ligands.csv" --reference "$d/reference.sdf" --pdb "$d/protein.pdb" \
  --out "$d/run01" --workers 4
```

The command ends with exit code 0 and a summary line like the one below. The time varies with the machine.

```text
13/13 poses, 15 pairs, 1 component(s), 3.55 s -> results/quickstart/tyk2/run01
```

Then open `report.json` in the output directory and check `connected`, `components` and `isolates`. `pairs.csv` lists the selected pairs. `fastmapper --help` lists all options. The rest of this README is reference material.

## Input requirements

### Ligand CSV

The CSV is UTF-8. The first column is a unique ID and the second is a SMILES. Further columns are ignored. A header row is optional. The first row is treated as a header only if its second column is `SMILES`, `canonical_smiles` or `isomeric_smiles` in any letter case. Any other header is read as a ligand and stops the run as an invalid SMILES.

```csv
ID,SMILES
L01,NC(=O)c1ccccc1
L02,NC(=O)c1ccc(F)cc1
L03,NC(=O)c1ccc(Cl)cc1
```

- Include the reference molecule in the CSV.
- Each row must be a closed-shell molecule of one component with at least 3 heavy atoms. At least 2 different structures are needed.
- Rows with the same structure are merged under the first ID. The other IDs are recorded as `aliases` in `report.json`.
- Atom-map numbers in the input are removed. Charged hydrogens and bridging hydrogens are not supported.

### Reference SDF

- The SDF holds one 3D molecule in the receptor frame. FastMapper finds its CSV row by molecular structure. Add `--reference-id L01` to verify the ID as well.
- The heavy-atom coordinates of the reference are fixed. Where the CSV leaves stereo unspecified, the stereo of the reference SDF can be used. A reference that contradicts explicit stereo in the CSV is rejected.
- Hydrogen coordinates and isotopes in the reference are kept, and so is the stereo of an N–H imine. Missing hydrogens get generated 3D coordinates. Every molecule lists heavy atoms first and hydrogens after them.
- A double bond recorded as `either` in the reference SDF gets its stereo back only if the original 3D coordinates show the substituent direction clearly at both ends. FastMapper does not infer it from added hydrogens. When stereo is restored, the bond is shown on standard error and in `stereo_from_3d` of that ligand in `report.json`. Check it before the calculation, because the bond may have been left undefined on purpose.

### Stereochemistry and protonation

- Settle the protonation state, tautomer and stereochemistry in the input. A ligand with an undefined stereocenter or double bond is not used in any pair by default.
- `--allow-undefined-stereo` permits a provisional arrangement for inspection. Always review which stereoisomer was chosen. FEP preparation rejects only the pairs that contain such a ligand and continues with the others.
- The nitrogen of a protonated tertiary amine and the C=N of an amidine can also need a stereo specification. Undefined sites are shown on standard error and in `undefined_stereo_sites` in `report.json`. The indices are zero-based in each ligand's output atom order. Specify the intended stereo, for example `C[N@H+](CC)CCc1ccccc1` or `[H]/N=C(/N)c1ccccc1`. For a cyclic amine, check the ring carbons as well.
- In a terminal alkene whose E/Z depends on the difference between H and D, the specification can be lost depending on the RDKit stereo perception mode. If the bond directions in the CSV remain but this E/Z cannot be recognized, FastMapper reports an input error and does not merge the isomers.

### Receptor PDB

- For pose scoring, FastMapper uses the first model and removes waters, hydrogens and atoms with zero occupancy. For alternate locations it keeps the one with the higher occupancy for each atom.
- A HETATM residue is treated as the co-crystallized ligand and removed when its heavy atoms lie within 0.5 Å of reference atoms of the same element and the matches cover at least 75% of both. Other cofactors and metals stay.
- If no receptor heavy atom lies within 8 Å of the reference, the run stops and asks you to check the coordinate frames.
- Receptor atoms with zero occupancy that remain after the alternate locations are chosen are kept in `common/protein.pdb`. If a warning appears, check `protein.zero_occupancy_atoms` in `common/manifest.json` and the original coordinates. A negative occupancy is an input error.
- If unsupported metals or cofactors are present, engine preparation stops whatever their occupancy.
- The PDB written for preparation keeps `SEQRES` and the chain boundaries. Preparation for both engines stops if the comparison with the sequence finds missing residues inside a chain. It also stops if neighboring backbone atoms of one chain are farther apart than the limit, which is 1.6 Å for C–N, or 4.2 Å for Cα–Cα when C or N is missing. Without sequence records, FastMapper warns and continues with the geometric check. See `receptor.warnings` in each engine's `report.json`.

## Outputs and exit codes

`fastmapper` exits with **0** when the whole network is connected, **3** when it wrote a partial network and **2** on an input or execution error.

| File | Content |
|---|---|
| `pairs.csv` | Selected pairs with quality score, number of mapped heavy atoms, number of changes, RMSD and the relative paths of the SDF and JSON |
| `pairs/00001.sdf` | All-atom 3D poses. The first record is A and the second is B |
| `pairs/00001.json` | `atom_pairs` holds **zero-based** [A atom index, B atom index] for the SDF above. The file records mapped and unmapped atoms for heavy atoms only and for all atoms |
| `poses.sdf` | Every pose that could be built. Some are not used in pairs, so check `Eligible` |
| `candidates.csv` | Evaluated candidate transformations with retries, timeouts and the reason for the decision. Placement-only comparisons with the reference are not included |
| `intermediates.csv` | ID, SMILES and parent pairs of the accepted intermediates |
| [`common/`](docs/format.md) | Receptor PDB for preparation, all-atom SDF of eligible ligands and a manifest with transformations, alternative pairs and the ID table |
| `network.graphml` | Undirected graph with ligand IDs, charges, edge quality and pair numbers |
| `report.json` | Settings, timings, status of each ligand, connected components, isolates, bridges and an atom-map check for each cycle |

In schema 2, `atom_pairs` and `unmapped_a/b` partition the heavy atoms, and `all_atom_pairs` and `all_unmapped_a/b` partition all atoms. Both use zero-based indices in the output SDF. Unmapped atoms on the A side disappear and those on the B side appear. Read the SDF in RDKit with `Chem.SDMolSupplier(path, removeHs=False)`. FastMapper fixes the heavy-atom map first. It then assigns hydrogens of equal isotope on mapped parent atoms by local distance. If the handling of constrained bonds changes the effective map, each engine records it. The [format guide](docs/format.md) (Japanese) describes `common/`.

The output must be a new or empty directory. The current directory, a path ending in a symbolic link and a mount point itself are rejected. On a shared volume, use a new folder below the mount point. A new directory follows the umask. An existing one keeps its permissions and group. The result is published as a whole, so a failed run leaves no partial output.

Check `connected`, `components` and `isolates` in `report.json` first. **Relative values between compounds in different components cannot be compared from this network alone.** A pair listed in `bridges` has no alternative path. `cycle_checks` records how many atoms could be followed around each cycle and which maps returned to a different atom. Inspect cycles with mismatches or with zero retained atoms, and remember symmetric atoms.

## Search and acceptance criteria

1. Within each formal charge, FastMapper takes for every ligand the `--neighbors 8` most similar ligands by Tanimoto similarity of Morgan fingerprints (radius 2, 2,048 bits, with chirality) and uses the union. Placement comparisons with the reference are added separately. Fingerprints are compared for all combinations in turn. MCS is not computed for all pairs. Without `--tree-only`, if the eligible candidates are fewer than the budget, one more pass uses 2 more neighbors for each ligand.
2. For each charge group, and for each group with the same Murcko scaffold inside it, a common core is extracted once for every set of 3 or more ligands. The CPU backend passes the largest core that can be shared to the [InitialSeed of RDKit FMCS](https://www.rdkit.org/docs/source/rdkit.Chem.rdFMCS.html). Results for a pair are reused during the run.
3. An upper bound on the number of heavy atoms that can be mapped with intact ring systems is estimated from element, charge, aromaticity, isotope and ring membership. A pair is searched again when the seeded result is below 72% of the bound, when the result did not grow beyond the seed and is at least 4 atoms below the bound, when the search timed out or when the stereo constraints cannot be met. If a map has a stereo conflict, an isotope mismatch or a cut ring system, that part is removed and the remaining connected part is checked again. `any_timeout` covers the whole process and `timeout` the search that was adopted. `--timeout 1` is the number of seconds for each search. A partial CPU result from a timed-out search stays a candidate with a penalty if it passes validation.
4. Equivalent terminal groups on the same parent atom are merged, and up to 24 orientations are listed for each ligand. Each pose attempt spreads its `--conformers` conformers over these orientations, so at most that many orientations are embedded. Up to 4 orientations are kept for each ligand, and one is fixed after the overlap with neighbors is compared. Tetrahedral neighbor order, double-bond arrangement, element, charge, isotope, bond order and rings are compared. A placement may use a core with relaxed rules for fused rings or substitution, or restrain an aromatic ring beyond a linker. The transformation still uses only a connected core that was validated independently.
5. ETKDGv3 is constrained to the reference coordinates. If it fails, a free conformer is aligned. The defaults are `--conformers 8 --seed 42`. Short-range repulsion from the fixed receptor and position restraints on the common atoms are added, and the pose is minimized with MMFF94s, or with UFF when MMFF94s has no parameters. Explicit stereo is checked again. The number of clashes, convergence, and the energy and contacts within the same ligand are evaluated. A ligand that could not be placed is also tried against neighbors that already have a pose.
6. Distances between mapped atoms are measured directly in the receptor frame. Candidates are scored by the change in the number of heavy atoms, overlap, similarity, clashes and other terms. For disconnected parts, candidates are added in stages of the top 2, 4 and 8 for each component (`--rounds 3`). A maximum-weight spanning forest is selected. The remaining budget goes to edges of high quality that contain many paths not yet covered by a cycle.

| Acceptance criterion | Default |
|---|---|
| Equal net charge, no cut ring bond, converged minimization | Required |
| Common heavy atoms `--min-core` | At least 5 |
| Fraction of common heavy atoms in the larger ligand `--min-fraction` | At least 0.55 |
| Total unmapped heavy atoms on both sides `--max-changes` | At most 12 |
| `--max-rmsd` and `--max-distance` of mapped heavy atoms | At most 1.2 Å and 2.5 Å |
| Ligand–receptor heavy-atom pairs closer than 70% of the sum of vdW radii `--max-clashes` | 0 pairs |

If the network stays split, check `reason` in `candidates.csv`. With many `poor_3d_overlap` entries, review the reference pose and the number of conformers. With many `small_core` or `too_many_changes` entries, consider adding close analogs of the same series or real intermediate compounds. `partial_ring_system` marks a candidate that would transform only part of a ring system such as a fused ring. Transformations across different charges are not made.

### Intermediates and pair budget

- `--intermediates off` uses the input ligands only. `bridge` is limited to joining components. The default `auto` also replaces difficult direct transformations. Intermediates are not searched with `--tree-only` or when the budget equals the minimum number of pairs.
- Up to 8 parent pairs for each component are chosen from the disconnected parts. For each parent pair up to 16 candidates are generated, following the R-group recombination of [IMERGE-FEP](https://pmc.ncbi.nlm.nih.gov/articles/PMC11891892/) and the substituent reduction of [PairMap](https://pmc.ncbi.nlm.nih.gov/articles/PMC11776053/). Rings are handled as a whole, and capping with H or methyl is also tried.
- Charge, valence and stereo are checked and duplicates are removed. Candidates are pruned by the upper bound on the map size with intact rings. They then go through the same pose and MCS checks as the input ligands. Two intermediates are tried only for a gap that one intermediate cannot close. `--max-intermediates-per-path 1` limits a path to one.
- Joining 2 groups with one intermediate needs 2 pairs, and joining 3 groups needs 3. Replacing an existing direct transformation adds 1 pair for each intermediate. `--budget` and the default limit are respected, and an intermediate without a complete path is not written.
- By default a direct transformation with quality below `--hard-quality 0.45` is replaced when the lowest score on the alternative path is better than the direct score by at least `--min-improvement 0.10` for each intermediate. The scores and thresholds are heuristics.
- `intermediates` in `report.json` holds the numbers generated and rejected, the paths, and the quality before and after replacement. Intermediates are unmeasured virtual molecules. For N-deacylation and similar changes in particular, a neutral graph can be generated. Check the protonation state under the conditions of the target, the binding mode and the stability.

## Command-line options

### fastmapper

`python -m fastmapper` is equivalent to `fastmapper`.

| Option | Default | Meaning |
|---|---|---|
| `--csv` | Required | UTF-8 CSV with ID and SMILES in the first two columns |
| `--reference` | Required | One 3D SDF in the receptor frame |
| `--reference-id` | None | Also check that the reference matches this CSV ID |
| `--pdb` | Required | Receptor PDB |
| `--out` | Required | New or empty output directory |
| `--backend` | `cpu` | MCS backend, `cpu` or `gpu` |
| `--workers` | 4 | CPU worker threads |
| `--timeout` | 1 | Seconds for each MCS search |
| `--gpu-batch-timeout` | 60 | Wall-clock seconds for each GPU batch before switching to CPU |
| `--neighbors` | 8 | Initial neighbors of the same charge for each ligand |
| `--rounds` | 3 | Rounds to recover poses or join components |
| `--conformers` | 8 | Conformers for each pose attempt |
| `--seed` | 42 | Base RDKit random seed |
| `--budget` | N−C plus 25% | Maximum number of transformations. Cannot be combined with `--tree-only` |
| `--tree-only` | Off | Spanning forest only, without cycles or intermediates |
| `--min-core` | 5 | Minimum number of common heavy atoms |
| `--min-fraction` | 0.55 | Minimum mapped fraction of the larger ligand |
| `--max-changes` | 12 | Maximum total of unmapped heavy atoms |
| `--max-rmsd` | 1.2 | Maximum RMSD of mapped heavy atoms in Å |
| `--max-distance` | 2.5 | Maximum distance between mapped atoms in Å |
| `--max-clashes` | 0 | Maximum number of severe overlaps with the receptor |
| `--allow-undefined-stereo` | Off | Allow provisional stereoisomers in the network |
| `--intermediates` | `auto` | `off`, `bridge` or `auto` |
| `--max-intermediates-per-path` | 2 | 1 or 2 intermediates on one path |
| `--hard-quality` | 0.45 | Direct transformations below this quality can be replaced |
| `--min-improvement` | 0.10 | Required gain of the lowest path score for each intermediate |
| `--version` | | Print the version and exit |

In Python, `fastmapper.planner.Settings` has the same fields with underscores in place of hyphens. `--workers` defaults to 4 on the command line, and `Settings.workers` defaults to 1. `Settings` accepts at most 1,024 workers, 10,000 conformers and 30 rounds.

### fastmapper-fep prepare

| Option | Default | Meaning |
|---|---|---|
| `--input` | Required | Output directory of `fastmapper` |
| `--engine` | `both` | `both`, `openfe` or `cufep`. `both` prepares OpenFE and then cuFEP |
| `--platform` | `cuda` | OpenMM platform for the production inputs, `cuda` or `cpu`. Checks and the test simulation always run on CPU |
| `--preflight` | `all` | Checks to run. `all` is the only choice at present |
| `--smoke-test` | `representative` | `representative` runs short dynamics on representative pairs. `none` skips the dynamics |

| Environment variable | Effect |
|---|---|
| `FASTMAPPER_OPENFE_PYTHON` | Absolute path of the Python interpreter of the OpenFE environment. Preparation for OpenFE runs in that interpreter |
| `FASTMAPPER_CUFEP_PYTHON` | The same for the cuFEP environment |
| `RDK_USE_LEGACY_STEREO_PERCEPTION` | Read by RDKit. Set it to `1` for engine preparation, as explained below |

## FEP preparation with OpenFE and cuFEP

Install FastMapper into the [OpenFE environment](docs/openfe.md) and the [cuFEP environment](docs/cufep.md). In a single environment, use the matching `--engine openfe` or `--engine cufep`. To prepare both from one command, set `FASTMAPPER_OPENFE_PYTHON` and `FASTMAPPER_CUFEP_PYTHON` to the absolute paths of the Python interpreters of the other environments.

Each environment needs the AmberTools programs `sqm` and `antechamber`, the engine's own command (`openfe` or `cufep`) and the Python packages `openmm`, `openff.toolkit` and `pdbfixer`. cuFEP also needs `kartograf` and `lomap`. OpenFE must be version 1.13.0. FastMapper stops with any other version, because its check of the hybrid system relies on data returned by that version.

```bash
RDK_USE_LEGACY_STEREO_PERCEPTION=1 fastmapper-fep prepare --input results/run01 --engine both \
  --preflight all --smoke-test representative
```

The stereo perception setting above is for engine preparation. In the combination we tested, OpenFF Toolkit 0.19.1 with RDKit 2025.09.6, OpenFF could not read `STEREOCIS` and `STEREOTRANS` of the non-legacy mode, and pairs with an E/Z specification can fail in both engines. See the [results of the conversion check](benchmarks/README.md#エンジンへの立体情報の受け渡し) (Japanese).

The production files use `--platform cuda` for OpenMM by default. To run production on CPU as well, add `--platform cpu` to the preparation command. This option is independent of `--backend` in pose generation. The checks and the short dynamics run on CPU in both cases.

1. `common/manifest.json` is compared with the input files. `ligands` maps the engine-safe names such as `L00001` to the original IDs. The co-crystallized ligand and waters are removed from the receptor, and the hydrogens of the protein are kept. Preparation stops if unsupported cofactors or metals are present.
2. Each engine prepares the receptor and the charges and builds both legs, in the complex and in solvent. The force-field settings are ff14SB, OpenFF Sage 2.2.1, AM1-BCC, TIP3P, 298.15 K, 1 bar and 0.15 M salt. Partial charges are saved for each engine under `common/charges/`.
3. OpenFE receives the atom map directly. cuFEP accepts neutral ligands only. It computes its own heavy-atom map, and a pair is accepted only if that map is identical to FastMapper's. The effective map of both legs, the sum of charges and the energies at both ends of λ are checked. If a selected pair fails, alternative pairs are used, those that restore connectivity first. An intermediate that keeps a pair on one side only is removed.
4. By default one finally accepted pair is chosen among the ordinary pairs and one among the pairs with an intermediate. Both ends of both legs are minimized and then run for 10 steps on CPU. If the representative pair is lost when an intermediate path is removed, another one is chosen from the remaining pairs. `--smoke-test none` skips the short dynamics. System building and the endpoint checks for all pairs still run.
5. Check `prepared`, `failed`, `pruned`, `components` and `smoke_tested` in each engine's `report.json`.

`fastmapper-fep` exits with 0 when every screened pair was prepared, the prepared network is one component and no input ligand was excluded at planning. It exits with 3 when the network is split, when any pair was rejected, even if an alternative replaced it, or when planning excluded an input. It exits with 2 on a configuration or execution error. With `--engine both`, the result is 2 if either engine returned 2, and otherwise 3 if either returned 3. If every pair is rejected for chemical or similar reasons, the exit code is 3 and the engine folder holds only the diagnostic report.

Production runs do not start automatically. After checking the results and your resources, run `results/run01/openfe/run.sh` or `results/run01/cufep/run.sh` in the environment of that engine, and use the matching `analyze.sh` afterwards. The accepted pairs can differ between the engines. Compare results within the same system and the same connected component.

### Rerunning and recovery

- `sqm`, `antechamber`, the engine command and the required libraries are checked before any work starts. After fixing what was missing, you can run only the failed engine again with `--engine`.
- Each engine uses an operating-system file lock, which is released when the process ends. A remaining `.openfe.lock` or `.cufep.lock` need not be deleted before running again.
- The engine folder with the jobs and charges is finalized first. `common/charges/<engine>.json` is created after it. Where a hard link cannot be made, the file is copied exclusively and its content is verified.
- If the run is interrupted before the shared charge file is created, run the preparation for that engine again with the same input and the same options. FastMapper checks the hashes of the plan, the job inputs and the charges and restores only the missing file. An existing shared file is never overwritten. If a forced stop during the copy left an incomplete shared file, compare it with `charges.json` in the engine folder and move the incomplete file elsewhere before running again.
- An existing engine folder is never rebuilt, including one that holds only a diagnostic report. To prepare again, plan into a new directory.

## GPU backend

`--backend gpu` passes the selected pairs to nvMolKit in batches. Chemical constraints and atom maps are then checked on CPU, and incomplete or unsuitable candidates are searched with RDKit. Follow the [GPU setup guide](docs/gpu.md) (Japanese) to install it.

- If the GPU cannot be started, FastMapper exits with code 2.
- If the worker exits abnormally after startup, or a batch takes longer than `--gpu-batch-timeout` in wall-clock time, FastMapper warns, keeps the completed results and searches the rest on CPU.
- The reason and the counts are recorded in `stats` in `report.json`. Check `stats.gpu_checked` to see how many GPU candidates were adopted.
- See [Status, validation and limits](#status-validation-and-limits) for the setup on which no GPU candidate was adopted.

## Development

Run the checks from the repository root before sending a change.

```bash
python scripts/check_progress_size.py
ruff check src tests benchmarks scripts
ruff format --check src tests benchmarks scripts
python -m pytest -q -rs
RDK_USE_LEGACY_STEREO_PERCEPTION=0 python -m pytest -q -rs
```

[PROGRESS.md](PROGRESS.md) holds the current status and the open items. [CLAUDE.md](CLAUDE.md) is the development guide. Codex starts from [AGENTS.md](AGENTS.md) and uses the same [rules for atom maps, poses and pair selection](.claude/rules/rbfe-invariants.md) as Claude Code. See also the [test procedure](.claude/rules/execution.md) and the [format of implementation plans](docs/plans/README.md). Update this file and [README.ja.md](README.ja.md) together. If they differ, this English file is the reference.

## Getting help

Report problems and questions in [GitHub Issues](https://github.com/ytworks/FastMapper/issues). Include the FastMapper version, the command, `report.json` and a small example that reproduces the problem. Do not post confidential structures. A shareable analog that shows the same behavior is enough.

## Related software and references

- [RDKit](https://www.rdkit.org/) for cheminformatics, including the FMCS search.
- [nvMolKit](https://github.com/NVIDIA-BioNeMo/nvMolKit) for the optional GPU search.
- [OpenFE](https://docs.openfree.energy/) and [cuFEP](https://github.com/ytworks/cuFEP) as the simulation engines.
- [OpenFF Protein-Ligand Benchmark](https://github.com/openforcefield/protein-ligand-benchmark) for the development series.
- [IMERGE-FEP](https://pmc.ncbi.nlm.nih.gov/articles/PMC11891892/) and [PairMap](https://pmc.ncbi.nlm.nih.gov/articles/PMC11776053/) for the ideas behind the intermediates.

## License

FastMapper is released under the [Apache License 2.0](LICENSE).
