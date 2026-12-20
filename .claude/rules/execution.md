# Execution and validation

Run from the repository root. Reuse the project environment when present.
For a fresh CPU environment, use Python 3.12 and the development dependencies
from [pyproject.toml](../../pyproject.toml).

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[dev]'
```

## Local checks

With the environment active, run the relevant tests while editing. Before handing
off code changes, run the CPU suite and check the exit status of each command.

```bash
python scripts/check_progress_size.py
ruff check src tests benchmarks scripts
ruff format --check src tests benchmarks scripts
python -m pytest -q -rs
RDK_USE_LEGACY_STEREO_PERCEPTION=0 python -m pytest -q -rs
git diff --check
```

[GitHub Actions](../../.github/workflows/ci.yml) runs the progress, Ruff and CPU
checks on pull requests and pushes to `main`, using Python 3.12 on Ubuntu.
After installation, the CPU suite must work offline without CUDA or nvMolKit. A skipped device test
means GPU execution remains unverified. For GPU changes, follow
[the separate GPU setup](../../docs/gpu.md) and check a real device when available.

```bash
python -c 'from fastmapper.gpu import gpu_available; assert gpu_available()'
FASTMAPPER_TEST_GPU=1 python -m pytest -q -rs tests/test_gpu.py::test_gpu_real_device
```

In the dedicated [OpenFE](../../docs/openfe.md) and [cuFEP](../../docs/cufep.md)
environments, run the corresponding native tests. Each builds two real hybrid
systems and runs short CPU dynamics. A mock pass does not establish engine support.

```bash
FASTMAPPER_TEST_OPENFE=1 python -m pytest -q tests/test_openfe_adapter.py::test_native_openfe_both_legs
FASTMAPPER_TEST_CUFEP=1 python -m pytest -q tests/test_cufep_adapter.py::test_native_cufep_both_legs
```

For a change to [the images](../../docker/Dockerfile) or their locks, build the default
image and check it at its boundary. CI does the same. The engine images are built and
checked locally. Run each native test above inside its image, with `tests/` mounted alone
so that the installed package is the one under test.

```bash
docker build -f docker/Dockerfile -t fastmapper:cpu .
FASTMAPPER_TEST_DOCKER=fastmapper:cpu python -m pytest -q -rs tests/test_docker.py
```

Use `fastmapper-fep prepare` for full plan checks. Read each engine report
before drawing conclusions about coverage. Leave production launchers idle
unless the user requested a full simulation.

## Runs and measurements

- Use a fresh output directory under `results/`. Preserve existing results and user
  inputs. Keep private ligand and receptor files, local environments and build products
  out of version control.
- For a benchmark, follow [the OpenFF procedure](../../benchmarks/README.md).
  Record the revision, dataset, hardware, software versions, worker count, timeout,
  seed, repetitions and timing boundaries. Save aggregate evidence with any published
  update to `benchmarks/measurements/`.
- Keep the input, chemical checks and timing boundaries fixed across variants.
  Separate all-pairs MCS from sparse planning, and GPU startup from steady-state time.
  Report timeouts, unusable maps and coverage alongside speed.
- Keep changes reviewable. Check untracked files as well as the diff. Commit, push
  or publish only when the user has requested it.
