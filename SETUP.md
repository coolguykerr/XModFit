# Setting up XModJointFit

How to build a Python environment that runs XModJointFit (this fork of
[XModFit](https://github.com/chemmatcars/XModFit)) on a new machine. Tested on Windows 11
on 2026-12-04, building from scratch with nothing but this file.

## 1. Create the environment

Install [Miniconda or Anaconda](https://docs.conda.io/), then, from the repository root:

```bash
conda create -n xmodfit python=3.9 -y
conda activate xmodfit
pip install -r requirements.txt -r requirements_fork.txt
```

`requirements.txt` is the one base file. It pins every package the program needs,
including `h5py` (MCMC chains are saved to `.h5` files) and `xraydb` 4.4.7.
`requirements_fork.txt` adds one pin, `greenlet`, without which pip picks a release that
has to be compiled from source on Windows (its comments say why). Both are needed.

## 2. Optional add-ons

| You want | Also install |
|---|---|
| the 3-D structure viewer (Tools > StructureViewer) | `pip install -r requirements_viewer.txt` |
| the Julia-backed `XLayersPDB_XPR` model | follow the comments at the top of `requirements_xpr.txt` (it installs `juliacall`, which downloads Julia on first use) |

Both are optional: without them the program runs, and the viewer or the XPR model says
what is missing when you open it.

## 3. Start it

```bash
python xmodfit.py
```

### `xraydb` is required

The program does not start without the `xraydb` package (`Chemical_Formula.py` and the
XFNTR models use it). It is in `requirements.txt`, pinned to 4.4.7: the 4.5.4 that
upstream XModFit pins needs SQLAlchemy 2, while the same file pins SQLAlchemy 1.4, so pip
refuses to install that combination.

If start-up fails with

```
ImportError: cannot import name 'XrayDB' from 'xraydb' (unknown location)
```

rather than `No module named 'xraydb'`, an empty `xraydb/` folder in the repository root
(a leftover of an old local copy, not part of the repository) is hiding the installed
package. Delete that folder, or install `xraydb` if it is missing.

## 4. Running the tests (developers)

The test harnesses run headless and need a few things a normal user never does: Qt's
offscreen platform, sometimes a stand-in `xraydb`, and two specific conda environments.
All of that is in [`handoff/09-validation-and-env.md`](handoff/09-validation-and-env.md),
and the whole suite runs with:

```bash
python tests/run_all.py --quick
```

`tests/run_all.py` starts each harness with one of two interpreters whose absolute paths
are written into it (`INTERPS`, near the top: `cmc-py39` for most harnesses, `cmcars` for
those needing the real `xraydb` or Julia). They are the original machine's paths, so on
any other machine, point both entries at your own environment's `python.exe` first. If
you skip this, every row fails with `FileNotFoundError`. A single harness also runs on
its own, for example `python validate_model_selection.py`.
