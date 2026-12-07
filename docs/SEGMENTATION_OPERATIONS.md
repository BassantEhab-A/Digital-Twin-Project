# Segmentation Operations Guide

This document describes the runtime behavior of
`src/segmentation_module/segmentation.py`.

## Normal execution

Segmentation runs in the background through the Qt worker. The runner:

1. Selects GPU when CUDA is available, otherwise CPU.
2. Repairs a damaged TotalSegmentator configuration file when necessary.
3. Runs the requested TotalSegmentator task in a temporary staging directory.
4. Moves generated masks to the case results directory.
5. Creates an empty mask when an optional structure is not found.
6. Removes the temporary staging directory after completion or failure.

The runner limits TotalSegmentator saving/resampling workers when the installed
version supports those options. This reduces peak memory usage on development
machines.

## Logging

The application uses Python's standard `logging` module. Logs include:

- task name and input volume
- selected device and fast-mode state
- whether an ROI subset was used
- total task duration
- number of output masks
- missing optional structures
- full exception details when a task fails

Configure logging through `.env`:

```env
LIVER_LOG_LEVEL=INFO
LIVER_LOG_FILE=
```

Supported levels include `DEBUG`, `INFO`, `WARNING`, and `ERROR`. Leave
`LIVER_LOG_FILE` empty to write logs to the console. Set it to a path such as
`logs/liver.log` to persist logs.

## Optional profiling

Profiling is disabled by default. Enable it only when investigating a slow
segmentation run:

```env
LIVER_PROFILE=1
```

Each profiled task writes a `.prof` file under:

```text
results/<case>/profiles/
```

The files can be inspected with tools such as `python -m pstats` or a
compatible visualization tool. Profiling adds overhead, so it should normally
remain disabled.

The function also accepts an explicit `profile=True` or `profile=False`
argument when a caller needs to override the environment setting for one run.

## Memory-related failures

If the underlying model raises a memory error, the runner converts it into a
clear message suggesting that other applications be closed or virtual memory
be increased. The original exception is retained in the logged traceback for
debugging.

## Runtime configuration

Copy `.env.example` to `.env` for local settings. The real `.env` file is
ignored by Git because settings are machine-specific.

The following values are runtime configuration rather than application
constants:

```env
NNUNET_N_PROC_DA=0
NNUNET_N_PROC_PREPROCESSING=0
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
```

Keep UI colors, structure names, and clinical display choices in Python source;
those describe application behavior rather than machine configuration.
