# Vibration Trend Classification and Onset Estimation

A standard-library-only Python 3.13 entry for the Make.fun `program/v1` bounty. The program reads JSON `.in` files from `MAKEFUN_INPUT_DIR` (default `/input`) and writes matching JSON `.out` files to `MAKEFUN_OUTPUT_DIR` (default `/output`).

The classifier uses robust log-space summaries, inactive-floor filtering, persistent change detection, spike/recovery detection, and the bounty's insufficient-data rules. It is deterministic and contains no network or external dependencies.
