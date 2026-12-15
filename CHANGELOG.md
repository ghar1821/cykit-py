# cykit-py

## BREAKING CHANGES

- Python 3.11, 3.12 or 3.13 is now required. Python 3.10 and 3.14 are not supported (PR #1).

## NEW FUNCTIONALITY

- Added Github actions and changelog file (PR #1).

## MAJOR CHANGES

## MINOR CHANGES

- `CytoViewer.apply_gate` raises a `ValueError` when a gate is refused.

## BUG FIXES

- A gate can no longer be nested inside one of its own descendants.
- A gate can no longer overwrite an `adata.obs` column that is not a gate, such as `sample`.
- The cofactor window refuses `nan` as a cofactor.
- The cofactor window opens when a channel has missing or infinite values, and always plots the x and y values of the same event together.
