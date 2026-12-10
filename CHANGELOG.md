# Changelog

## 1.0.1, updated 2026-12-10

### Fixed
- The send policy received the `risk` signal inverted.
- The README's preset, threshold, barge-in and headline figures are re-measured on the shipped runtime. The preset table had been computed from signals that differ from the runtime's, and described `balanced` as faster than it is.

To update a clone: `git pull`. The model files are unchanged. The `vesperasr` 1.0.1 package on PyPI keeps the previous behaviour.
