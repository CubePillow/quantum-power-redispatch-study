Copies of the team benchmark instances (`make_benchmarks.py --count 20`) that GM-QAOA
uses for its larger-instance table: only distinct instances, taken unchanged from
branch `gm-qaoa`, `examples/benchmarks/<size>/seed_XXX.json`.

- n3_k3_T2: seeds 001 002 004 007 009 011 012
- n2_k3_T3, n2_k5_T2: seeds 001 002 004 007 011 012
- n2_k3_T2 (not in the GM table, added for the TTS scaling with the same rule): seeds 001 002 004 007 011 012 021 023

Two seeds count as the same instance when outputs, demand, line limits and
sensitivities agree (only the unit costs differ); the first seed of each group is kept.
