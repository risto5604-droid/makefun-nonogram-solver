# makefun-nonogram-solver

Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty. Run: `node main.ts`.

Exact line solving by forward/backward reachability DP, full probing to a fixpoint, and depth-first branching over line placements and probability-guided cells. Reads `/input/<id>/puzzle.txt` for `i001`–`i010` and writes `/output/<id>/solution.txt`.

<sub>Entered on [make.fun](https://make.fun/?ref=38hw3qgw)</sub>
