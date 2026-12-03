# SPIT Virtual Lab — Stage 5 simulations

Run the following from the repository root with Node.js 22.18 or newer.

```sh
npm --prefix simulations ci
npm --prefix simulations run assets:pose
npm --prefix simulations run dev
```

Open the local URL printed by Vite. The experiments are available at `#ai-2`, `#ai-3`, `#ai-4` and `#ai-7`.

```sh
npm --prefix simulations run typecheck
npm --prefix simulations test
npm --prefix simulations run build
npm --prefix simulations run preview
npm --prefix simulations run test:browser
```

The build writes static files to `simulations/dist/`, including locally acquired PoseNet files when present. Acquire the assets before building. The first acquisition downloads the pinned graph, two weight shards and the approved sample to the ignored `simulations/public/pose/` directory. The script verifies SHA-256 before installing each file and reuses any verified local copies. The exact legacy checkpoint objects are distributed through their upstream URLs rather than checked into this repository.

If assets were acquired for an earlier verification, optionally pass their directory with `npm --prefix simulations run assets:pose -- --cache-dir <assets>`. The cache should contain `tfjs/` and `sample/` subdirectories. A normal fresh setup needs no cache. After acquisition, the app serves the files locally and runs inference in the browser. Photos and camera frames are never sent to an inference endpoint.

This is a standalone browser package. See the [developer handoff](../AI_STAGE5_HANDOFF.md) for engine integration, release results and scope.

## Implementation and requirements checklist

| Experiment | Implementation and contract | Validation |
|---|---|---|
| **AI-2 — CSP** | `src/core/csp.ts` accepts finite ordered domains, givens and unary/binary constraints. Search supports backtracking, forward checking, and MAC with optional MRV and degree ordering. Standalone AC-3 returns arc-consistency or contradiction. Its branch trail restores values in their original order. | `tests/csp.test.ts` covers the two-color chain and triangle, REVISE, unary and directional constraints, candidate sets, easy/hard Sudoku, scheduling enumeration, nested restoration, outcomes, counters and playback independence. |
| **AI-2 — Lab** | `src/core/puzzles.ts` adapts Sudoku via pairwise inequality and timetabling via no-shared-slot conflicts. `src/experiments/Csp.tsx` provides presets, custom editing, live candidate and conflict views, run/pause/step/reset/cancel, speed, same-puzzle solver comparisons and observations. | Chrome interactions exercise solving, pausing, stepping, resetting, cancelling, editing and comparing solvers. |
| **AI-3 — Fuzzy** | `src/core/fuzzy.ts` validates shapes and references, implements triangular/trapezoidal sets and shoulders, min/max/complement rules, min clipping, max aggregation and exact piecewise-linear centroid. A zero-area result has a null centroid. | `tests/fuzzy.test.ts` covers operators, endpoints, the handbook temperature sweep, overlapping consequents, undefined output and sampling-independent integration. |
| **AI-3 — Lab** | `src/experiments/Fuzzy.tsx` provides temperature controls, draggable handles and numeric shape edits, editable rules, degrees and firing strengths, clipped/aggregate plots, a centroid marker, observations and handbook reset. | Chrome interactions exercise the temperature, a rule edit, a dragged handle, recording and undefined output. |
| **AI-4 — TSP** | `src/core/tsp.ts` evolves closed Euclidean permutations with a cached distance matrix, reciprocal fitness, roulette/tournament selection, order crossover, swap mutation and elitism. Generation zero is the initial population. City generation and evolution use separate seeded streams. | `tests/tsp.test.ts` covers worked tours and operators, exact population size, endpoints, fixed elites, seeded permutation integrity and replay, invalid inputs and exhaustive small-instance references. |
| **AI-4 — Lab** | `src/experiments/Genetic.tsx` provides city generation, hyperparameters, run/pause/step/reset/cancel, a closed tour, measured fitness history, improvement, observations and paired seed comparisons on the same coordinates. | Chrome interactions exercise evolution, same-seed replay, settings changes with fixed cities, paired comparisons and cancellation. |
| **AI-7 — PoseNet** | `src/core/pose/` contains the versioned contract, input transform, named GraphModel outputs, decoder, confidence filter and angle geometry. `src/experiments/Pose.tsx` and `usePoseCapture.ts` implement local photo and camera inference, selected-joint inspection, overlays and observations. | `tests/pose.test.ts` checks the decoder, geometry, invalid tensors and retained Phase 1 reference outputs. `tests/pose-browser.mjs` runs the Vite application and verifies new inference against those outputs. |

## AI-7 — Pose Estimation with PoseNet

Choose AI-7, then upload a photo, load the NASA sample or start the webcam. Camera access needs permission and a secure context such as localhost or HTTPS. Stop the webcam explicitly, or leave the experiment to release it. The camera preview shows the most recent processed frame so the overlay stays aligned. Mirroring changes only the presentation. The initial backend preference is WebGL with CPU fallback. You can select CPU directly. Read the first-frame warm-up separately from the subsequent inference timing.

The [model contract](src/core/pose/contract.json) pins TensorFlow’s MobileNetV1 PoseNet checkpoint at multiplier 0.75 with float32 weights, 257 × 257 RGB input and stride 16. It records the official graph URL, all SHA-256 hashes, native tensor signatures and output tolerances. The modular TensorFlow.js 4.22.0 adapter applies EXIF orientation, Phase 1 symmetric zero-padding and bilinear resize conventions, then normalizes RGB by `pixel / 127.5 − 1`.

Heat-map colors represent sigmoid scores from the network’s 17 × 17 grid. The outlined cell is its first row-major maximum. The offsets refine that location in pixels before the app maps it back to the oriented input. The displayed elbow and knee measurements are estimated image-plane angles. They depend on viewpoint and are unavailable if a required point falls below the threshold or the geometry is degenerate.

```sh
npm --prefix simulations run test:pose-browser
```

The pose-only test starts Vite on loopback and uses Chrome’s fake camera. The full `test:browser` command also runs the classical interaction regressions and a PoseNet inference against the production preview. Build first for the full suite. Both commands require installed Chrome, accept a `CHROME_BIN` override, and print their temporary evidence directory. The parity fixture uses the public-domain NASA Eileen Collins portrait distributed by scikit-image.

## Observation semantics

- **CSP.** An assignment is a candidate tried, including immediate consistency rejections. A backtrack is an applied decision undone after a failed branch. Pruned is the cumulative count of real domain deletions, including restriction to a chosen value. Givens, ordering probes and cancellation cleanup do not contribute to the assignment or backtrack count. Compare solvers with the same puzzle and ordering to isolate inference.
- **Fuzzy controller.** The centroid integrates the upper envelope of the clipped linear segments. Plotting and pointer events consume that result. Membership-editor inputs may temporarily be invalid while a breakpoint is being typed.
- **TSP.** Crossover probability applies per parent pair, and mutation probability per offspring. Tournament samples with replacement. Equal lengths use lexicographic tour order. Reset replays the current settings and active city set from generation zero. The GA is a heuristic and can return a suboptimal tour.

## Limits

Observations are session-local to the current experiment. Sudoku uses pairwise propagation. CSP searches can grow exponentially, and the engine exposes cancel and bounded playback for those cases. The fuzzy UI edits a single-input controller with up to two predicates per rule. GA city sets range from 3 to 100 cities, populations from 2 to 240, generations from 1 to 1000, and paired comparisons accept up to 12 distinct seeds. AI-7 is single-person and supports common browser-decodable raster formats up to 4096 pixels per side and 32 MiB. Low confidence, occlusion and out-of-frame joints can leave gaps. CPU inference is throttled for live camera use. Layout and interactions were checked in desktop and mobile-sized Chrome viewports, with a fake video device for camera automation.
