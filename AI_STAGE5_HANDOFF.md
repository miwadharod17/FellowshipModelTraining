# Stage 5 Artificial Intelligence — Developer handoff

This release delivers four standalone browser experiments in the React, TypeScript and Vite app under `simulations/`. AI-2, AI-3 and AI-4 execute live computational algorithms and need no trained models. AI-7 uses a pretrained PoseNet checkpoint. Production Virtual Lab frontend integration is outside this delivery.

## Install, run and verify

Use Node.js 22.18 or newer. Run from the repository root.

```sh
npm --prefix simulations ci
npm --prefix simulations run assets:pose
npm --prefix simulations run dev
```

Open the local URL printed by Vite. Experiment routes use `#ai-2`, `#ai-3`, `#ai-4` and `#ai-7`. Acquire PoseNet assets on a fresh clone, then build or preview the static package.

```sh
npm --prefix simulations run typecheck
npm --prefix simulations test
npm --prefix simulations run build
npm --prefix simulations run test:browser
npm --prefix simulations run preview
```

The build writes to `simulations/dist/`. The browser suite uses installed Chrome with an optional `CHROME_BIN` override. It runs AI-7 parity and camera-lifecycle checks in Vite and checks all four experiments in the production preview. The fake-camera runs use temporary profiles and report their evidence directory.

## File map and reusable contracts

| Experiment | Reusable code | Input, output and integration |
|---|---|---|
| **AI-2 — CSP** | `simulations/src/core/csp.ts`, `src/core/puzzles.ts`, and `src/experiments/Csp.tsx` | `createSearch` accepts ordered finite domains, givens, unary/binary constraints and a solver configuration. Drive it with bounded `advance` calls and render `snapshot` for assignments, candidate domains, counters, trace and outcome. Supports Sudoku, exam scheduling, plain backtracking, forward checking, standalone AC-3 and MAC, with optional MRV and degree ordering. |
| **AI-3 — Fuzzy logic** | `simulations/src/core/fuzzy.ts` and `src/experiments/Fuzzy.tsx` | `infer(temperature, controller)` consumes membership sets and rules and returns degrees, firing strengths, clipped consequents, the aggregate, area and centroid. The UI supports sliders, editable rules and draggable breakpoints. |
| **AI-4 — GA/TSP** | `simulations/src/core/tsp.ts` and `src/experiments/Genetic.tsx` | `generateCities` and `createEvolution` accept separate seeds plus an explicit city set and settings. Read the initial generation, then drive `advance` for tour permutations, closed Euclidean distances, reciprocal fitness, best-so-far and population average. The UI compares settings over identical cities and paired seeds. |
| **AI-7 — PoseNet** | `simulations/src/core/pose/`, `src/experiments/Pose.tsx` and `src/experiments/usePoseCapture.ts` | The runtime accepts a local oriented RGB frame and returns 17 named keypoints with source coordinates and confidence plus genuine heat maps and offsets. Use the pure decoder and geometry functions to implement thresholding, skeleton overlays and 2D joint angles. |

The paths in the table are relative to `simulations/` where the prefix is omitted. The engines are independent of React. A host app can reuse the engine entry points and connect its own controls and pacing, or adapt the experiment components with the shared `src/ui.tsx` elements and styles. Keep the PoseNet graph JSON and shards together at the published asset path. See the [requirements checklist](simulations/README.md#implementation-and-requirements-checklist) and [test fixtures](simulations/tests/fixtures/pose/reference.json).

## Observation and coordinate conventions

- **CSP counters.** An assignment is a search candidate tried, including immediate consistency rejection. A backtrack is an applied decision undone after branch failure. Givens, ordering probes and cancellation cleanup contribute to neither. Pruning counts actual domain deletions separately. Sudoku uses pairwise inequality propagation. Standalone AC-3 can return arc consistency while satisfiability remains unresolved.
- **Fuzzy centroid.** Mamdani min clipping and max aggregation produce a piecewise-linear envelope. The engine integrates its area and first moment exactly per segment, independent of plot resolution. Zero aggregate area yields an undefined centroid.
- **GA replay.** The city seed selects coordinates and the evolution seed selects the population and operators. Generation zero is the initial population. Replay requires identical coordinates, settings and evolution seed. Crossover is sampled per parent pair and mutation per offspring.
- **PoseNet coordinates.** Apply EXIF orientation, RGB conversion, zero padding by rounding half the dimension difference on both sides of the shorter axis, bilinear resize with aligned corners and half-pixel centers both disabled, and `pixel / 127.5 − 1`. The decoder selects the first row-major maximum for each joint. For channel `k`, read `dy` at `k` and `dx` at `k+17`, then compute `x = column × stride + dx` and `y = row × stride + dy`. Invert the recorded padding and resize to get oriented source coordinates. Preview scaling and mirroring happen separately. Apply sigmoid once for confidence. The default `0.50` threshold is inclusive, and a skeleton edge needs both endpoints.

## PoseNet assets and privacy

The approved checkpoint is TensorFlow.js PoseNet MobileNetV1 **0.75**, float32 weights, **257 × 257** NHWC RGB input `sub_2` and **stride 16**. Its [versioned metadata](simulations/src/core/pose/contract.json) records upstream URLs, all SHA-256 checksums and the named float32 outputs `[1,17,17,17]` heat-map logits, `[1,17,17,34]` offsets, and two `[1,17,17,32]` displacement heads. Single-person inference uses the heat maps and offsets. The acquisition script verifies all model files and the NASA public-domain sample before installing them under the ignored `simulations/public/pose/` directory. The Git delivery includes the contract and numerical fixtures. The exact legacy weights are acquired from their publisher.

TensorFlow.js 4.22.0 runs locally with WebGL preferred and CPU fallback. Photos and camera frames stay in the browser. Camera access needs user permission and a secure context such as localhost or HTTPS. The loop permits one inference in flight. Stop or navigation releases camera tracks, and unmount disposes the graph and transient tensors. Angle measurements are 2D estimates.

## Release verification and handbook checks

- A clean release snapshot passed `npm ci` from the lockfile and all four pinned asset downloads and SHA-256 checks. Strict TypeScript checking, **47 unit tests**, the production Vite build, **7 AI-7 browser groups**, and **4 classical browser groups** plus real AI-7 inference in the production preview passed. The build emits a size warning for the lazy AI-7 TensorFlow.js chunk.
- **AI-2** resolves the two-color chain as `R, G, R` in three attempts with zero backtracks. Search proves the two-color triangle unsatisfiable after standalone AC-3 leaves it arc-consistent. Easy and hard Sudoku solutions, deterministic counters and domain restoration passed.
- **AI-3** returns **40.214646%** at **15 °C**, **50%** at **20 °C**, and **59.785354%** at **25 °C**. Shoulder endpoints and the undefined-output case passed.
- **AI-4** returns the rectangle optimum **14** and the crossing tour length **18**. Default seeded replay, permutation integrity and elitism passed.
- **AI-7** returned all 17 joints and the approved native tensor signatures. CPU matched the reference exactly. WebGL maximum error was **4.67e−5** for logits, **5.05e−4** for offsets and **1.94e−4 source pixels** after decoding, within the [contract tolerances](simulations/src/core/pose/contract.json). Automatic CPU fallback, camera release, tensor teardown and the browser network checks passed.

Observations are local to the experiment session. CSP searches can grow exponentially, GA can return a suboptimal tour, and PoseNet assumes one person and can miss occluded joints. Chrome coverage includes mobile-size viewports and a simulated camera. Android parity, physical mobile devices and a physical webcam remain unverified.
