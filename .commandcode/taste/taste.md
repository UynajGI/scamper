# Taste

- Prioritizes physical correctness over feature count: verify implementations against the local literature corpus (`docs/ref/md/`, 200+ papers) and ED/analytic anchors instead of guessing, and never present unverified physics as finished. Confidence: 0.8
- Prefers a fast two-stage pipeline: subagents first implement many algorithms from the reference formulas, abstracting them into general, reusable software components (including user-customizable Hamiltonians) rather than single-purpose solvers, then validate in batches and fix failures. Confidence: 0.7
