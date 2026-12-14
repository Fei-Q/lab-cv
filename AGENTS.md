# Contributor guidance during submission cleanup

Follow the user-approved [cleanup plan](CLEANUP_PLAN.md). The canonical technical references are [Methods](docs/METHODS.md), [Reproducibility](docs/REPRODUCIBILITY.md) and [Data access](docs/DATA_ACCESS.md). The previous extensive research instructions and historical decisions remain preserved at [the archive commit](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/AGENTS.md).

- Work on submission-cleanup incrementally; preserve main and archive/research-history until verified and approved. No force-push.
- Preserve research validity, official splits, original annotations, raw predictions, checkpoint lineage and exact executed package hashes. Do not replace historical scores with new metrics or silently alter data, prompts, sampling, scoring or source behavior.
- Keep original source snapshots, ordered patches and continuation manifests intact. Do not claim a source-only checkout is training-ready without external data/weights or verified dependencies.
- Keep restricted datasets, videos, weights, private predictions, credentials and generated outputs out of Git unless permission is established. Never change repository/Drive sharing to simplify cleanup.
- Distinguish observed events from expected protocol, annotation agreement from independently verified correctness, replay from fresh inference, window evaluation from whole-recording/real deviation/generalization claims.
- No new training, GPU allocation, inference, purchases or material research direction changes are authorized by this cleanup. Explain consequential assumptions, preserve original results and obtain explicit approval for changes outside the agreed scope.
- Earlier source READMEs may link to legacy docs while migration proceeds. Do not delete dependencies or those docs until the relevant source/result migration and final audit are complete.
