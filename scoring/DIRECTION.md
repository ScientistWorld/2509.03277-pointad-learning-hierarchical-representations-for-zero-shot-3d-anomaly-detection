# Direction

Work within the paper's approach family: transfer frozen 2D vision-language
representations to 3D anomaly detection through multi-view rendering,
point-pixel correspondence, learned text prompts and geometry-aware point
aggregation, trained on auxiliary categories and applied zero-shot to new ones.

Measured on the hidden test (see HARDENING.md): more auxiliary training data
helps (+2.2 p_auroc, +3.3 aupro, +2.9 i_auroc, paired by seed); fusing several
vision layers by feature averaging hurts; dropping the DPAM-style local-feature
refinement costs little here; a three-seed ensemble is within seed noise.

Not this problem: per-category memory banks or other transductive comparison of
test clouds, hand-written geometric saliency rules, or training on the test
categories. These are scored by the same grader but are the baselines the
problem is meant to beat (all of them sit clearly below the reference on the
hidden test).
