# Knowledge-guided native decode trials

Run `doc/evaluations/search_materialized_layers.py` with the checkpoint, installed workspace, causal layer captures and experiment output directory. The runner screens candidates on two prefixes. A candidate with a numerical mismatch or a slower median on either prefix is ineligible for the long-window trial.

For a shortlisted candidate, the runner queries the pinned Ascend knowledge index. A card may specify an instrumented stage and the candidate that exercises it in isolation. The current stage probes cover GDN recurrence and attention-side HC residual combine. The runner records NPU event pairs on up to eight tokens immediately before the timed tail, synchronizes, then measures the 700-token tail without those probes. Event spans describe elapsed time on the stream, which can include launch gaps. They cannot distinguish host stalls from device occupancy.

After a long-window rejection, the runner uses a stage delta only when both baseline/candidate timing pairs agree on its direction. It orders the remaining eligible candidates by that evidence, favoring isolation of a stage with a measured saving. Missing or conflicting evidence preserves the prefix order for unsupported stages. Changing the order cannot promote a candidate. Promotion to a service trial still requires zero differences in the complete layer output and final states and gains in both long-window timing pairs.

Each `knowledge-<layer>-<candidate>.json` records the query, index digest, pinned references, measured stage gains, decision and next candidates. Its matching `tail-<layer>-<candidate>.json` contains timing and accuracy evidence. Final service acceptance measures end-to-end latency and task accuracy separately.
