# AIC2026 local evaluation harness

This harness creates a machine-readable, comparison-ready snapshot of the current KIS, Q&A, and TRAKE behavior. It calls the existing public pipelines; it does not rebuild or alter an index, dataset, model, retrieval rule, ranking rule, fusion rule, or UI path.

The suite is deliberately described as a **local regression suite**. Its known cases are useful for preventing regressions, but their small and non-random sample is not an estimate of global AIC2026 performance.

## Inputs and provenance

The versioned workload is [`aic2026_eval_manifest.json`](aic2026_eval_manifest.json). It contains the required cutoffs, execution protocol, non-scored warmups, and ground truth:

- KIS loads the existing cases from `kis_special_cases.json`. The intentionally ambiguous cyclist case is reported as diagnostic-only and does not enter protected aggregate quality metrics.
- Q&A has two locally verified cases. Answer aliases and semantic concept groups are separate from strict accepted evidence frames.
- TRAKE includes the five existing video-only CSV regression cases. Their event-frame metrics are `N/A`, because no frame labels are asserted for them.
- TRAKE also includes one locally human-verified four-event salmon sequence. Every accepted frame is a strict keyframe/original-frame pair checked against the local image and mapping CSV; no broad intervals were invented.

Changing a query, label, accepted answer, accepted frame, cutoff, warmup, or protocol changes the workload/protocol fingerprint. Such a run is a new benchmark version and is not directly gate-comparable to the old baseline.

## Run a snapshot

From the repository root:

```powershell
python scripts/evaluate_aic2026.py run `
  --manifest benchmarks/aic2026_eval_manifest.json `
  --output benchmarks/baselines/aic2026_local_baseline.json
```

Use `python scripts/evaluate_aic2026.py run --help` for optional task, mode, and live-answer controls. The manifest is the default source of protocol values.

The first model/index load can be slow and memory-sensitive. Initialization and one non-scored warmup per task are recorded separately. Timed case samples after that warmup are the warm-latency population. The run stores raw per-case results, errors, per-stage timings, aggregates, environment details, git state, and fingerprints, so an aggregate can be audited back to its cases.

`OPENAI_API_KEY` is not needed for KIS or Q&A evidence retrieval. A live key is needed for the configured Q&A answer call and the current TRAKE decomposer. When live Q&A answering is deliberately unavailable, answer metrics are `N/A`; retrieval and evidence metrics remain scoreable. A TRAKE decomposition failure is a case error and a miss, not `N/A`.

Once a baseline has been reviewed and accepted, treat its JSON as immutable. Do not manually edit it or reuse its output path for later candidates. Give each candidate a separate path, for example:

```powershell
python scripts/evaluate_aic2026.py run `
  --manifest benchmarks/aic2026_eval_manifest.json `
  --output benchmarks/results/candidate-after-change.json
```

Commit or otherwise archive the accepted baseline together with its manifest and policy. A new baseline should be created only through an explicit benchmark-version decision, not as a way to hide a regression.

## Metric semantics

All ranks are one-based. `Recall@K` is `hit_count / denominator`, and the snapshot preserves both integers. Gates compare hit counts rather than rounded floats.

### KIS

KIS video recall ranks the first occurrence of any gold video after video-ID normalization and stable video deduplication. It reports `Recall@1`, `@5`, `@20`, `@50`, and `@100`. KIS deliberately requests 2,000 final frames for this evaluation rather than the general 100-result depth: the production diversity cap permits at most three frames per video, so 100 returned frames cannot contain 100 unique-video ranks. The deeper read is required to make unique-video `Recall@100` a real measurement. It changes only evaluator output depth, not retrieval or ranking behavior. The current KIS source cases have video labels only, so KIS frame recall is not claimed.

### Q&A

Q&A reports a cutoff only when the pipeline actually exposes enough ranked candidates or evidence rows to observe that rank. Candidate-video ranking is intentionally capped below some of the requested high cutoffs; a cutoff above the effective output depth is `N/A`, not an inferred miss. Ranked visual evidence uses the same rule independently, so a frame cutoff may be available even when the corresponding candidate-video cutoff is not.

Answer scoring has complementary views:

- **Exact answer correctness** compares the normalized predicted answer with every accepted alias. Normalization folds Unicode accents and case, retains alphanumeric tokens, and collapses whitespace.
- **Token F1** is the best token-overlap F1 against the accepted aliases. It is diagnostic and gives partial credit without redefining correctness.
- **Semantic answer correctness** is deterministic concept coverage, not an LLM-as-judge. Every required concept group must be matched at the case's declared threshold. This accepts natural short variants without tying the evaluator to one generated sentence.

Evidence-frame correctness uses the declared `match_policy`. For the current `any` labels, a hit must have the gold video and either the exact accepted keyframe ID or exact mapped original frame ID. The separately reported selected-evidence metric checks the final answer submission frame, not merely whether a correct frame appeared somewhere in retrieval.

### TRAKE

TRAKE video recall ranks the gold video in the final deduplicated video results at all five cutoffs.

For an event with frame ground truth, event-frame correctness compares the selected frame for that ordered event with its strict accepted set. Event-frame accuracy divides matched annotated events by annotated events. Sequence-frame accuracy is one only when every annotated event in the case is correct and in the expected event order. Unannotated canonical events remain visible in raw output but are not silently scored as failures.

The five inherited TRAKE CSV cases are therefore video-scoreable but event-frame `N/A`. The verified salmon sequence is both video- and event-frame-scoreable.

### `N/A`, misses, and errors

`N/A` means that a denominator genuinely does not exist, an explicitly optional capability such as live Q&A answering was not run, or the pipeline's effective ranked-output depth is smaller than the requested cutoff. It is represented as unavailable metadata, not the number zero. In particular, the evaluator never treats absence beyond a capped QA candidate list as a measured retrieval miss.

A scoreable case that returns no gold item is a miss. An exception, timeout, malformed output, or remote failure on a scoreable case is recorded as an error and also contributes a miss. Suppressing failed cases from the denominator is forbidden. If a protected baseline metric disappears from a candidate, the comparison is `INCOMPLETE`, not a pass.

## Latency

The snapshot records raw wall-clock time and every numeric stage exposed by a pipeline, then reports sample count, mean, p50, p95, and max in seconds. Initialization and warmups are not mixed into warm case latency.

Latency comparisons are hard-gated only when the environment fingerprint is compatible. The policy rejects p50 only when both the 10% and 0.10-second allowances are exceeded, and rejects p95 only when both the 15% and 0.50-second allowances are exceeded. Max is recorded as a tail diagnostic, not hard-gated by default.

Stages that include a live remote call—TRAKE decomposition/VLM and Q&A answer generation—are report-only latency because service-side variance is not a reliable local code regression signal. Local retrieval, scoring, fusion, mapping, and evidence stages remain eligible for gates. With only a few cases, p95 is a useful repeatable regression sentinel, not a statistically precise production tail estimate.

## Compare against the baseline

```powershell
python scripts/evaluate_aic2026.py compare `
  --baseline benchmarks/baselines/aic2026_local_baseline.json `
  --candidate benchmarks/results/candidate-after-change.json `
  --policy benchmarks/aic2026_gate_policy.json `
  --output benchmarks/results/candidate-after-change.gate.json
```

Use `python scripts/evaluate_aic2026.py compare --help` as the authority for optional report and waiver flags.

Before scoring regressions, the gate requires compatible suite, workload, ground-truth dataset identity, and evaluation protocol. Model, code, and derived-index fingerprints are recorded and reported but are not compatibility blockers: those are exactly the components a future optimization is expected to change. A changed workload, label set, source dataset identity, or scoring protocol is `INCOMPARABLE`; a missing protected metric or fewer required latency samples is `INCOMPLETE`.

The default quality rule is strict: no protected hit count may decrease. A gain at a larger cutoff cannot repay a loss at a smaller cutoff, and a gain in one task cannot silently repay a loss in another. Case errors may not increase.

Exit codes are designed for CI and local automation:

| Code | Meaning |
| ---: | --- |
| 0 | `PASS` or `PASS_WITH_WAIVERS` |
| 1 | unwaived regression (`FAIL`) |
| 2 | malformed or incomplete comparison |
| 3 | incomparable workload, protocol, source dataset, or latency environment |
| 4 | inconclusive result |
| 5 | evaluator internal error |

## Justified tradeoff waivers

Waivers are exceptional, machine-checked records—not comments that disable a gate. Each waiver names one regressed metric, pins the exact baseline and candidate snapshot fingerprints, limits the allowed regression, names a measured benefit that actually improved, gives an owner and substantive reason, and expires.

Example waiver file:

```json
{
  "schema_version": "aic2026-eval-waivers/v1",
  "waivers": [
    {
      "id": "qa-exact-for-semantic-2026-08",
      "metric": "qa.answer_exact_accuracy",
      "baseline_snapshot_fingerprint": "<baseline fingerprint>",
      "candidate_snapshot_fingerprint": "<candidate fingerprint>",
      "maximum_regression": 1,
      "required_benefit": {
        "metric": "qa.answer_semantic_accuracy",
        "minimum_improvement": 1
      },
      "reason": "A reviewed answer phrasing becomes less literal while semantic correctness improves on a separately labeled case.",
      "owner": "evaluation-owner",
      "expires_at_utc": "2026-09-30T00:00:00Z"
    }
  ]
}
```

Pass it only when comparing the two pinned snapshots:

```powershell
python scripts/evaluate_aic2026.py compare `
  --baseline benchmarks/baselines/aic2026_local_baseline.json `
  --candidate benchmarks/results/candidate-after-change.json `
  --policy benchmarks/aic2026_gate_policy.json `
  --waivers benchmarks/results/candidate-after-change.waivers.json `
  --output benchmarks/results/candidate-after-change.gate.json
```

An expired, malformed, over-broad, unpinned, or benefit-free waiver is rejected. Errors and compatibility failures are not waivable.

## Updating the suite safely

Add cases because they are representative, verified, and provenance-backed—not because a particular implementation currently ranks them well. Never add a broad frame interval merely to convert a miss into a hit. A new annotation should identify who or what verified it and the exact local source used. Any label correction or suite expansion creates a new workload fingerprint; preserve the previous snapshot for historical comparison and establish the next baseline explicitly.
