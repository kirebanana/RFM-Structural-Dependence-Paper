# Implementation and methodology

[Results](../results/README.md) · [Setup and commands](REPRODUCIBILITY.md)

## Entry points

| Comparison | Runner | Saved-result analysis |
|---|---|---|
| F1 DNF or qualifying top-three, clean/partial/full | [`run_clean_rewire.py`](../experiments/run_clean_rewire.py), `execute_matrix` | [`analyze_preliminary.py`](../experiments/analyze_preliminary.py) |
| F1 DNF relation, query-cycle and visible-support controls | [`run_relation_controls.py`](../experiments/run_relation_controls.py), `run_controls` | [`analyze_relation_controls.py`](../experiments/analyze_relation_controls.py) |
| ArXiv/Trial, relation controls or clean/partial/full | [`run_database_replications.py`](../experiments/run_database_replications.py), `run_replication` | [`analyze_database_replications.py`](../experiments/analyze_database_replications.py) |

F1 uses the complete test sets. [`replication.py`](../src/rfm_structure/replication.py)
selects a fixed uniform sample of 512 official test rows per ArXiv/Trial task
without replacement (seed `20261007`) and resolves link groups from the schema.
All runners use the same frozen classifier, context/local budgets `48/24` and
`128/64`, and matching seeds `101`, `202`, and `303`.

## Follow a batch through the code

| Stage | Module and function | What it does |
|---|---|---|
| Sample cells | [Rustler sampler](../vendor/relational-transformer/rustler/src/fly.rs), `seq_build` | Starts from the query row, then can collect around other task examples. The total and local budgets count **cells**, not rows. |
| Filter by query time | [`data.py`](../src/rfm_structure/data.py), `load_availability_policy`; [`validation.py`](../src/rfm_structure/validation.py), `available_context` | Resolves time columns and forecast horizons from manifests. Masks future-dated cells and labels whose forecast windows have not closed. Keeps declared timeless rows. Does not refill or reorder the context. |
| Change selected links | [`rewiring.py`](../src/rfm_structure/rewiring.py), `rewire_f2p_nbr` | Reassigns the parent IDs in `f2p_nbr_idxs`, using `f2p_rel_idxs` to keep relation types separate. Source rows, slots, sampled cells, values and labels stay fixed. |
| Validate | [`validation.py`](../src/rfm_structure/validation.py), `rewire_and_validate_batch` | Checks the time policy, permitted slots, repeated-cell consistency, parent multiplicities and exposure counts. Missing timestamps in temporal tables and unresolved row identities fail validation. |
| Score | [F1 runner](../experiments/run_clean_rewire.py), `BaseWrap` and `RewireWrap`; [RT model](../vendor/relational-transformer/src/rt/model.py) | Replays the validated contexts with the same frozen weights. RT masks the query answer and uses the parent IDs for feature/neighbor attention. Matching precedes inference microbatching. |
| Save | Runners and `write_exposure_npz` in [`validation.py`](../src/rfm_structure/validation.py) | Saves aligned scores, labels and query IDs; per-query and per-relation exposure; manifests with checkpoint and artifact identities. |

The runners validate coverage and all requested conditions before loading
weights. Fingerprints bind inference to those inputs. F1 controls reuse the
clean scores after checking that the query panel, contexts and checkpoint match.
Time filtering happens **after** sampling; this checks what reaches inference,
not whether retrieval itself was historically clean. Mature support labels can
come from earlier train, validation or test windows.

## What the matching code changes

- **Unit of accounting:** one source row and foreign-key slot per context. The
  parent must be present in the retained context. Repeated cells of a source
  row share the same parent assignment and count once. `f2p_rel_idxs` is
  intervention metadata; RT does not use it as a learned feature.
- **Full and partial:** minimum-cost matching maximizes changed parent IDs
  while preserving parent multiplicities within each relation and forbidding
  self-links. Partial visits complete cycles in seeded order and keeps a cycle
  only if it moves the total closer to `round(strength × maximum changes)`.
  It need not change half the eligible links.
- **Relation and cycle controls:** keep selected relations or complete cycles
  from the seeded full assignment. Cycles touching the query can also move
  other rows; cycles excluding it can still move rows with hidden labels.
- **Visible-support control:** `visible_support_source_mask` selects non-query
  rows with a retained, finite label in the prediction column. Matching is
  solved again within that pool; all other links stay fixed. This changes the
  connection of the entire support row, not the answer value in isolation.

Exposure records distinguish eligible links, the permitted maximum and actual
changes. `changed / eligible` and `changed / maximum` have different denominators;
undefined ratios are stored as NaN in NPZ and null in JSON. Changes in attention
fanout (how many cells a token can read) are recorded, not rejected.

## Preparing and checking evidence

- [`prepare_replication_embeddings.py`](../experiments/prepare_replication_embeddings.py)
  encodes text and column lookups for the fixed ArXiv/Trial panels with
  MiniLM-L12-v2. `validate_embedding_scope` checks encoder provenance and the
  embedding file hash; `validate_panel` checks the sampled context fingerprints
  and rejects nonfinite vectors in the input. Unused entries can remain NaN, so
  those files are specific to the selected panels.
- [`analysis.py`](../src/rfm_structure/analysis.py) checks prediction alignment
  and summarizes AUROC, rewired-minus-clean AUROC and paired raw-score changes.
  Rewired AUROC is calculated separately per seed before averaging.
  [`analyze_final_results.py`](../experiments/analyze_final_results.py) verifies
  the fixed [artifact bundle](../results/final/2026-10-19/README.md) without
  running inference.
- [`exploratory.py`](../src/rfm_structure/exploratory.py) computes paired
  resampling intervals (2,000 replicates): by date and driver for F1, and by
  entity for the single-date ArXiv/Trial panels. The intervals are descriptive
  for the fixed checkpoint and matching seeds.
- `rq2_feature_schema` in [the F1 control analysis](../experiments/analyze_relation_controls.py)
  separates context-only features, matching-derived budgets and realized
  diagnostics. `grouped_sensitivity_prediction` predicts the log-transformed
  absolute score shift (averaged across seeds) on affected records using ridge
  regression with five date- or driver-held-out folds and train-fold scaling.
  This predicts sensitivity, not the task outcome.

For regression checks, start with [rewiring strengths](../tests/test_strengths.py),
[time availability](../tests/test_availability.py),
[visible support](../tests/test_visible_support.py) and
[artifact verification](../tests/test_final_artifacts.py).
