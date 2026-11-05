# Metrics

EvalKit-Lite reports five numbers. Hit rate, MRR and faithfulness are averaged over the
questions that were scored on both sides; latency is summarized as p50 and p95.

## Hit rate@k

For each question the hit rate is 1 if at least one relevant document appears in the top `k`
retrieved ids and 0 otherwise. The reported value is the mean, so 0.75 means a relevant document
was in the top `k` for 75% of the questions. It is insensitive to the *order* inside the top `k`.

## MRR@k

The reciprocal rank is `1 / rank` of the first relevant document within the top `k`, or 0 if
there is none. The mean over questions rewards putting the right document first: finding it at
rank 1 scores 1.0, at rank 2 scores 0.5, at rank 3 scores 0.33.

## Faithfulness

Faithfulness asks an LLM judge whether the retrieved context supports an answer. For each
question EvalKit-Lite concatenates the text of the top `k` retrieved documents (looked up in
`dataset.corpus_path`) and sends the question, that context and the dataset's reference
`answer` to the judge. The judge replies with `FAITHFUL: yes|no` and `SCORE: 0.0-1.0`; the score
is averaged.

Because the answer comes from your dataset, not from a generator, this measures **how well
each retriever's context supports the reference answer**. It tells you whether a retriever
surfaced the facts needed, which is what you vary when you change chunking or retrieval. It
does not measure the faithfulness of a language model's own generated answers.

If a retriever returns no documents with known text, that question scores 0.0 without calling
the judge, and a warning is logged.

## Latency

Latency is the wall-clock time of the retriever call, in milliseconds, measured with
`time.perf_counter()`. p50 is the median and p95 the 95th percentile (linear interpolation). The
first query is often slower because models and caches warm up; with only a dozen questions p95
is dominated by one or two samples.

## Verdicts

Each row is labeled `better`, `worse` or `same`. For hit rate, MRR and faithfulness a delta
smaller than `metrics.verdict_tolerance` (default 0.01) is `same`. For latency lower is better
and a delta smaller than `max(1 ms, 5% of the baseline)` is `same`. These thresholds are
conventions, not statistical tests.

## Why an LLM judge is only an approximation

- **Judge bias.** Judges favor fluent text and can be swayed by position and wording.
- **Model dependence.** Scores from different judge models are not comparable. Keep the judge fixed when comparing versions.
- **Noise.** Small and free models are inconsistent. The same prompt can yield different scores.
- **Coarse scale.** A 0.0-1.0 score from a language model has no calibrated meaning.
- **Parsing.** If a reply has neither a `SCORE:` nor a `FAITHFUL:` line, the score is 0.0 and a warning is logged.

## Limitations

- **Small samples.** With 12 questions one question changes hit rate by 0.083. Treat small deltas as noise and grow the dataset before drawing conclusions.
- **Exact id matching.** Relevance is defined by document ids you label. If several documents answer a question, list them all in `relevant_ids`.
- **No significance testing.** There are no confidence intervals or paired tests.
- **Latency on a laptop.** Timings depend on machine load; rerun before trusting a small difference.
