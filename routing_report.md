# Routing Report - Module 8 Tuesday Stretch

## 1. Per-Query-Type Classifier Accuracy

I used a rule-based classifier because the assignment's 60-pair set has a clear split: factoid queries contain rare lexical keys, while paraphrastic queries depend on semantic similarity. The rules send code-like or identifier-heavy queries to `factoid`: hex values, version strings, IP addresses, dotted API paths, selected file extensions, mixed letter/digit tokens, long CamelCase identifiers, and uncommon all-caps tokens. Queries without those signals default to `semantic`; `mixed` is reserved for comparison-style queries that also contain exact quoted phrases or named-phrase context.

For evaluation I mapped the dataset label `paraphrastic` to the router label `semantic`. On the 60 labeled queries, the classifier scored 60/60 overall: factoid 30/30, semantic 30/30. The provided set has no gold `mixed` examples, so mixed accuracy is not measured on this file.

## 2. Routed Retriever Metrics

Local evaluation used `data/retrieval_eval.jsonl`, `k=10`, and the provided Weaviate helpers. Results:

| Retriever | recall@5 | recall@10 | MRR |
|---|---:|---:|---:|
| BM25 (baseline) | 0.5667 | 0.6333 | 0.5474 |
| Dense (baseline) | 0.9000 | 0.9333 | 0.6703 |
| Hybrid alpha=0.5 (baseline) | 0.8500 | 0.9833 | 0.6863 |
| Routed | 0.9833 | 1.0000 | 0.7790 |

The routed retriever improves recall@5 by routing all rare-key factoids to BM25 and routing all paraphrastic queries to dense search. It also improves MRR because many exact-key factoids land at BM25 rank 1.

## 3. When Does Routing Win, When Does It Lose, Why

Routing wins when the best retriever depends on the query type. For example, `What is the AskDeveloperIfThereIsDocumentationLyingSomewhereAround pseudocode about?`, `What is the EmissionFactorIndirectBackgroundVolatisation enum value in this nitrogen-loss code?`, and `What is the FollowSymLinks RewriteEngine .htaccess pattern for redirecting yoursite.com?` are rare lexical-key factoids. BM25 finds them immediately while dense misses or ranks them lower. Conversely, paraphrastic queries such as `How to make my page load faster?`, `Android Jelly Bean: fix search button`, and `Are custom ROMs really required?` need dense retrieval because BM25 misses the duplicate-question wording.

The router loses on `How can I sell a legacy program rewrite to the business?`. The classifier correctly treats it as semantic, but dense ranks the gold document 8th; BM25 misses it in the top 10 and hybrid ranks it 9th. That failure is not a routing error so much as a hard semantic-neighbor case. A next improvement would be a second-stage reranker over the top dense and hybrid candidates, or a confidence rule that merges dense and BM25 results when the top dense scores are close.
