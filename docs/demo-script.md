# EvidenceLens v0.4 demo script

Target length: 90 seconds.

1. Open the homepage and explain that the public version keeps documents in the
   browser and never contains a model key.
2. Run one supported question in hybrid mode. Point to the answer citations,
   original chunks, lexical/vector score components, and verification checks.
3. Ask an unrelated question and show explicit refusal.
4. Open `/evaluation`. Compare BM25, hashing, BGE, and hybrid Recall@3/MRR.
5. Filter to cross-document failures and explain one missing expected source.
6. Show the model/data disclosure: 11 original cards, 44 cases, dataset hash,
   and the warning that results are not a production claim.
7. End on the repository architecture, automated tests, Docker startup, and
   privacy-safe request metrics.
