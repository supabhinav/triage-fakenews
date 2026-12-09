"""Label conventions. Positive class (label 1) = fake in every dataset."""

# Snopes ratings -> binary label. Mixture / Unproven / Outdated (and anything else) are dropped.
SNOPES_REAL = {'True', 'Mostly True', 'Correct Attribution'}
SNOPES_FAKE = {'False', 'Mostly False', 'Miscaptioned', 'Misattributed', 'Labeled Satire', 'Originated as Satire', 'Legend'}

# Fakeddit subset: the authors' jsonl answer "Yes" (= fake) -> 1, "No" -> 0.
# MediaEval 2016: label == 'fake' -> 1, 'real' -> 0 (humour posts are labelled fake in the corpus).
