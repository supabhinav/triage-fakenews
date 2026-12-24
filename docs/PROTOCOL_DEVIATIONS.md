# Deviations from PROTOCOL.md (24 Dec 2026)
PROTOCOL.md itself is left unchanged.
- Run C, primary test: the 4k stack is seed 0 only, not an ensemble of seeds 0 to 2, because SigLIP-LoRA predictions were stored for seed 0 only. MIMoE-FND still uses three seeds, so this favours the baseline. Stated in the paper.
- Run C: Holm correction covers the four tests on Fakeddit (accuracy and AUC, two comparisons).
- Run A: no deviation. The stacks (3) and (4) use seed 0 only, as the protocol allows. The 20k gain, a secondary comparison, shrinks significantly (p = .03), so the paper gives the smaller gain next to the original one.
- Run B: one code fix after data preparation and before any post was scored. The platform map in finefake.py did not match FineFake's own names "snope" and "cdc_gov", so all Snopes and CDC posts were dropped. Two entries were added (snope -> Snopes group, cdcgov -> news group), which is the grouping PROTOCOL.md describes. The patched file is scripts/checks/finefake/finefake.py. Started 24 Dec 06:22 UTC.
- Run B data: official FineFake.zip, md5 9d6204147e6c00159ed7d587e33ed160. 1,000 posts per group; fake share Snopes .686, social .649, news .142. Removed: 11 overlapping posts, 52 near-duplicate images.
