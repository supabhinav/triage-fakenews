#!/usr/bin/env bash
# Retrieved evidence for the knowledge expert. Needs Java 21 + pyserini (Wikipedia DPR index, ~ 60 GB download) and ddgs.
# Web search results change over time: re-running retrieval will NOT give the exact same passages as in the paper.
# The released evidence sets (see README, "Released artifacts") let you skip retrieval and re-run only ev_llm.py.
set -euo pipefail
E=scripts/evidence
python $E/ev_prep.py
for d in snopes me fd; do EV_MODE=wiki python $E/ev_retrieve.py $d; EV_MODE=web python $E/ev_retrieve.py $d; done
for d in snopes me; do EV_MODE=cap python $E/ev_retrieve.py $d; done
python $E/ev_build.py snopes me fd
python $E/ev_llm.py vl7b snopes none,all_clean
python $E/ev_llm.py vl7b me none,all_clean,cap_clean
python $E/ev_llm.py 14b snopes web_clean,all_clean,wiki,web_dom,web_raw,cap_clean
python $E/ev_llm.py 14b me all_clean,web_clean,wiki,cap_clean,web_dom,web_raw
python $E/ev_llm.py 14b fd all_clean,web_clean,wiki
python $E/ev_llm.py 32b snopes web_clean,all_clean,web_raw
python $E/ev_llm.py 32b me all_clean,web_clean
python $E/ev_analysis.py
# Reverse image search evidence (Dec 12-13). Needs PicImageSearch==3.12.11. Uploads each dataset image to the engine.
# Only Yandex returned results from cloud IPs on 2026-12-12 (Bing: "BCID not found", Google Lens: 0 items).
for d in snopes me fd; do python $E/rev_retrieve.py yandex $d; done
python $E/rev_build.py yandex snopes me fd        # leak filters (fact-check domains, source-post URL / title match) -> revimg, allrev, revimg_raw
for d in snopes me fd; do CUDA_VISIBLE_DEVICES=1 python $E/ev_llm.py 14b $d revimg,allrev,revimg_raw; done & \
for d in snopes me fd; do CUDA_VISIBLE_DEVICES=0 python $E/ev_llm.py vl7b $d revimg,allrev; done & wait
for d in snopes me; do python $E/ev_llm.py 32b $d allrev; done
python $E/rev_analysis.py                          # -> results/rev_table.csv, revleak_diag.csv
