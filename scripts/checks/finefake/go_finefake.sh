#!/bin/bash
# Run B of ../PROTOCOL.md. Needs the notebook holding ckpt/, features/ and the original results/. Resumable. Writes $W/FF_DONE and $W/ff_out.tgz.
#   CPU session first:  nohup bash go_finefake.sh prep &     (Google Drive download, sampling; images kept in $W/ff/img)
#   GPU session:        nohup bash go_finefake.sh &          (needs both T4s for the 32B model)
# Never writes to $W/results or $W/ckpt.
W=${W:-/kaggle/working}; export W FWS=ff HF_HOME=${HF_HOME:-/tmp/hf}; L=$W/logs/ff; mkdir -p $L /tmp/raw; cd "$(dirname "$0")"; rm -f $W/FF_DONE
log(){ echo "$(date -u +%H:%M) $*" >> $L/stages.txt; }
fin(){ (cd $W && tar czf ff_out.tgz ff/results/*.csv ff/results/*.txt ff/results/*.json ff/results/*.npz ff/data/mediaeval_clean.csv logs/ff 2>/dev/null); touch $W/FF_DONE; log "$1"; exit 0; }
step(){ python -u finefake.py "$@" > "$L/$(echo $* | tr ' ' _).log" 2>&1; rc=$?; log "$* rc=$rc"; return $rc; }
Z=/tmp/raw/fakeddit_subset.zip
if [ ! -d /tmp/raw/fakeddit_subset ]; then
  [ -f $Z ] || wget -q -O $Z https://ndownloader.figshare.com/files/54151397
  echo "ff15f06421ede911e5ce812bb155a748  $Z" | md5sum -c --quiet || fin "Fakeddit images not available"
  python -c "import zipfile;zipfile.ZipFile('$Z').extractall('/tmp/raw/fakeddit_subset')"
fi
step prep || fin "prep FAILED"
[ "$1" = prep ] && { log "prep ready"; exit 0; }
python -c "import bitsandbytes" 2>/dev/null || pip install -q "bitsandbytes>=0.46.1" > $L/pip.log 2>&1
( export CUDA_VISIBLE_DEVICES=0; step fusion; step q3; step lora b32; step lora clipL ) &
( export CUDA_VISIBLE_DEVICES=1; step lora siglip; step llm vl7b; step llm llm14b ) &
wait
LLM_MAX_MIN=${LLM32_MAX_MIN:-50} step llm llm32b
python -u ff_ext.py > $L/ff_ext.log 2>&1; log "ff_ext rc=$?"      # see ff_ext.log: drop heads that do not reproduce
step analyze; fin FF_DONE
