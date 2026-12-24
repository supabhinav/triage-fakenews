#!/bin/bash
# Run A of ../PROTOCOL.md on ONE GPU:  CUDA_VISIBLE_DEVICES=0 nohup bash go_fresh.sh &     (resumable; writes $W/FRESH_DONE)
# First, on a CPU session of the notebook that holds ckpt/ and fakeddit_tsv/:  bash go_fresh.sh sample
# No pip upgrades and no cache deletion, so a job on the other GPU is not disturbed. Never touches $W/results or $W/ckpt.
W=${W:-/kaggle/working}; export W HF_HOME=${HF_HOME:-/tmp/hf} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
L=$W/logs/fresh; mkdir -p $L; cd "$(dirname "$0")"; rm -f $W/FRESH_DONE
log(){ echo "$(date -u +%H:%M) $*" >> $L/stages.txt; }
fin(){ (cd $W && tar czf fresh_out.tgz fresh/results/*.csv fresh/results/*.txt fresh/results/*.json fresh/results/*.npz fresh/data/mediaeval_clean.csv logs/fresh 2>/dev/null); touch $W/FRESH_DONE; log "$1"; exit 0; }
step(){ python -u fresh_fd.py "$@" > "$L/$(echo $* | tr ' ' _).log" 2>&1; rc=$?; log "$* rc=$rc"; return $rc; }
if [ ! -d /tmp/raw/fakeddit_subset ]; then   # same file and md5 as setup_me.py, without its pip steps
  mkdir -p /tmp/raw; Z=/tmp/raw/fakeddit_subset.zip
  [ -f $Z ] || wget -q -O $Z https://ndownloader.figshare.com/files/54151397
  echo "ff15f06421ede911e5ce812bb155a748  $Z" | md5sum -c --quiet || fin "Fakeddit images not available"
  python -c "import zipfile;zipfile.ZipFile('$Z').extractall('/tmp/raw/fakeddit_subset')"
fi
step sample || fin "sample FAILED"
[ "$1" = sample ] && { log 'sample ready'; exit 0; }
step fusion; step fusion20; step q3; step lora b32; step lora clipL; step lora siglip; step qvl
step analyze; fin "FRESH_DONE"
