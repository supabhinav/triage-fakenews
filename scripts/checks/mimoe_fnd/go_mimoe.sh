#!/bin/bash
# Run C of ../PROTOCOL.md.  nohup bash go_mimoe.sh &   Seeds 0 and 2 on GPU0, seed 1 on GPU1 (GPUS=0 puts all three on one GPU).
# About 1 to 1.5 h per seed on a T4 (estimate, not measured). Finished seeds are skipped on a rerun. Writes $W/MIMOE_DONE and $W/mimoe_out.tgz.
W=${W:-/kaggle/working}; export W HF_HOME=${HF_HOME:-/tmp/hf}; H=$(cd "$(dirname "$0")"; pwd); R=/tmp/mimoe_repo; L=$W/logs/mimoe
mkdir -p $L $W/mimoe/results /tmp/raw; rm -f $W/MIMOE_DONE
log(){ echo "$(date -u +%H:%M) $*" >> $L/stages.txt; }
fin(){ (cd $W && tar czf mimoe_out.tgz mimoe/results logs/mimoe); touch $W/MIMOE_DONE; log "$1"; exit 0; }
pip install -q --no-deps positional-encodings pytorch-warmup timm > $L/pip.log 2>&1
[ -d $R ] || git clone -q https://github.com/yliuaa/MIMoE-FND $R || fin "clone FAILED"
(cd $R && git checkout -q 002e747829dffcb2925803bb617cd1f9dd2de20c) || fin "checkout FAILED"
M=$R/mae_pretrain_vit_base.pth; [ -s $M ] || wget -q -O $M https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth || fin "MAE weights FAILED"
Z=/tmp/raw/fakeddit_subset.zip
if [ ! -d /tmp/raw/fakeddit_subset ]; then
  [ -f $Z ] || wget -q -O $Z https://ndownloader.figshare.com/files/54151397
  echo "ff15f06421ede911e5ce812bb155a748  $Z" | md5sum -c --quiet || fin "Fakeddit images not available"
  python -c "import zipfile;zipfile.ZipFile('$Z').extractall('/tmp/raw/fakeddit_subset')"
fi
[ -d /tmp/raw/snopes_medical ] || { wget -q -O /tmp/raw/sn.zip https://ndownloader.figshare.com/files/53432579 && python -c "import zipfile;zipfile.ZipFile('/tmp/raw/sn.zip').extractall('/tmp/raw/snopes_medical')"; }
cd $R      # the network loads the MAE file from the current directory
run(){ g=$1; shift; for s in "$@"; do CUDA_VISIBLE_DEVICES=$g python -u $H/run_mimoe.py $R $s > $L/s$s.log 2>&1; log "seed $s rc=$? $(tail -n 1 $L/s$s.log | cut -c1-120)"; done; }
if [ "$GPUS" = 0 ]; then run 0 0 1 2; else run 0 0 2 & run 1 1 & wait; fi
fin MIMOE_DONE
