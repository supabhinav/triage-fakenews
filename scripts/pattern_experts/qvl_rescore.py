# Re-score a saved Qwen-VL LoRA checkpoint at a different image resolution (test-time resolution ablation).
# usage: QVL_MAXPIX=512 CUDA_VISIBLE_DEVICES=0 python qvl_rescore.py <ckpt_name> [...]   e.g. sc20000_qvl3b_lora_s0
# writes results/{pre}<tag>_px{MAXPIX}_s<seed>.npy for val / test / snopes / me
import os, sys, time, numpy as np, torch
args = sys.argv[1:]; sys.argv = sys.argv[:1]
import qvl_lora as Q
from transformers import Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model
for name in args:
    seed = int(name.rsplit('_s', 1)[1]); out = f'{name.rsplit("_s", 1)[0]}_px{Q.MAXPIX}_s{seed}'; t0 = time.time()
    if os.path.exists(f'{Q.RES}/probs_me_{out}.npy'): print('skip', out, flush=True); continue
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(Q.MID, torch_dtype=torch.float16, device_map='cuda', low_cpu_mem_usage=True, attn_implementation='sdpa')
    cfg = LoraConfig(r=Q.R, lora_alpha=2 * Q.R, lora_dropout=0.05, bias='none', target_modules=r'^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$')
    model = get_peft_model(base, cfg); sd = torch.load(f'{Q.CK}/{name}.pt'); miss = model.load_state_dict(sd, strict=False)
    assert not [k for k in sd if k in miss.unexpected_keys], 'ckpt keys did not match'
    model.half(); va = list(Q.SPL[f'val_{seed}']); te = list(Q.SPL['test'])
    for pre, ids in (('probs_val_', va), ('probs_', te), ('probs_snopes_', Q.sn.id.tolist()), ('probs_me_', Q.me.id.tolist())):
        p = Q.predict(model, ids); np.save(f'{Q.RES}/{pre}{out}.npy', p); print(out, pre, len(p), f'{time.time()-t0:.0f}s', flush=True)
    yte = Q.rows.loc[[str(i) for i in te]].label.values; print(out, 'TEST', {k: round(v, 4) for k, v in Q.metrics(yte, np.load(f'{Q.RES}/probs_{out}.npy')).items()}, flush=True)
    del model, base; torch.cuda.empty_cache()
