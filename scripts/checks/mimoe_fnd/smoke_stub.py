# test only: tiny random encoders and a toy tokenizer, so the whole loop runs on a CPU without downloads
import torch, transformers as T, models_mae
from functools import partial
V = T.CLIPModel; bc = T.BertConfig(vocab_size=100, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64)
cc = T.CLIPConfig(text_config=dict(vocab_size=100, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, eos_token_id=2, bos_token_id=1, pad_token_id=0), vision_config=dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, patch_size=32), projection_dim=512)
T.BertModel.from_pretrained = classmethod(lambda c, *a, **k: c(bc)); V.from_pretrained = classmethod(lambda c, *a, **k: c(cc))
class Tok:
    def __call__(s, t, max_length=77, **k):
        x = torch.zeros(len(t), max_length, dtype=torch.long)
        for i, q in enumerate(t):
            w = [3 + sum(map(ord, u)) % 90 for u in q.split()][:max_length - 1] + [2]; x[i, :len(w)] = torch.tensor(w)
        return dict(input_ids=x, attention_mask=(x > 0).long(), token_type_ids=x * 0)
class P: tokenizer = Tok(); image_processor = T.CLIPImageProcessor(size={'shortest_edge': 224}, crop_size=224)
T.BertTokenizer.from_pretrained = classmethod(lambda c, *a, **k: Tok()); T.CLIPProcessor.from_pretrained = classmethod(lambda c, *a, **k: P())
models_mae.__dict__['mae_vit_base_patch16'] = partial(models_mae.MaskedAutoencoderViT, patch_size=16, embed_dim=768, depth=1, num_heads=12, decoder_embed_dim=16, decoder_depth=1, decoder_num_heads=2, mlp_ratio=1); _l = torch.load
torch.load = lambda f, *a, **k: {'model': {}} if 'mae_pretrain' in str(f) else _l(f, *a, **k)
