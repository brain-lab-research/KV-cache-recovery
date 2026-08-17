import torch.nn as nn

def untie_weights(model):
    if hasattr(model, 'lm_head') and hasattr(model, 'model'):
        if hasattr(model.model, 'embed_tokens'):
            if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
                print("Untying tied weights...")

                new_lm_head_weight = model.lm_head.weight.data.clone()

                old_lm_head = model.lm_head
                new_lm_head = nn.Linear(
                    old_lm_head.in_features,
                    old_lm_head.out_features,
                    bias=old_lm_head.bias is not None
                )

                new_lm_head.weight = nn.Parameter(new_lm_head_weight)
                if old_lm_head.bias is not None:
                    new_lm_head.bias = nn.Parameter(old_lm_head.bias.data.clone())

                model.lm_head = new_lm_head

                print("Weights untied successfully")
                print(f"   lm_head pointer: {model.lm_head.weight.data_ptr()}")
                print(f"   embed_tokens pointer: {model.model.embed_tokens.weight.data_ptr()}")

                return True
            else:
                print("Weights already untied")
                return False
    return False
