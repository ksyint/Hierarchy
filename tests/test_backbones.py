"""LoRA placement, scoring, restore and merge on a tiny random model."""
import re

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from safety.models.backbones import lora_targets
from safety.models.learner import tail_logits


def qwen3():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=3, head_dim=16,
                                        num_attention_heads=2, num_key_value_heads=1, vocab_size=300,
                                        max_position_embeddings=512, tie_word_embeddings=True))


def adapted():
    base = qwen3()
    targets = lora_targets(base)
    assert len(targets) == 3 * 7
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, task_type='CAUSAL_LM',
                                            target_modules='(?:' + '|'.join(map(re.escape, targets)) + ')'))
    for name, parameter in model.named_parameters():
        if 'lora_B' in name:
            torch.nn.init.normal_(parameter, std=.05)
    return model


def test_lora_covers_exaone_module_names():
    layer = torch.nn.ModuleDict({name: torch.nn.Linear(2, 2) for name in (
        'q_proj', 'k_proj', 'v_proj', 'out_proj', 'c_fc_0', 'c_fc_1', 'c_proj', 'lm_head')})
    assert len(lora_targets(layer)) == 7


def test_training_gradients_and_tail_logits():
    model = adapted()
    ids = torch.randint(5, 290, (2, 24))
    attention = torch.ones_like(ids)
    full = model(input_ids=ids, attention_mask=attention).logits
    tail = tail_logits(model, ids, attention, 15)
    assert torch.allclose(tail, full[:, 15:], atol=1e-5)
    tail.sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_restore_and_merge_keep_the_outputs(tmp_path):
    model = adapted()
    ids = torch.randint(5, 290, (2, 24))
    with torch.no_grad():
        expected = model.eval()(input_ids=ids).logits
        model.save_pretrained(tmp_path / 'adapter')
        restored = PeftModel.from_pretrained(qwen3(), tmp_path / 'adapter').eval()
        assert torch.allclose(restored(input_ids=ids).logits, expected, atol=1e-5)
        merged = model.merge_and_unload(safe_merge=True)
        merged.save_pretrained(tmp_path / 'merged')
        loaded = Qwen3ForCausalLM.from_pretrained(tmp_path / 'merged').eval()
        assert torch.allclose(loaded(input_ids=ids).logits, expected, atol=1e-4)
