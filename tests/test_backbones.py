"""Architecture paths of the supported backbones, on tiny random models."""
import re

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Gemma3Config, Gemma3ForConditionalGeneration, Qwen3Config, Qwen3ForCausalLM

from safety.checkpoint import merge_adapter
from safety.models.backbones import lora_targets
from safety.models.learner import tail_logits

TEXT = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=7, num_attention_heads=2, num_key_value_heads=1,
            head_dim=16, vocab_size=300, max_position_embeddings=512)


def gemma3():
    vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                  image_size=28, patch_size=14)
    return Gemma3ForConditionalGeneration(Gemma3Config(
        text_config={**TEXT, 'sliding_window': 16}, vision_config=vision, mm_tokens_per_image=1,
        image_token_index=299, boi_token_index=298, eoi_token_index=297))


def qwen3():
    return Qwen3ForCausalLM(Qwen3Config(**TEXT, tie_word_embeddings=True))


def adapted(build, multimodal):
    torch.manual_seed(0)
    base = build()
    targets = lora_targets(base, multimodal)
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, task_type='CAUSAL_LM',
                                            target_modules='(?:' + '|'.join(map(re.escape, targets)) + ')'))
    for name, parameter in model.named_parameters():
        if 'lora_B' in name:
            torch.nn.init.normal_(parameter, std=.05)
    return model, targets


@pytest.mark.parametrize('build,multimodal', [(qwen3, False), (gemma3, True)])
def test_lora_covers_the_language_model_only(build, multimodal):
    _, targets = adapted(build, multimodal)
    assert len(targets) == 7 * 7 + multimodal
    assert ('lm_head' in targets) == multimodal
    assert not any('vision' in name or 'projector' in name for name in targets)


def test_lora_covers_exaone_module_names():
    layer = torch.nn.ModuleDict({name: torch.nn.Linear(2, 2) for name in (
        'q_proj', 'k_proj', 'v_proj', 'out_proj', 'c_fc_0', 'c_fc_1', 'c_proj', 'lm_head')})
    assert len(lora_targets(layer)) == 7


@pytest.mark.parametrize('build,multimodal', [(qwen3, False), (gemma3, True)])
def test_training_gradients_and_tail_logits(build, multimodal):
    model, _ = adapted(build, multimodal)
    ids = torch.randint(5, 290, (2, 24))
    attention = torch.ones_like(ids)
    full = model(input_ids=ids, attention_mask=attention).logits
    tail = tail_logits(model, ids, attention, 15)
    assert torch.allclose(tail, full[:, 15:], atol=1e-5)
    tail.sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize('build,multimodal', [(qwen3, False), (gemma3, True)])
def test_restore_and_merge_keep_the_outputs(build, multimodal, tmp_path):
    model, _ = adapted(build, multimodal)
    ids = torch.randint(5, 290, (2, 24))
    with torch.no_grad():
        expected = model.eval()(input_ids=ids).logits
        model.save_pretrained(tmp_path / 'adapter')
        torch.manual_seed(0)
        restored = PeftModel.from_pretrained(build(), tmp_path / 'adapter').eval()
        assert torch.allclose(restored(input_ids=ids).logits, expected, atol=1e-5)
        merged = merge_adapter(model)
        assert torch.allclose(merged(input_ids=ids).logits, expected, atol=1e-4)
        merged.save_pretrained(tmp_path / 'merged')
        loaded = type(merged).from_pretrained(tmp_path / 'merged').eval()
        assert torch.allclose(loaded(input_ids=ids).logits, expected, atol=1e-4)
