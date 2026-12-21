"""Export a Megatron checkpoint of a text-only Qwen3.5 policy to a Hugging Face folder that vLLM can serve.

    python export_megatron_checkpoint.py <run>/ckpts/global_step_N <base model snapshot dir> <output dir>

Run it with the trainer's Python on one free GPU. The trainer keeps only the language model, so the output is the
base snapshot with every weight the checkpoint holds replaced; the rest (the vision tower) stays as in the base
model. Serve the result with `--language-model-only`.
"""

import glob
import os
import shutil
import sys

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file


def load_policy(base: str, checkpoint: str):
    """The checkpoint's policy as a Megatron model, and the bridge that maps it back to Hugging Face names."""
    from megatron.bridge import AutoBridge
    from megatron.core import dist_checkpointing
    from megatron.core import parallel_state as mpu
    from megatron.core import tensor_parallel
    from transformers import AutoConfig

    # Importing the worker applies SkyRL's Megatron patches and registers its model bridges.
    import skyrl.backends.skyrl_train.workers.megatron.megatron_worker as megatron_worker
    from skyrl.backends.skyrl_train.workers.megatron.model_bridges import (
        maybe_force_qwen35_text_bridge,
    )

    mpu.initialize_model_parallel(1)
    tensor_parallel.model_parallel_cuda_manual_seed(0)
    bridge = AutoBridge.from_hf_pretrained(base, trust_remote_code=True)
    maybe_force_qwen35_text_bridge(bridge, AutoConfig.from_pretrained(base))
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.mtp_num_layers = None
    megatron_worker._clear_mtp_hybrid_pattern(provider)
    provider.params_dtype = provider.pipeline_dtype = torch.bfloat16
    provider.bf16 = True
    provider.gradient_accumulation_fusion = False
    provider.finalize()
    model = provider.provide(pre_process=True, post_process=True).cuda().to(torch.bfloat16)

    state = dist_checkpointing.load({"model": model.sharded_state_dict()}, os.path.join(checkpoint, "policy"))
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    return model, bridge


def main(checkpoint: str, base: str, out: str) -> None:
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{29800 + os.getpid() % 90}", rank=0, world_size=1
    )
    torch.cuda.set_device(0)
    model, bridge = load_policy(base, checkpoint)

    # strict=False: the bridge writes only the language model's tensors.
    scratch = out.rstrip("/") + ".megatron_export"
    bridge.save_hf_weights([model], scratch, strict=False)
    trained = {}
    for shard in glob.glob(os.path.join(scratch, "*.safetensors")):
        trained.update(load_file(shard))

    os.makedirs(out)
    placed = changed = 0
    for name in sorted(os.listdir(base)):
        source = os.path.join(base, name)
        if not name.endswith(".safetensors"):
            if os.path.isfile(source):
                shutil.copy(source, os.path.join(out, name))
            continue
        weights = load_file(source)
        for key in weights.keys() & trained.keys():
            new = trained[key].to(weights[key].dtype)
            assert new.shape == weights[key].shape, key
            changed += not torch.equal(new, weights[key])
            weights[key] = new
            placed += 1
        save_file(weights, os.path.join(out, name), metadata={"format": "pt"})

    assert placed == len(trained), f"{len(trained) - placed} exported tensors are not in the base snapshot"
    print(f"{out}: {placed} tensors from the checkpoint, {changed} differ from the base model")
    del trained, weights
    shutil.rmtree(scratch, ignore_errors=True)  # a network disk keeps mapped files until the process exits


if __name__ == "__main__":
    main(*sys.argv[1:4])
