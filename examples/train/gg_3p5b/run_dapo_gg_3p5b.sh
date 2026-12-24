#!/usr/bin/env bash
# Colocated DAPO training+generation for gg-3.5b on DAPO-Math-17k (eval: AIME 2024) with Megatron,
# full fine-tuning. Megatron TP=1 (pure data parallel), one vLLM engine per GPU, 48 prompts x 8
# samples per step. Same algorithm settings as examples/train/granite/run_dapo_granite4p2_3b.sh.
#
# gg-3.5b is the TorchTitan `gpt_trainstation` model (flavor 4b_128k: 32 layers, hidden 2560,
# 32 heads of dim 128 with 8 KV heads, QK norm, tied LM head). MODEL_NAME is a checkpoint in the
# Qwen3 Hugging Face layout, as written by trainstation-project/torchtitan
# scripts/checkpoint_conversion/convert_gpt_trainstation_to_qwen3_hf.py; Megatron-Bridge's stock
# Qwen3Bridge and vLLM's Qwen3ForCausalLM load it, so no model code is needed here. Its chat
# template is Qwen4's: the model reasons inside <think>...</think> before the answer, which is why
# the response budget is 16k tokens (the template's default reasoning effort, high, is used; with
# generator.batched=true the engine renders the prompt, so chat_template_kwargs cannot be set).
# The reward only looks at the last \boxed{} of the reply.
#
#   bash examples/train/algorithms/dapo/prepare_dapo_data.sh
#   export WANDB_API_KEY=<your_key_here>   # or LOGGER=console
#   MODEL_NAME=<checkpoint dir> bash examples/train/gg_3p5b/run_dapo_gg_3p5b.sh
#
# Checkpoints every 50 steps and resumes from the latest one in CKPT_DIR.
#
# On AMD GPUs, run inside the SkyRL ROCm image with its own Python (`uv run --isolated` would resolve
# CUDA wheels):
#
#   SKYRL_PYTHON=python MODEL_NAME=<checkpoint dir> bash examples/train/gg_3p5b/run_dapo_gg_3p5b.sh
#
# Arguments after the script name are SkyRL overrides and win over the script's own.
set -x

: "${MODEL_NAME:?set MODEL_NAME to a gg-3.5b checkpoint directory in the Qwen3 Hugging Face layout}"
: "${DATA_DIR:=$HOME/data/dapo}"
: "${NUM_GPUS:=4}"
: "${LOGGER:=wandb}"  # change to "console" to print to stdout
: "${PROJECT_NAME:=dapo}"
: "${RUN_NAME:=dapo_gg_3p5b_megatron}"
: "${RUN_DIR:=$HOME/runs/dapo/$RUN_NAME}"
: "${CKPT_DIR:=$RUN_DIR/ckpts}"
: "${SKYRL_PYTHON:=uv run --isolated --extra megatron}"

TRAIN_FILE="$DATA_DIR/dapo-math-17k-cleaned.parquet"
TEST_FILE="$DATA_DIR/aime-2024-cleaned.parquet"

# Prompts per step and per policy update. Each update has MINI_BATCH_SIZE * N_SAMPLES_PER_PROMPT
# sequences, which must divide evenly over the NUM_GPUS data-parallel ranks.
TRAIN_BATCH_SIZE=48
MINI_BATCH_SIZE=48
N_SAMPLES_PER_PROMPT=8
MAX_PROMPT_LENGTH=$((1024 * 2))
MAX_RESPONSE_LENGTH=$((1024 * 16))
# Soft overlong punishment over the last 4k tokens of the response budget (main_dapo.py).
OVERLONG_BUFFER_LEN=$((1024 * 4))

export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800

$SKYRL_PYTHON -m examples.train.algorithms.dapo.main_dapo \
  data.train_data="['$TRAIN_FILE']" \
  data.val_data="['$TEST_FILE']" \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.policy_loss_type=dual_clip \
  trainer.algorithm.eps_clip_low=0.2 \
  trainer.algorithm.eps_clip_high=0.28 \
  trainer.algorithm.clip_ratio_c=10.0 \
  trainer.algorithm.loss_reduction=token_mean \
  trainer.algorithm.grpo_norm_by_std=true \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.overlong_buffer_len=$OVERLONG_BUFFER_LEN \
  trainer.algorithm.overlong_buffer_penalty_factor=1.0 \
  trainer.algorithm.off_policy_correction.tis_ratio_type=token \
  trainer.algorithm.off_policy_correction.token_tis_ratio_clip_high=2.0 \
  generator.apply_overlong_filtering=true \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.sampling_params.max_generate_length=$MAX_RESPONSE_LENGTH \
  generator.eval_sampling_params.temperature=1.0 \
  generator.eval_sampling_params.top_p=0.7 \
  generator.eval_sampling_params.max_generate_length=$MAX_RESPONSE_LENGTH \
  generator.n_samples_per_prompt=$N_SAMPLES_PER_PROMPT \
  generator.eval_n_samples_per_prompt=16 \
  trainer.policy.model.path="$MODEL_NAME" \
  trainer.strategy=megatron \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_nodes=1 \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS \
  trainer.policy.megatron_config.tensor_model_parallel_size=1 \
  trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
  trainer.policy.megatron_config.context_parallel_size=1 \
  generator.inference_engine.num_engines=$NUM_GPUS \
  generator.inference_engine.tensor_parallel_size=1 \
  generator.inference_engine.enforce_eager=true \
  generator.inference_engine.gpu_memory_utilization=0.5 \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.async_engine=true \
  generator.batched=true \
  environment.env_class=aime \
  trainer.epochs=10 \
  trainer.train_batch_size=$TRAIN_BATCH_SIZE \
  trainer.policy_mini_batch_size=$MINI_BATCH_SIZE \
  trainer.micro_forward_batch_size_per_gpu=4 \
  trainer.micro_train_batch_size_per_gpu=2 \
  trainer.update_epochs_per_batch=1 \
  trainer.max_prompt_length=$MAX_PROMPT_LENGTH \
  trainer.policy.optimizer_config.lr=1e-6 \
  trainer.policy.optimizer_config.num_warmup_steps=5 \
  trainer.policy.optimizer_config.weight_decay=0.1 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  trainer.eval_batch_size=1024 \
  trainer.eval_before_train=true \
  trainer.eval_interval=10 \
  trainer.ckpt_interval=50 \
  trainer.max_ckpts_to_keep=2 \
  trainer.hf_save_interval=-1 \
  trainer.resume_mode=latest \
  trainer.logger="$LOGGER" \
  trainer.project_name="$PROJECT_NAME" \
  trainer.run_name="$RUN_NAME" \
  trainer.log_path="$RUN_DIR/logs" \
  trainer.ckpt_path="$CKPT_DIR" \
  trainer.export_path="$RUN_DIR/exports" \
  "$@"
