#!/usr/bin/env bash
# Fully-async RL on Harbor terminal tasks (CalibForge, TMax, ...) with Terminus 2, evaluated on Terminal-Bench:
# Megatron policy, vLLM engines on the other GPUs (not colocated), every model call captured by skycap (token mode),
# sandboxes on Daytona. Terminus runs on the cluster (terminus_think.TerminusThink) and drives each sandbox through
# the provider's exec API, so sandboxes never need to reach the cluster.
#
#   export DAYTONA_API_KEY=... WANDB_API_KEY=...
#   MODEL=Qwen/Qwen3.5-9B TASKS_DIR=<train tasks> EVAL_TASKS_DIR=<eval tasks> RUN_NAME=<name> \
#     bash examples/train_integrations/harbor_skycap/run_fully_async_terminus.sh [overrides...]
#
# The defaults are the Qwen3.5-9B CalibForge v2 recipe (TB2.1 21-25% -> 34.6% in 104 steps on 32 B200):
# DPPO (delta 0.15), prompt_mean loss reduction, lr 2e-6, adam betas [0.9, 0.98], wd 0.01, no std normalization,
# zero-variance filter, 32 prompts x 16 samples per step, max staleness 3, sticky least-loaded routing with a
# weight-version cache salt, temperature 1.0 / top_p 1.0, 131072-token context, one reply capped at 16384 tokens,
# Terminus with thinking kept, no summarization, 250 turns and a 3600 s agent timeout; a timeout or a full context
# trains as reward 0. That run had Terminus inside each sandbox; here it runs on the cluster.
#
# On AMD GPUs, run inside the SkyRL ROCm image with its own Python and vLLM's ray executor:
#
#   SKYRL_PYTHON=python EXECUTOR_BACKEND=ray bash examples/train_integrations/harbor_skycap/run_fully_async_terminus.sh
#
# Layout: the trainer takes POLICY_GPUS_PER_NODE GPUs on each of POLICY_NUM_NODES nodes, and NUM_ENGINES engines of
# TP_SIZE GPUs take the rest. Two 8-GPU nodes: the defaults with NUM_ENGINES=4. One node:
# POLICY_GPUS_PER_NODE=2 NUM_ENGINES=3.
#
# To evaluate a checkpoint, resume from it with eval before training and stop the run once
# $RUN_DIR/exports/dumped_evals has the step's results:
#   RESUME_PATH=<run>/ckpts/global_step_N EVAL_BEFORE_TRAIN=true EVAL_SAMPLES=5 MAX_MODEL_LEN=262144 MAX_CONCURRENCY=110
# To serve a checkpoint with vLLM instead (for an outside eval harness), export it to a Hugging Face folder with
# export_megatron_checkpoint.py.
#
# Qwen3.5-4B on TMax v1.1 (task set from prepare_tmax_tasks.py), one node of 8 MI355X, 2 trainer GPUs and 6 engines:
#   MODEL=<Qwen3.5-4B snapshot> TOKENIZER=Qwen/Qwen3.5-4B SERVED_MODEL_NAME=qwen3.5-4b TASKS_DIR=<tmax tasks> \
#   SKYRL_PYTHON=python EXECUTOR_BACKEND=ray POLICY_GPUS_PER_NODE=2 MEGATRON_TP=1 NUM_ENGINES=6 TP_SIZE=1 \
#   GPU_MEMORY_UTILIZATION=0.90 MAX_CONCURRENCY=400 MAX_TURNS=40 SKYCAP_VERIFIER_RETRIES=0 MAX_CKPTS=5 \
#   MAX_TOKENS_PER_MICROBATCH=32768 RECOMPUTE_FREE_TOKEN_LAYERS=900000 \
#     bash examples/train_integrations/harbor_skycap/run_fully_async_terminus.sh \
#     generator.inference_engine.engine_init_kwargs.attention_backend=ROCM_AITER_UNIFIED_ATTN \
#     trainer.fused_lm_head_logprob_backend=triton
# Keep MAX_CONCURRENCY low enough that each engine's KV cache stays under about 60%: past 65-70% the prefix-cache
# hit rate collapses, and trajectories get longer as training goes on (768 was fine at step 40 and thrashed by 60).
#
# Arguments after the script name are SkyRL overrides and win over the script's own.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"

: "${MODEL:=Qwen/Qwen3.5-9B}"
: "${SERVED_MODEL_NAME:=qwen3.5-9b}"
# The model's Hugging Face id, which picks skycap's renderer when MODEL is a local directory.
: "${TOKENIZER:=Qwen/Qwen3.5-9B}"
: "${TASKS_DIR:?set TASKS_DIR to the directory of Harbor training tasks}"
: "${EVAL_TASKS_DIR:=$TASKS_DIR}"
: "${RUN_NAME:=terminus-fully-async}"
: "${RUN_DIR:=$HOME/runs/$RUN_NAME}"
: "${PROJECT:=skycap-terminus-fully-async}"
: "${LABELS_OWNER:=${USER:-skyrl}}"
: "${SKYRL_PYTHON:=uv run --isolated --extra megatron --extra harbor --extra skycap}"
: "${EXECUTOR_BACKEND:=mp}"
: "${DAYTONA_API_KEY:?export DAYTONA_API_KEY}"
: "${LOGGER:=$([[ -n "${WANDB_API_KEY:-}" ]] && echo wandb || echo console)}"

: "${POLICY_NUM_NODES:=1}"
: "${POLICY_GPUS_PER_NODE:=8}"
: "${MEGATRON_TP:=2}"
: "${NUM_ENGINES:=12}"
: "${TP_SIZE:=2}"
: "${GPU_MEMORY_UTILIZATION:=0.85}"
: "${MAX_MODEL_LEN:=131072}"
: "${MAX_TOKENS_PER_TURN:=16384}"
# Trainer micro-batch token cap, and the token x layer budget that may skip activation recompute
# (0 recomputes every layer). A smaller cap lets short trajectories skip recompute entirely.
: "${MAX_TOKENS_PER_MICROBATCH:=$MAX_MODEL_LEN}"
: "${RECOMPUTE_FREE_TOKEN_LAYERS:=0}"

: "${TRAIN_BATCH_SIZE:=32}"
: "${GROUP_SIZE:=16}"
: "${MAX_STALENESS_STEPS:=3}"
: "${NUM_PARALLEL_GENERATION_WORKERS:=$((TRAIN_BATCH_SIZE * (MAX_STALENESS_STEPS + 1)))}"
# Trials in flight (one sandbox each) and trial starts per second.
: "${MAX_CONCURRENCY:=900}"
: "${TRAJECTORIES_PER_SECOND:=3}"
: "${SKYCAP_SERVERS:=8}"
: "${LR:=2.0e-6}"
: "${EPOCHS:=2}"
: "${CKPT_INTERVAL:=5}"
: "${MAX_CKPTS:=40}"
: "${EVAL_INTERVAL:=-1}"
: "${EVAL_BEFORE_TRAIN:=false}"
: "${EVAL_SAMPLES:=5}"
: "${MAX_TURNS:=250}"
: "${AGENT_TIMEOUT:=3600}"
# Daytona stops (and deletes) a sandbox idle for this long, so a trainer that dies leaves none running.
: "${SANDBOX_AUTO_STOP_MINS:=30}"

RESUME_ARGS=(trainer.resume_mode=latest)
if [[ -n "${RESUME_PATH:-}" ]]; then
  RESUME_ARGS=(trainer.resume_mode=from_path trainer.resume_path="$RESUME_PATH")
fi

# Backstop per trial attempt: the agent's timeout + the sandbox build + the verifier.
export SKYCAP_TRIAL_TIMEOUT_SEC="${SKYCAP_TRIAL_TIMEOUT_SEC:-$((AGENT_TIMEOUT + 3000))}"
# Pause trial starts while the sandbox provider is failing (outage_guard.py), and re-run a verifier whose tests never ran.
export SKYCAP_OUTAGE_GUARD="${SKYCAP_OUTAGE_GUARD:-1}"
export SKYCAP_VERIFIER_RETRIES="${SKYCAP_VERIFIER_RETRIES:-3}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
# Terminal logs stay in the sandbox (agent.kwargs.record_terminal_session, agent.exclude_logs below): Harbor gzips the
# agent logs on the driver's event loop before the verifier, and one 680 MB pair stalled every trial for 2 minutes.
# trajectory.json keeps the commands and their output.
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NVTE_FUSED_ATTN=0
export SKYRL_WORKER_NCCL_TIMEOUT_IN_S="${SKYRL_WORKER_NCCL_TIMEOUT_IN_S:-3600}"
export SKYRL_RAY_PG_TIMEOUT_IN_S="${SKYRL_RAY_PG_TIMEOUT_IN_S:-1800}"
ulimit -n 524288 2>/dev/null || true

mkdir -p "$RUN_DIR/trials"
echo "==> $RUN_NAME: $(find -L "$TASKS_DIR" -mindepth 1 -maxdepth 1 -type d | wc -l) train tasks, batch $TRAIN_BATCH_SIZE x $GROUP_SIZE, staleness $MAX_STALENESS_STEPS, concurrency $MAX_CONCURRENCY, run dir $RUN_DIR"
$SKYRL_PYTHON -m examples.train_integrations.harbor_skycap.entrypoints.main_harbor_skycap_fully_async \
  data.train_data="['$TASKS_DIR']" \
  data.val_data="['$EVAL_TASKS_DIR']" \
  trainer.policy.model.path="$MODEL" \
  generator.inference_engine.served_model_name="$SERVED_MODEL_NAME" \
  trainer.project_name="$PROJECT" \
  trainer.run_name="$RUN_NAME" \
  trainer.logger="$LOGGER" \
  trainer.export_path="$RUN_DIR/exports" \
  trainer.ckpt_path="$RUN_DIR/ckpts" \
  trainer.log_path="$RUN_DIR/logs" \
  trainer.ckpt_interval="$CKPT_INTERVAL" \
  trainer.max_ckpts_to_keep="$MAX_CKPTS" \
  trainer.hf_save_interval=-1 \
  trainer.epochs="$EPOCHS" \
  trainer.eval_before_train="$EVAL_BEFORE_TRAIN" \
  trainer.eval_interval="$EVAL_INTERVAL" \
  generator.eval_n_samples_per_prompt="$EVAL_SAMPLES" \
  trainer.strategy=megatron \
  trainer.placement.colocate_all=false \
  trainer.placement.policy_num_nodes="$POLICY_NUM_NODES" \
  trainer.placement.policy_num_gpus_per_node="$POLICY_GPUS_PER_NODE" \
  trainer.policy.language_model_only=true \
  trainer.ref.language_model_only=true \
  trainer.policy.megatron_config.tensor_model_parallel_size="$MEGATRON_TP" \
  trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
  trainer.policy.megatron_config.context_parallel_size=1 \
  trainer.policy.megatron_config.expert_model_parallel_size=1 \
  trainer.policy.megatron_config.expert_tensor_parallel_size=1 \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_granularity=full \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_method=uniform \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_num_layers=1 \
  trainer.policy.megatron_config.empty_cuda_cache=true \
  trainer.fused_lm_head_logprob=true \
  trainer.balance_dp_tokens=true \
  trainer.use_sample_packing=true \
  trainer.max_tokens_per_microbatch="$MAX_TOKENS_PER_MICROBATCH" \
  trainer.recompute_free_token_layers="$RECOMPUTE_FREE_TOKEN_LAYERS" \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.train_batch_size="$TRAIN_BATCH_SIZE" \
  trainer.policy_mini_batch_size="$TRAIN_BATCH_SIZE" \
  trainer.fully_async.enabled=true \
  trainer.fully_async.max_staleness_steps="$MAX_STALENESS_STEPS" \
  trainer.fully_async.num_parallel_generation_workers="$NUM_PARALLEL_GENERATION_WORKERS" \
  trainer.fully_async.clear_kv_cache_on_weight_sync=false \
  trainer.fully_async.sample_full_batch=true \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.policy_loss_type=dppo \
  trainer.algorithm.dppo.delta_low=0.15 \
  trainer.algorithm.dppo.delta_high=0.15 \
  trainer.algorithm.loss_reduction=prompt_mean \
  trainer.algorithm.grpo_norm_by_std=false \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.eps_clip_low=0.5 \
  trainer.algorithm.eps_clip_high=4 \
  trainer.algorithm.zero_variance_filter=true \
  trainer.algorithm.zero_variance_filter_tol=1e-6 \
  trainer.algorithm.max_seq_len="$MAX_MODEL_LEN" \
  trainer.algorithm.temperature=1.0 \
  trainer.policy.optimizer_config.lr="$LR" \
  "trainer.policy.optimizer_config.adam_betas=[0.9,0.98]" \
  trainer.policy.optimizer_config.weight_decay=0.01 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  generator.n_samples_per_prompt="$GROUP_SIZE" \
  generator.apply_overlong_filtering=false \
  generator.step_wise_trajectories=true \
  generator.merge_stepwise_output=false \
  generator.batched=false \
  generator.use_cache_salt=true \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.async_engine=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.distributed_executor_backend="$EXECUTOR_BACKEND" \
  generator.inference_engine.num_engines="$NUM_ENGINES" \
  generator.inference_engine.tensor_parallel_size="$TP_SIZE" \
  generator.inference_engine.gpu_memory_utilization="$GPU_MEMORY_UTILIZATION" \
  generator.inference_engine.language_model_only=true \
  generator.inference_engine.engine_init_kwargs.gdn_prefill_backend=triton \
  generator.inference_engine.engine_init_kwargs.max_model_len="$MAX_MODEL_LEN" \
  generator.inference_engine.engine_init_kwargs.enable_log_requests=false \
  generator.inference_engine.router_init_kwargs.policy=sticky_least_loaded \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.sampling_params.top_k=-1 \
  generator.sampling_params.min_p=0.0 \
  generator.rate_limit.enabled=true \
  generator.rate_limit.trajectories_per_second="$TRAJECTORIES_PER_SECOND" \
  generator.rate_limit.max_concurrency="$MAX_CONCURRENCY" \
  skycap.num_servers="$SKYCAP_SERVERS" \
  skycap.train_paths=final \
  skycap.record_dir="$RUN_DIR/skycap" \
  skycap.ttl=14400 \
  skycap.tokenizer="$TOKENIZER" \
  skycap.max_tokens_per_turn="$MAX_TOKENS_PER_TURN" \
  skycap.train_on_timeouts=true \
  skycap.check_first_batch=false \
  skycap.exposure.type=none \
  harbor_trial_config.trials_dir="$RUN_DIR/trials" \
  harbor_trial_config.agent.name=null \
  harbor_trial_config.agent.import_path=skyrl.integration.harbor_skycap.terminus_think:TerminusThink \
  harbor_trial_config.agent.override_timeout_sec="$AGENT_TIMEOUT" \
  harbor_trial_config.agent.kwargs.max_turns="$MAX_TURNS" \
  harbor_trial_config.agent.kwargs.enable_summarize=false \
  harbor_trial_config.agent.kwargs.record_terminal_session=false \
  "harbor_trial_config.agent.exclude_logs=[terminus_2.pane]" \
  harbor_trial_config.agent.kwargs.model_info.max_input_tokens="$MAX_MODEL_LEN" \
  harbor_trial_config.agent.kwargs.model_info.max_output_tokens="$MAX_TOKENS_PER_TURN" \
  harbor_trial_config.agent.kwargs.llm_kwargs.timeout=3600 \
  harbor_trial_config.environment.type=daytona \
  harbor_trial_config.environment.kwargs.labels.owner="$LABELS_OWNER" \
  harbor_trial_config.environment.kwargs.labels.run="$RUN_NAME" \
  harbor_trial_config.environment.kwargs.auto_stop_interval_mins="$SANDBOX_AUTO_STOP_MINS" \
  harbor_trial_config.environment.kwargs.auto_delete_interval_mins=0 \
  harbor_trial_config.environment.override_cpus=null \
  harbor_trial_config.environment.override_memory_mb=null \
  harbor_trial_config.environment.override_storage_mb=null \
  "${RESUME_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$RUN_DIR/run.log"
