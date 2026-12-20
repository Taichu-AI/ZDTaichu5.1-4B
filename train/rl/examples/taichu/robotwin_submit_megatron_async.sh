#!/usr/bin/env bash
# Fully asynchronous Robot LLM-GAE + PPO | RoboTwin with PyRUA/RPent | Taichu 4B | Megatron | vLLM
# RoboTwin manifests and GPU-backed SAPIEN/cuRobo simulators.

set -euo pipefail
# Submit to an existing Ray cluster; no cluster lifecycle helpers are used.
case "${1:-}" in
    -h|--help)
        echo "Usage: RAY_JOB_ADDRESS=http://<head>:<dashboard-port> bash $0 [Hydra overrides...]"
        echo "RAY_CLUSTER_ADDRESS defaults to auto inside the submitted driver."
        echo "Optional: RAY_JOB_ID=<submission-id>; DRY_RUN_CONFIG=True prints the configuration without submitting."
        exit 0 ;;
esac
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
cd "${REPO_ROOT}"

######################## 常用配置：通常只需修改本区 ########################

# 1. 模型、运行名称与恢复
# 默认从 SFT 启动新训练；续训设置 RESUME_MODE=auto 和已有 RUN_NAME，或使用 RESUME_STEP。
MODEL_PATH=${MODEL_PATH:-/path/to/models/taichu5_1_sft}
OUTPUT_ROOT=${OUTPUT_ROOT:-"${REPO_ROOT}/outputs/robotwin"}
# RESUME_STEP 可指定原目录内的检查点，留空按 latest_checkpointed_iteration.txt 继续。
resume_step=${RESUME_STEP:-}
RUN_NAME=${RUN_NAME:-} # 留空自动生成；续训时指定已有运行目录名。
if [[ -z "$RUN_NAME" ]]; then
    RUN_NAME=robotwin_async_$(date +%Y%m%d_%H%M%S)
fi
resume_mode=${RESUME_MODE:-disable}
run_root="${OUTPUT_ROOT}/${RUN_NAME}"
resume_from_path=${RESUME_FROM_PATH:-}
if [[ -n "$resume_step" ]]; then
    resume_from_path="$run_root/checkpoints/global_step_$resume_step"
fi
if [[ -n "$resume_from_path" ]]; then
    resume_mode=resume_path
    resume_from_path=$(realpath -m "$resume_from_path")
fi
project_name=${PROJECT_NAME:-RoboTwin-Robot}
trainer_logger=${TRAINER_LOGGER:-'[console,swanlab]'}

# 2. 集群节点与 GPU 拓扑
# train/rollout 节点列表和节点数需与已有 Ray 集群匹配。
# N_GPUS_* 是每节点 GPU 数；ACTOR_TP / ROLLOUT_TP 是各自张量并行度。
TRAIN_NODE_ADDRS_JSON=${TRAIN_NODE_ADDRS_JSON:-'["192.0.2.10"]'}
ROLLOUT_NODE_ADDRS_JSON=${ROLLOUT_NODE_ADDRS_JSON:-'["192.0.2.11","192.0.2.12","192.0.2.13","192.0.2.14"]'}

TRAIN_NNODES=${TRAIN_NNODES:-1}
ROLLOUT_NNODES=${ROLLOUT_NNODES:-4}
N_GPUS_TRAINING=${N_GPUS_TRAINING:-8}
N_GPUS_ROLLOUT=${N_GPUS_ROLLOUT:-8}
actor_tp=${ACTOR_TP:-2}
rollout_tp=${ROLLOUT_TP:-1}

# 3. 训练规模与采样
# TRAIN_BATCH_SIZE / PPO_MINI_BATCH_SIZE 的单位均为起点组，每组生成 ROLLOUT_N 条轨迹。
# 默认整批一次提交 Actor，Megatron 按 token 动态分批。保持 PPO_MINI_BATCH_SIZE=TRAIN_BATCH_SIZE。
max_steps=${MAX_STEPS:-300}
train_batch_size=${TRAIN_BATCH_SIZE:-64}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-$train_batch_size}
rollout_n=${ROLLOUT_N:-4}
actor_lr=${ACTOR_LR:-1e-6}
entropy_coeff=${ENTROPY_COEFF:-0.0}
# 先过滤优势和版本，再从有训练信号的轮次中均匀无放回抽 8 轮；不足 8 轮全选。
random_requests=${RANDOM_REQUESTS:-8}
# 默认按原生终局结果过滤：失败屏蔽正优势，成功屏蔽负优势；明确错误仍屏蔽正优势。
outcome_adv_filter=${OUTCOME_ADV_FILTER:-True}
# 格式错误每轮扣 0.02，不封顶。成功第 31 轮起收请求费，与代码费合计上限 0.30；失败仅代码费上限 0.10。
request_cost_after=${REQUEST_COST_AFTER:-30}
request_cost=${REQUEST_COST:-0.01}
temperature=${TEMPERATURE:-1.0}
save_freq=${SAVE_FREQ:-5}
# Native successes replay only into an all-failed group with the same task/suite/seed.
SUCCESS_REPLAY_ENABLE=${SUCCESS_REPLAY_ENABLE:-True}
SUCCESS_REPLAY_MAX_USES=${SUCCESS_REPLAY_MAX_USES:-8} # 每条成功最多回放8次，新成功重新计数；0不限。
SUCCESS_REPLAY_DIR=${SUCCESS_REPLAY_DIR:-"${run_root}/success-replay"}
# 动态难度采样：按发起窗口分配简单/中等/困难恢复/困难探索/覆盖探索。
DIFFICULTY_ENABLE=${DIFFICULTY_ENABLE:-True}
DIFFICULTY_RATIOS=${DIFFICULTY_RATIOS:-'[0.0625,0.625,0.125,0.125,0.0625]'}
DIFFICULTY_HISTORY_DIRS=${DIFFICULTY_HISTORY_DIRS:-'[]'}
DIFFICULTY_PRIOR_STRENGTH=${DIFFICULTY_PRIOR_STRENGTH:-8}
DIFFICULTY_HISTORY_TASK_PRIOR=${DIFFICULTY_HISTORY_TASK_PRIOR:-True}

# 4. 仿真并发与执行预算
# SIM_ENVS 为总并发环境数，必须能被 AGENT_WORKERS 整除；默认每 rollout 节点 8 个 worker，每 worker 8 个环境。
# MAX_TURNS 同时限制模型请求轮数和 Python 执行次数，允许最后一轮工具执行完。
export SIM_ENVS=${SIM_ENVS:-$((ROLLOUT_NNODES * N_GPUS_ROLLOUT * 8))}
# Python 执行期间每 100ms 检查 worker + 子进程 RSS 总和；0 关闭软保护。
export PYTHON_MEMORY_LIMIT_GIB=${PYTHON_MEMORY_LIMIT_GIB:-32}
agent_workers=${AGENT_WORKERS:-$((ROLLOUT_NNODES * N_GPUS_ROLLOUT))}
ROBOTWIN_SIM_CPUS_PER_WORKER=${ROBOTWIN_SIM_CPUS_PER_WORKER:-20}
ROBOTWIN_SIM_MEMORY_GIB_PER_WORKER=${ROBOTWIN_SIM_MEMORY_GIB_PER_WORKER:-128}
export MAX_TURNS=${MAX_TURNS:-60}
export MAX_ENV_STEPS=${MAX_ENV_STEPS:-3000}
export EPISODE_BUDGET_S=${EPISODE_BUDGET_S:-3600}

# 5. 上下文与 vLLM 显存
# MAX_MODEL_LEN 至少覆盖 prompt + response；ROLLOUT_MAX_TOKENS 是单次生成上限。
# ROLLOUT_GPU_MEM_UTIL 包含 KV cache 预留，需给 GPU 仿真渲染留出显存。
max_prompt_length=${MAX_PROMPT_LENGTH:-10240}
max_response_length=${MAX_RESPONSE_LENGTH:-120832}
rollout_max_model_len=${MAX_MODEL_LEN:-$((max_prompt_length + max_response_length))}
rollout_max_tokens=${ROLLOUT_MAX_TOKENS:-8192}
# Eight RoboTwin simulators use about 52-60 GiB per GPU; reserve additional
# headroom for checkpoint receive/merge buffers during asynchronous updates.
rollout_gpu_mem_util=${ROLLOUT_GPU_MEM_UTIL:-0.4}
rollout_max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-$((rollout_max_model_len < 40960 ? rollout_max_model_len : 40960))}
rollout_max_num_seqs=${ROLLOUT_MAX_NUM_SEQS:-128}

# 6. 外部服务与训练 critic
# RoboTwin uses Python/environment primitives with no external VLA service.
export ROBOTWIN_PRIMITIVES=${ROBOTWIN_PRIMITIVES:-no-vla}
# Validation does not invoke DSH.
export DSH_CRITIC_ENABLE=${DSH_CRITIC_ENABLE:-True}
export DSH_ENDPOINT=${DSH_ENDPOINT:-http://critic.example.com:18009/v1} # Critic gateway; X-Session-ID affinity.
export DSH_ASYNC_POOL_CONCURRENCY=${DSH_ASYNC_POOL_CONCURRENCY:-64} # global pool, shared by all AgentLoop workers

# 7. 验证集与重试
# Sample held-out evaluation rows, balanced across tasks; infrastructure failures may retry.
test_freq=${TEST_FREQ:--1} # 与 LIBERO 一致，默认关闭周期验证；可通过 TEST_FREQ 开启。
val_before_train=${VAL_BEFORE_TRAIN:-False}
# Round-robin sampling selects two held-out seeds for each of the 50 tasks.
val_batch_size=${VAL_BATCH_SIZE:-100}
val_retries=${VAL_RETRIES:-3} # Retry only the failed case in a fresh simulator.
val_retry_delay_s=${VAL_RETRY_DELAY_S:-0}
val_continue_on_infra_error=${VAL_CONTINUE_ON_INFRA_ERROR:-True}

######################## 高级配置：通常无需修改 ########################

# 8. 本机依赖和数据路径
# /path/to/ 为占位路径，请按部署环境配置；支持同名环境变量覆盖。
# 请先下载 TaichuAI/ZDTaichu5.1-RUA-RL 并设置 DATA_ROOT 指向其 data/robotwin 目录；不在训练启动时生成或修改数据。
DATA_ROOT=${DATA_ROOT:-/path/to/ZDTaichu5.1-RUA-RL/data/robotwin}
TRAIN_FILE=${TRAIN_FILE:-"${DATA_ROOT}/train.parquet"}
VAL_FILE=${VAL_FILE:-"${DATA_ROOT}/validation.parquet"}
VERL_ENV_PREFIX=${VERL_ENV_PREFIX:-/path/to/envs/verl}
MBRIDGE_EXTERNAL_LIB=${MBRIDGE_EXTERNAL_LIB:-verl.models.mcore.zdtaichu5_1}
PYRUA_ROOT=${PYRUA_ROOT:-/path/to/PyRUA-Lean}
CUPY_PACKAGE_ROOT=${CUPY_PACKAGE_ROOT:-/path/to/envs/cupy/lib/python3.12/site-packages}
export ROBOTWIN_SIM_PYTHON=${ROBOTWIN_SIM_PYTHON:-/path/to/envs/robotwin/bin/python}
export ROBOTWIN_ASSETS_PATH=${ROBOTWIN_ASSETS_PATH:-/path/to/assets/robotwin}
export RPENT_ROOT=${RPENT_ROOT:-/path/to/RPent}
RAY_RUNTIME_ENV=${RAY_RUNTIME_ENV:-"${REPO_ROOT}/examples/taichu/runtime_env_async.yaml"}
RAY_BIN=${RAY_BIN:-"${VERL_ENV_PREFIX}/bin/ray"}
PYTHON_BIN=${PYTHON_BIN:-"${VERL_ENV_PREFIX}/bin/python"}
export DSH_BIN=${DSH_BIN:-/path/to/bin/dsh}
export DSH_NODE_BIN_DIR=${DSH_NODE_BIN_DIR:-/path/to/node/bin}
export DSH_CREDENTIAL_FILE=${DSH_CREDENTIAL_FILE:-$HOME/.dsh/.credentials.yaml}

# 9. 已有 Ray 集群连接（Dashboard HTTP(S) 地址，不是 GCS 端口）
RAY_JOB_ADDRESS=${RAY_JOB_ADDRESS:-}
# Ray Jobs driver 在集群内运行，auto 使它连接已有集群。
RAY_CLUSTER_ADDRESS=${RAY_CLUSTER_ADDRESS:-auto}

# 10. 仿真池、超时及观察协议
# ROBOTWIN_SIM_NODES follows rollout GPU nodes when empty.
ROBOTWIN_SIM_NODES=${ROBOTWIN_SIM_NODES:-}
export SIM_CPU_THREADS=${SIM_CPU_THREADS:-1}
export ROBOTWIN_SIM_GPUS=${ROBOTWIN_SIM_GPUS:-$(seq -s, 0 "$((N_GPUS_ROLLOUT - 1))")}
export ROBOTWIN_INIT_PER_GPU=${ROBOTWIN_INIT_PER_GPU:-1}
export ROBOTWIN_RECORD_ACTION_VIDEO=${ROBOTWIN_RECORD_ACTION_VIDEO:-False}
export ROBOTWIN_RESET_TIMEOUT_S=${ROBOTWIN_RESET_TIMEOUT_S:-600}
export ROBOTWIN_PLANNER_CACHE=${ROBOTWIN_PLANNER_CACHE:-1}
export ROBOTWIN_RT_SPP=${ROBOTWIN_RT_SPP:-8}
export ROBOTWIN_RT_DEPTH=${ROBOTWIN_RT_DEPTH:-4}
export SIM_POOL_MAX_IDLE=${SIM_POOL_MAX_IDLE:-$((SIM_ENVS / agent_workers))} # retain warm slots on each pinned GPU
export SIM_STARTUP_TIMEOUT_S=${SIM_STARTUP_TIMEOUT_S:-720}
export SIM_CALL_TIMEOUT_S=${SIM_CALL_TIMEOUT_S:-300}
export SIM_RPC_RETRIES=${SIM_RPC_RETRIES:-1}
sim_group_retries=${SIM_GROUP_RETRIES:-1}
export SIM_POOL_REUSE=${SIM_POOL_REUSE:-True}
export SIM_POOL_MAX_EPISODES=${SIM_POOL_MAX_EPISODES:-32}
export ROBOTWIN_IMAGES=${ROBOTWIN_IMAGES:-on-demand}
export ROBOTWIN_FEEDBACK=${ROBOTWIN_FEEDBACK:-rich}
max_tool_response_length=${MAX_TOOL_RESPONSE_LENGTH:-2048}
tool_format=${TOOL_FORMAT:-qwen3_coder}

# 11. DSH 协议与单请求限制
export DSH_TIMEOUT=${DSH_TIMEOUT:-1800}
export DSH_REQUEST_TIMEOUT=${DSH_REQUEST_TIMEOUT:-300}
export DSH_MAX_CONCURRENT=${DSH_MAX_CONCURRENT:-4} # 每个 AgentLoop worker 的同步评分回退上限；验证不调用 DSH
DSH_EARLY_SCORING=${DSH_EARLY_SCORING:-True} # submit each finished episode before the group barrier
export DSH_MAX_READS=${DSH_MAX_READS:-200}
export DSH_REASONING_EFFORT=${DSH_REASONING_EFFORT:-off}

# 12. 异步训练、并行及算法适配
actor_pp=${ACTOR_PP:-1}
actor_cp=${ACTOR_CP:-1}
max_images=${MAX_IMAGES:-128}
use_fused_kernels=${USE_FUSED_KERNELS:-True}
rollout_enforce_eager=${ROLLOUT_ENFORCE_EAGER:-False}
val_n=1 # 每条验证样本只生成一条轨迹；采样参数由下方 val_kwargs 配置。
total_epochs=${TOTAL_EPOCHS:-1}
total_rollout_steps=${TOTAL_ROLLOUT_STEPS:-null}
staleness_threshold=${STALENESS_THRESHOLD:-4.0}
max_concurrent_samples=${MAX_CONCURRENT_SAMPLES:-$SIM_ENVS}
trigger_parameter_sync_step=${TRIGGER_PARAMETER_SYNC_STEP:-1}
partial_rollout=${PARTIAL_ROLLOUT:-True}
checkpoint_engine_backend=${CHECKPOINT_ENGINE_BACKEND:-nccl}
checkpoint_engine_bucket_mb=${CHECKPOINT_ENGINE_BUCKET_MB:-512}
DRY_RUN_CONFIG=${DRY_RUN_CONFIG:-False}

######################## 运行初始化：以下保持默认 ########################
export CONDA_PREFIX="$VERL_ENV_PREFIX"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$CONDA_PREFIX/bin:$PATH"
export NCCL_LIB="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/nccl/lib"
export CUDNN_LIB="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="$NCCL_LIB:$CUDNN_LIB:$CUDA_HOME/lib64:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="${VERL_ENV_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
export VLLM_USE_V1=${VLLM_USE_V1:-1}
# Keep JIT shared libraries node-local; multi-node builds must not race on GPFS.
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-/tmp/verl2-flashinfer-${UID}}
case "${DSH_CRITIC_ENABLE,,}" in
    true|1|yes|on) export DSH_CRITIC_ENABLE=True ;;
    false|0|no|off) export DSH_CRITIC_ENABLE=False ;;
esac


EPISODE_OUTPUT=${EPISODE_OUTPUT:-"${run_root}/episodes"}
SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-"${run_root}/swanlab"}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-"${REPO_ROOT}/tensorboard_log/${project_name}/${RUN_NAME}"}

# The rollouter unpickles the Taichu processor before loading any model code.
export HF_MODULES_CACHE=${HF_MODULES_CACHE:-"${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/modules"}
export PYTHONPATH="${PYRUA_ROOT}/src:${REPO_ROOT}:${HF_MODULES_CACHE}${PYTHONPATH:+:${PYTHONPATH}}"

# Keep the submission endpoint off HTTP proxies.
if [[ -n "$RAY_JOB_ADDRESS" ]]; then
    ray_job_host=$("$PYTHON_BIN" "$SCRIPT_DIR/launch_config.py" ray-host "$RAY_JOB_ADDRESS")
    export NO_PROXY="${NO_PROXY:-}${NO_PROXY:+,}localhost,127.0.0.1,$ray_job_host"
    export no_proxy="${no_proxy:-}${no_proxy:+,}localhost,127.0.0.1,$ray_job_host"
fi
if (( rollout_max_tokens > max_response_length )); then
    rollout_max_tokens=${max_response_length}
fi
require_batches=1

########################### data and simulator config ###########################
export EPISODE_OUTPUT
export AGENT_WORKERS="${agent_workers}"
mkdir -p "$run_root"
if [[ "$checkpoint_engine_backend" == nccl ]] &&
   ! "$PYTHON_BIN" "$SCRIPT_DIR/launch_config.py" has-cupy; then
    # Reuse just CuPy on the shared filesystem so Ray and torch stay in verl2.
    cupy_path=$(mktemp -d "$run_root/cupy.XXXXXXXX")
    for module in cupy cupy_backends cupyx; do
        ln -s "$CUPY_PACKAGE_ROOT/$module" "$cupy_path/$module"
    done
    export PYTHONPATH="$cupy_path:$PYTHONPATH"
fi
export AGENT_CONFIG="$run_root/agent_loop.yaml"
# Producer cycles starts indefinitely; the trainer stops after MAX_STEPS consumed rounds.
optimizer_steps=$max_steps
actor_lr_decay_steps=$max_steps
"$PYTHON_BIN" "$SCRIPT_DIR/launch_config.py" robotwin "$RAY_RUNTIME_ENV" "$run_root/runtime_env.yaml"
RAY_RUNTIME_ENV="$run_root/runtime_env.yaml"

########################### parameter arrays ###########################
ALGORITHM=(
    algorithm.adv_estimator=robot_llm_gae
    +algorithm.robot_value_critic_enable="$DSH_CRITIC_ENABLE"
    algorithm.gamma=1.0
    algorithm.lam=0.9
    +algorithm.robot_max_training_requests="$random_requests"
    +algorithm.robot_outcome_adv_filter="$outcome_adv_filter"
    +algorithm.robot_request_cost_after="$request_cost_after"
    +algorithm.robot_request_cost="$request_cost"
    +algorithm.robot_max_staleness="$staleness_threshold"
    +async_training.success_replay_enable="$SUCCESS_REPLAY_ENABLE"
    +async_training.success_replay_max_uses="$SUCCESS_REPLAY_MAX_USES"
    +async_training.success_replay_dir="$SUCCESS_REPLAY_DIR"
    +async_training.difficulty.enable="$DIFFICULTY_ENABLE"
    +async_training.difficulty.window_groups="$train_batch_size"
    +async_training.difficulty.ratios="$DIFFICULTY_RATIOS"
    +async_training.difficulty.history_dirs="$DIFFICULTY_HISTORY_DIRS"
    +async_training.difficulty.prior_strength="$DIFFICULTY_PRIOR_STRENGTH"
    +async_training.difficulty.history_task_prior="$DIFFICULTY_HISTORY_TASK_PRIOR"
    +async_training.difficulty.low=0.2
    +async_training.difficulty.high=0.8
    algorithm.rollout_correction.bypass_mode=False
    algorithm.use_kl_in_reward=False
)

REWARD=(
    reward.reward_model.enable=False
)

DATA=(
    data.train_files="$TRAIN_FILE"
    data.val_files="$VAL_FILE"
    data.prompt_key=prompt
    data.trust_remote_code=True
    +data.apply_chat_template_kwargs.enable_thinking=True
    data.train_batch_size=0
    data.gen_batch_size=1
    data.max_prompt_length="${max_prompt_length}"
    data.max_response_length="${max_response_length}"
    data.filter_overlong_prompts=False
    data.truncation=error
    data.dataloader_num_workers=0
    data.seed=17
    data.val_batch_size="${val_batch_size}"
)

MODEL=(
    actor_rollout_ref.model.path="$MODEL_PATH"
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.external_lib="$MBRIDGE_EXTERNAL_LIB"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.use_fused_kernels="${use_fused_kernels}"
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr="${actor_lr}"
    actor_rollout_ref.actor.data_loader_seed=17
    actor_rollout_ref.actor.megatron.seed=17
    actor_rollout_ref.actor.optim.total_training_steps="${optimizer_steps}"
    actor_rollout_ref.actor.optim.lr_decay_steps="${actor_lr_decay_steps}"
    actor_rollout_ref.actor.ppo_mini_batch_size="${ppo_mini_batch_size}"
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.use_rollout_log_probs=True
    actor_rollout_ref.actor.calculate_entropy=False
    actor_rollout_ref.actor.entropy_coeff="$entropy_coeff"
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${rollout_max_model_len}"
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.kl_loss_coef=0.0
    actor_rollout_ref.actor.policy_loss.loss_mode=vanilla
    actor_rollout_ref.actor.optim.betas=[0.9,0.99]
    ++actor_rollout_ref.actor.optim.override_optimizer_config.adam_beta1=0.9
    ++actor_rollout_ref.actor.optim.override_optimizer_config.adam_beta2=0.99
    actor_rollout_ref.actor.optim.weight_decay=0.0
    actor_rollout_ref.actor.optim.lr_decay_style=constant
    actor_rollout_ref.actor.optim.lr_warmup_steps=0
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size="${actor_tp}"
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size="${actor_pp}"
    actor_rollout_ref.actor.megatron.context_parallel_size="${actor_cp}"
    actor_rollout_ref.actor.megatron.param_offload=False
    actor_rollout_ref.actor.megatron.optimizer_offload=False
    actor_rollout_ref.actor.megatron.grad_offload=False
    actor_rollout_ref.actor.megatron.use_mbridge=True
    actor_rollout_ref.actor.megatron.vanilla_mbridge=False
    ++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
    ++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
    ++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
)

ROLLOUT=(
    actor_rollout_ref.hybrid_engine=False
    actor_rollout_ref.rollout.checkpoint_engine.backend="${checkpoint_engine_backend}"
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="${checkpoint_engine_bucket_mb}"
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size="${rollout_tp}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${rollout_gpu_mem_util}"
    actor_rollout_ref.rollout.n="${rollout_n}"
    actor_rollout_ref.rollout.load_format=dummy
    actor_rollout_ref.rollout.enforce_eager="${rollout_enforce_eager}"
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    +actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs=0
    # Avoid processor IPC cache desynchronization during asynchronous weight updates.
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
    actor_rollout_ref.rollout.logprobs_mode=raw_logprobs
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens="${rollout_max_num_batched_tokens}"
    actor_rollout_ref.rollout.max_model_len="${rollout_max_model_len}"
    actor_rollout_ref.rollout.max_num_seqs="${rollout_max_num_seqs}"
    actor_rollout_ref.rollout.prompt_length="${max_prompt_length}"
    actor_rollout_ref.rollout.response_length="${max_response_length}"
    actor_rollout_ref.rollout.train_max_tokens="${rollout_max_tokens}"
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${rollout_max_model_len}"
    actor_rollout_ref.rollout.temperature="${temperature}"
    actor_rollout_ref.rollout.seed=17
    actor_rollout_ref.rollout.val_kwargs.n="${val_n}"
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.max_tokens="${rollout_max_tokens}"
    +actor_rollout_ref.rollout.limit_images="${max_images}"
    actor_rollout_ref.rollout.agent.num_workers="${agent_workers}"
    actor_rollout_ref.rollout.agent.default_agent_loop=robotwin
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$AGENT_CONFIG"
    +actor_rollout_ref.rollout.agent.agent_loop_manager_class=examples.taichu.robotwin.async_rollout.RobotwinAsyncAgentLoopManager
    actor_rollout_ref.rollout.multi_turn.enable=True
    actor_rollout_ref.rollout.multi_turn.format="${tool_format}"
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=0
    actor_rollout_ref.rollout.multi_turn.max_user_turns=0
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length="${max_tool_response_length}"
)

TRAINER=(
    trainer.balance_batch=True
    trainer.logger="${trainer_logger}"
    trainer.project_name="${project_name}"
    trainer.experiment_name="$RUN_NAME"
    trainer.n_gpus_per_node="$N_GPUS_TRAINING"
    trainer.nnodes="$TRAIN_NNODES"
    +trainer.node_addresses="$TRAIN_NODE_ADDRS_JSON"
    trainer.total_epochs="${total_epochs}"
    trainer.total_training_steps="${max_steps}"
    trainer.save_freq="${save_freq}"
    +trainer.save_first_checkpoint=False
    trainer.test_freq="${test_freq}"
    trainer.resume_mode="${resume_mode}"
    trainer.val_before_train="${val_before_train}"
    trainer.log_val_generations=0 # Upload metrics only; do not send validation samples to SwanLab.
    trainer.default_local_dir="${run_root}/checkpoints"
    trainer.validation_data_dir="${run_root}/validation"
)

async_rollout_postprocess=False
rollout_group_postprocess=null
if [[ "$DSH_CRITIC_ENABLE" == True ]]; then
    async_rollout_postprocess=True
    rollout_group_postprocess=examples.taichu.libero.robot_critic.finalize_group_async
fi

ASYNC=(
    +actor_rollout_ref.rollout.node_addresses="$ROLLOUT_NODE_ADDRS_JSON"
    rollout.nnodes="$ROLLOUT_NNODES"
    rollout.n_gpus_per_node="$N_GPUS_ROLLOUT"
    rollout.total_rollout_steps="$total_rollout_steps"
    async_training.staleness_threshold="$staleness_threshold"
    +async_training.max_concurrent_samples="$max_concurrent_samples"
    async_training.trigger_parameter_sync_step="$trigger_parameter_sync_step"
    async_training.require_batches="$require_batches"
    async_training.partial_rollout="$partial_rollout"
    async_training.use_trainer_do_validate=False
    +async_training.validation_retries="$val_retries"
    +async_training.validation_per_sample_retry=True
    +async_training.validation_retry_parallelism="${VAL_RETRY_PARALLELISM:-2}"
    +async_training.validation_retry_delay_s="$val_retry_delay_s"
    +async_training.validation_continue_on_infra_error="$val_continue_on_infra_error"
    +async_training.sim_group_retries="$sim_group_retries"
    +async_training.async_rollout_postprocess="$async_rollout_postprocess"
    +async_training.robot_early_value_scoring="$DSH_EARLY_SCORING"
    +async_training.robot_value_pool_concurrency="$DSH_ASYNC_POOL_CONCURRENCY"
    +async_training.rollout_group_postprocess="$rollout_group_postprocess"
)

EXTRA=(
    model_engine=megatron
    +ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="$PYTHONPATH"
    +ray_kwargs.ray_init.runtime_env.env_vars.SWANLAB_LOG_DIR="$SWANLAB_LOG_DIR"
    +ray_kwargs.ray_init.runtime_env.env_vars.TENSORBOARD_DIR="$TENSORBOARD_DIR"
    +ray_kwargs.ray_init.runtime_env.env_vars.HF_MODULES_CACHE="$HF_MODULES_CACHE"
    +ray_kwargs.ray_init.runtime_env.env_vars.PYRUALEAN_VERL_OUTPUT="$EPISODE_OUTPUT"
    "+ray_kwargs.ray_init.runtime_env.env_vars.ROBOTWIN_SIM_NODES='${ROBOTWIN_SIM_NODES}'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.ROBOTWIN_SIM_CPUS_PER_WORKER='${ROBOTWIN_SIM_CPUS_PER_WORKER}'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.ROBOTWIN_SIM_MEMORY_GIB_PER_WORKER='${ROBOTWIN_SIM_MEMORY_GIB_PER_WORKER}'"
)
if [[ -v NCCL_DEBUG_SUBSYS ]]; then
    EXTRA+=("+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG_SUBSYS='${NCCL_DEBUG_SUBSYS}'")
fi
if [[ -n "$RAY_CLUSTER_ADDRESS" ]]; then
    EXTRA+=("+ray_kwargs.ray_init.address=$RAY_CLUSTER_ADDRESS")
fi

########################### launch ###########################
if [[ -n "$resume_from_path" ]]; then
    EXTRA+=("trainer.resume_from_path=$resume_from_path")
fi

launch_args=(
    "${ALGORITHM[@]}"
    "${REWARD[@]}"
    "${DATA[@]}"
    "${MODEL[@]}"
    "${ACTOR[@]}"
    "${ROLLOUT[@]}"
    "${TRAINER[@]}"
    "${ASYNC[@]}"
    "${EXTRA[@]}"
    "$@"
)

echo "DSH critic enabled=${DSH_CRITIC_ENABLE}; disabled mode uses V(s)=0 and skips DSH evidence/scoring."
echo "Per-trajectory sampling: filter advantage/version credit first, then uniform without replacement, max_requests=$random_requests"
echo "Reward: outcome_adv_filter=$outcome_adv_filter; request cost=$request_cost after $request_cost_after requests; uncapped format cost=0.02, success request+code cap=0.30, failure code cap=0.10, no failure request cost."
echo "Latest native-success replay enabled=${SUCCESS_REPLAY_ENABLE}; max uses=${SUCCESS_REPLAY_MAX_USES}; index=${SUCCESS_REPLAY_DIR}/latest-index.json"
echo "Difficulty sampling: enabled=${DIFFICULTY_ENABLE}; ratios=${DIFFICULTY_RATIOS}; dispatch window=${train_batch_size} groups; history=${DIFFICULTY_HISTORY_DIRS}; initial rates=${run_root}/difficulty-initial-rates.json"
echo "Python RSS watchdog: ${PYTHON_MEMORY_LIMIT_GIB} GiB per worker process tree, every 100ms (0 disables); over-limit cells terminate the episode."
echo "Robot: MAX_STEPS=${max_steps}, GAE lambda=0.9, official PPO vanilla loss, sampler top-k=0, entropy=${entropy_coeff}, reference and KL disabled; max_tokens=${rollout_max_tokens}, max_turns=${MAX_TURNS}; partial rollout enabled."
echo "RoboTwin: ${train_batch_size} prompts × ${rollout_n} rollouts, ${SIM_ENVS} simultaneous simulators across ${agent_workers} workers."
echo "Actor: ${ppo_mini_batch_size} groups per RPC, one RPC per update, dynamic token batching enabled."
echo "Simulator resources per worker: ${ROBOTWIN_SIM_CPUS_PER_WORKER} CPUs, ${ROBOTWIN_SIM_MEMORY_GIB_PER_WORKER} GiB, $((SIM_ENVS / agent_workers)) simulator slots."
echo "RoboTwin: GPU-backed SAPIEN/cuRobo; physical GPU IDs=${ROBOTWIN_SIM_GPUS}; primitives=${ROBOTWIN_PRIMITIVES}."
echo "Data: train=${TRAIN_FILE}; validation=${VAL_FILE}."
echo "Budgets: model requests/Python executions=${MAX_TURNS}; env steps=${MAX_ENV_STEPS}; wall=${EPISODE_BUDGET_S}s."
echo "Validation: before_train=${val_before_train}, test_freq=${test_freq}; vLLM multimodal processor cache disabled."
echo "DSH: enabled=${DSH_CRITIC_ENABLE}; early scoring=${DSH_EARLY_SCORING}; global concurrency=${DSH_ASYNC_POOL_CONCURRENCY}."
echo "GPU allocation: trainer ${TRAIN_NNODES} × ${N_GPUS_TRAINING}, rollout ${ROLLOUT_NNODES} × ${N_GPUS_ROLLOUT}."
if [[ "${DRY_RUN_CONFIG,,}" == true ]]; then
    exec "${PYTHON_BIN}" -m verl.experimental.fully_async_policy.fully_async_main --config-path=config --config-name=fully_async_ppo_megatron_trainer.yaml --cfg job "${launch_args[@]}"
fi

echo "${project_name} async training; Ray=${RAY_JOB_ADDRESS}"
echo "Episode output on worker nodes: ${EPISODE_OUTPUT}"
ray_submit_args=(job submit "--address=$RAY_JOB_ADDRESS" "--runtime-env=$RAY_RUNTIME_ENV")
if [[ -n "${RAY_JOB_ID:-}" ]]; then
    ray_submit_args+=("--submission-id=$RAY_JOB_ID")
fi
exec "$RAY_BIN" "${ray_submit_args[@]}" -- \
    "${PYTHON_BIN}" -m verl.experimental.fully_async_policy.fully_async_main --config-path=config --config-name=fully_async_ppo_megatron_trainer.yaml "${launch_args[@]}"
