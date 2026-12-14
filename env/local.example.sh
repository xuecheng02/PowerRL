# Copy to env/local.sh (git-ignored) and edit. Sourced by env/powerrl_env.sh.
export POWERRL_WORK=/path/to/scratch/powerrl           # scratch root: datasets/, models/, checkpoints/, powerrl/{logs,wandb,dumps}
export VERL_ENV=$HOME/.conda/envs/verl              # conda env built by env/setup_verl_env.sh (verl 0.9.0, vllm 0.27.1, torch 2.13 cu130)
# optional
# export RETRIEVER_PY=$VERL_ENV/bin/python           # python of the search-agent retrieval service (faiss-cpu, transformers)
# export MAZE_PY=$VERL_ENV/bin/python                # python of the maze testbed (torch, numpy)
# export RAY_IP_PREFIX=<10.0.>                      # IPv4 prefix of the node address Ray should bind, if the first address is not reachable
# export WANDB_API_KEY=...                           # or ~/.netrc; LOGGER='[console]' disables wandb
# export HF_TOKEN=...                                # faster downloads
# export PDB_REPO=$POWERRL_WORK/PDB                  # PDB evaluator checkout (env/setup_pdb_assets.sh)
