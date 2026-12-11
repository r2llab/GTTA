## WebArena

### Environment Setup
1. Install `gtta` from the repository root: `pip install -e ".[openai]"`.
2. Follow the environment setup [guide](https://github.com/ServiceNow/BrowserGym/blob/main/browsergym/webarena/README.md) for WebArena, then `pip install -r WebArena/requirements.txt`. We adopt [NNetnav](https://github.com/MurtyShikhar/NNetnav)'s codebase for WebArena exploration.
3. Fill in the `<YOUR ...>` placeholders at the top of `run_exploration.sh` and `run_webarena.sh`.

The scripts change into the `WebArena/` directory themselves; all paths in them are relative to it.

### Syntactic Alignment (SA)

**Prerequisites:**
- Install `vllm==0.7.2`

**Setup:**
1. From the repository root, replace the `model_runner.py` file in vllm's worker directory with our modified version:
```bash
cp legacy/vllm_0.7/model_runner.py "$(python -c 'import vllm, os; print(os.path.join(os.path.dirname(vllm.__file__), "worker"))' | tail -n 1)"
```
2. Start the vLLM server with `PA_STEPS`, `PA_LR`, `TASK` and `tensor_parallel_size_my` set, and `--max-num-seqs 1`.

Note: this repository does not include the service that resets the adaptation vector between WebArena episodes (the agent expects it at `http://localhost:$RESET_PORT`, see `ResetCommunicator` in `src/agent/agentlab_agent.py`). Without it the vector is re-initialized on every prompt. To use SA outside vLLM, see `gtta.sa` in the [main README](../README.md).

#### Step 1: WebArena Task Evaluation
```bash
bash WebArena/run_webarena.sh
```

### Dynamics Grounding (DG)

#### Step 1: Persona-based Exploration and Environment Dynamics Extraction
```bash
bash WebArena/run_exploration.sh
```
With `ENV_DYNAMICS_EXPLORATION=true` (set in the script), the dynamics of each exploration episode are written to `WebArena/env_dynamics/<site>/<task>.json`.

#### Step 2: Environment Dynamics Filtering
Use the [jupyter notebook](notebooks/dynamic_modelling.ipynb) to filter the environment dynamics. It writes `env_dynamics/all_env_dynamics_cleaned.json`, keyed by site.

Filtered dynamics from our runs are included: `env_dynamics/env_dynamics_webarena_{gpt4.1,gpt4o_mini,qwen2.5_14b_inst}_v1/all_env_dynamics_cleaned.json`.

#### Step 3: WebArena Task Evaluation
Set `ENV_DYNAMICS_PATH` in `run_webarena.sh` to the filtered file (path relative to `WebArena/`, or absolute), then:
```bash
bash WebArena/run_webarena.sh
```
With `USE_ENV_DYNAMICS=true` (set in the script), the task agent adds the rules of every site it has visited in the episode to its prompt (`src/agent/env_dynamics.py`). Sites are recognised from the `WA_*` URLs.

### Display Results
Use the [jupyter notebook](evaluation/eval_webarena_analysis.ipynb) to display the final evaluation results.
