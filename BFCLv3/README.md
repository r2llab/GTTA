## BFCLv3

### Environment Setup
1. Install `gtta` from the repository root: `pip install -e ".[openai]"`.
2. Follow the environment setup [guide](berkeley-function-call-leaderboard/README.md) for BFCLv3 (`pip install -e .` inside `berkeley-function-call-leaderboard/`).

All `bfcl` commands below are run from `berkeley-function-call-leaderboard/`. Export your API key in the shell first (`export OPENAI_API_KEY=...`): `bfcl generate` does not read the `.env` file. GTTA is applied in prompting mode only, i.e. for model names without the `-FC` suffix.

Models on [OpenRouter](https://openrouter.ai) run through `OpenRouterHandler` (needs `OPENROUTER_API_KEY`). `qwen/qwen3-235b-a22b-2507` is registered; to add another, copy its entry in `bfcl/constants/model_config.py` and use the OpenRouter model id as the name.

### Syntactic Alignment (SA)

**Setup:**
1. Install `vllm` 0.7.x (`pip install -e ".[oss_eval_vllm]"`).
2. From the repository root, replace the `model_runner.py` file in vllm's worker directory with our modified version:
```bash
cp legacy/vllm_0.7/model_runner.py "$(python -c 'import vllm, os; print(os.path.join(os.path.dirname(vllm.__file__), "worker"))' | tail -n 1)"
```
3. Run [run_bfcl_local.sh](berkeley-function-call-leaderboard/example_scripts/run_bfcl_local.sh). It sets the required variables: `PA_STEPS`, `PA_LR`, `TASK` and `tensor_parallel_size_my`. Set `MASK_TOKENS=true` to leave user turns out of the SA loss (default: all context tokens).

The adaptation vector is reset when a new user query arrives. The reset is signalled through the flag file `.tmp/$TASK/pa_steps=..._lr=....txt`, so the vLLM server and `bfcl` must run from the same directory.

To use SA outside vLLM, see `gtta.sa` in the [main README](../README.md).

### Dynamics Grounding (DG)

#### Step 1: Exploration Goals Synthesis
Use the [jupyter notebook](berkeley-function-call-leaderboard/notebooks/synthesize_exploration.ipynb) to synthesize the exploration goals. It writes `data/multi_turn_exploration.json`, replacing the goals shipped in this repository.

#### Step 2: Exploration Goals Execution
Run `bfcl generate --test-category multi_turn_exploration` with the `USE_EXPLORATION_PROMPT=True` flag (see [example script](berkeley-function-call-leaderboard/example_scripts/run_bfcl_api.sh)).

#### Step 3: Environment Dynamics Extraction and Filtering
Use the [jupyter notebook](berkeley-function-call-leaderboard/notebooks/extract_dynamics.ipynb) to extract and filter the environment dynamics. The same steps are available as a script:
```bash
python example_scripts/extract_dynamics.py --results RESULT_DIR/MODEL_NAME --out-dir DYNAMICS_DIR --extract-model gpt-4o --filter-model o3
```
The paper filters with `o3`, which OpenAI has since retired; pass any current reasoning model as `--filter-model`. To filter again without repeating the extraction, add `--filter-only`.
 It writes `environment_dynamics_cleaned.json`, keyed by environment class name (`GorillaFileSystem`, `TwitterAPI`, ...).

#### Step 4: BFCLv3 Task Evaluation
Execute tasks with the environment dynamics by turning `USE_ENV_DYNAMICS_PROMPT=True` flag and setting `ENV_DYNAMICS_PATH` to the path of the environment dynamics (`.json` or `.jsonl` written by `gtta.dg.save`). An example script is provided in [run_bfcl_api.sh](berkeley-function-call-leaderboard/example_scripts/run_bfcl_api.sh).

#### Step 5: Evaluation
Use the official BFCLv3 evaluation script to evaluate the results. It needs results for the whole test category (it stops if only some test IDs were generated with `--run-ids`). An example is as follows:
```bash
bfcl evaluate --model MODEL_NAME --result-dir RESULT_DIR
```
