# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Research code for the paper *Test-Time Adaptation for LLM Agents via Environment Interaction* (GTTA). It holds:

- `gtta/`: the installable library (`pip install -e .`). `gtta.sa` is Syntactic Alignment, `gtta.dg` is Dynamics Grounding. This is where method changes belong.
- `BFCLv3/berkeley-function-call-leaderboard/`: a fork of gorilla's BFCL (package `bfcl`) that imports `gtta.dg`.
- `WebArena/`: a fork of NNetNav's exploration and evaluation code (BrowserGym + AgentLab) that imports `gtta.dg`.
- `legacy/vllm_0.7/model_runner.py`: the patched vLLM `worker/model_runner.py` that the benchmarks use for SA. `gtta.sa` is a port of its math.
- Tau-Bench is **not** in this repo.

## Commands

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"   # torch, transformers, pytest
.venv/bin/python -m pytest                       # all tests (CPU, offline, a few seconds)
.venv/bin/python -m pytest tests/test_sa_core.py::test_closed_form_gradient_matches_autograd   # one test
.venv/bin/python examples/dg_quickstart.py       # offline DG example
.venv/bin/python examples/sa_hf_quickstart.py    # offline SA example (tiny random GPT-2)
python -m gtta.dg --help                         # DG command line
```

There is no linter, formatter config or CI. The benchmark forks have no tests; checking them means running the benchmark scripts (needs GPUs, API keys or live WebArena sites).

## The two GTTA methods and their names in code

| Paper name | Names in code | Where |
|---|---|---|
| Syntactic Alignment (SA), parametric adaptation | `gtta.sa`; in legacy and benchmark code: `PA_*` env vars, `ptuning_params`, "pa" | `gtta/sa/`, `legacy/vllm_0.7/model_runner.py` |
| Dynamics Grounding (DG), non-parametric adaptation | `gtta.dg`; "env dynamics", "exploration" | `gtta/dg/`, BFCL handlers, WebArena agent |

### `gtta.sa`
- `core.py` is pure torch. `step(hidden, lm_head_weight, input_ids, state, cfg, mask)` updates one vector `delta` (size = hidden dim) with a next-token loss on the context. The gradient is closed-form through the LM head only, computed in chunks of positions. `apply` adds `delta` to the final hidden states.
- `SAConfig` defaults reproduce the legacy patch: Adam (betas 0.9/0.95, eps 1e-6), weight decay 1e-5, and `extra_position_norm=True`, which keeps the patch's second division of the gradient by the number of positions. `tests/test_sa_core.py::test_default_config_reproduces_released_update` pins this. The paper's Eq. 3 is `optimizer="sgd", extra_position_norm=False`.
- `hf.py`: `attach(model)` returns an `SAAdapter`. It hooks the input of `model.get_output_embeddings()`, both to capture the hidden states for the update and to add `delta` during generation. State is per adapter; `session()` and `reset()` set `delta` to zero.
- `masking.py`: optional loss masks. Off by default. With the proper mask, masked targets are dropped from both the loss and the gradient. (The legacy patch only removes them from the one-hot term.)

### `gtta.dg`
- One data type, `Rule(env, initial_state, action, effect, source)`. `Rule.from_dict` also reads the two older item formats: BFCL's `action_taken` and WebArena's `action`, both with `environmental_dynamics`. `to_legacy_dict(style)` writes them back, because the benchmark prompts describe those field names.
- Pipeline: `synthesize_goals` / `synthesize_personas` → `Recorder.observe` (per step) or `extract` (finished trajectory) → `consolidate` → `save` / `load` → `render`.
- Every LLM argument is a model name or a callable `messages -> str` (`llm.py`). Tests use a fake callable; nothing in the tests calls a network.
- Files: `.jsonl` holds canonical rules; `.json` holds `{env: [legacy items]}`, which is what the shipped WebArena files and `ENV_DYNAMICS_PATH` use. `load` reads both.
- Prompts are package data in `gtta/dg/prompts/`. `extract_trajectory`, `consolidate_bfcl`, `consolidate_webarena` and `goal_synthesis` are copies of the benchmark prompts; the originals remain in `BFCLv3/.../prompts/` and `WebArena/prompts/`.

### Legacy vLLM patch (`legacy/vllm_0.7/model_runner.py`)
- Runs the SA update on every prefill (`model_input.is_prompt`), with one process-wide `ptuning_params`. Serve one episode at a time (`--max-num-seqs 1`).
- Env vars: `PA_STEPS`, `PA_LR` and `tensor_parallel_size_my` are required (vLLM crashes on the first prefill without them). `TASK` names the flag-file directory. `MASK_TOKENS=true` turns on the user-turn mask.
- The tokenizer is hardcoded to `Qwen/Qwen2.5-14B-Instruct` and the mask to ChatML markers.
- Reset handshake: flag file `.tmp/{TASK}/pa_steps={PA_STEPS}_lr={PA_LR}.txt` relative to the vLLM process cwd. `"1"` means re-initialize at the next prefill.
- Install by copying it over vLLM's `worker/model_runner.py` (command in the benchmark READMEs). `WebArena/README.md` says vLLM 0.7.2; BFCL's `pyproject.toml` pins 0.7.3.

## BFCLv3

Work from `BFCLv3/berkeley-function-call-leaderboard/`. `--result-dir` and `--score-dir` are resolved relative to this directory.

```bash
pip install -e .                    # add .[oss_eval_vllm] for local models
cp .env.example .env                # API keys; VLLM_ENDPOINT/VLLM_PORT for existing servers
bfcl generate --model MODEL --test-category multi_turn_base --num-threads 10 --result-dir RESULT_DIR
bfcl generate --model MODEL --backend vllm --num-gpus 1 --test-category multi_turn_base ...   # local OSS model
bfcl generate --model MODEL --skip-server-setup ...                                           # reuse a running vLLM server
bfcl evaluate --model MODEL --result-dir RESULT_DIR
```

- **Run specific test cases:** list their IDs under the right category in `test_case_ids_to_generate.json` and pass `--run-ids`. With `--run-ids`, `--test-category` is **ignored**: only the listed IDs run.
- Install `gtta` first (`pip install -e .` at the repo root); `bfcl` imports it but does not list it as a dependency.
- Example scripts live in `example_scripts/`. `run_bfcl_api.sh` takes a `prompt|function` argument. `run_bfcl_local.sh` sets the SA env vars. Both contain `<YOUR ...>` placeholders you must fill in.
- GTTA hooks only exist on the **prompting** path, i.e. model names without the `-FC` suffix. The FC path (`inference_multi_turn_FC` etc.) gets no exploration loop, no env dynamics and no SA reset. In `run_bfcl_api.sh`, the `prompt` and `function` branches run identical commands: the model name alone picks the mode.
- GTTA env flags, read case-insensitively in `bfcl/model_handler/utils.py::system_prompt_pre_processing_chat_model`. Precedence is tutorial > exploration > dynamics:
  - `USE_TUTORIAL_PROMPT`
  - `USE_EXPLORATION_PROMPT`: selects `EXPLORATION_SYSTEM_PROMPT`. Multi-turn entries are routed to `inference_multi_turn_prompting_exploration`, dispatched from both `base_handler.py::inference` (API models) and `base_oss_handler.py::_multi_threaded_inference` (local models). Exploration goals are the `multi_turn_exploration` category, which maps to `data/multi_turn_exploration.json`. The exploration loop merges calls written on separate lines (`normalize_exploration_response`) and stops only on a reply that has `###STOP` and no calls; calls sent together with `###STOP` are executed and the model is queried again.
  - `USE_ENV_DYNAMICS_PROMPT` + `ENV_DYNAMICS_PATH`: loaded in `BaseHandler.__init__` with `gtta.dg.load` and rendered by `render_env_dynamics` in `base_handler.py` (`gtta.dg.render(style="bfcl")` per environment, blocks joined with no separator, byte-identical to the released prompt; pinned by `tests/test_bfcl_exploration.py`). The file is keyed by environment class name, i.e. the keys of each entry's `initial_config` such as `GorillaFileSystem` or `TwitterAPI`. The text goes into `ENV_DYNAMICS_SYSTEM_PROMPT`.
- `OpenRouterHandler` (`api_inference/openrouter.py`) serves OpenRouter model ids such as `qwen/qwen3-235b-a22b-2507`; needs `OPENROUTER_API_KEY`.
- `example_scripts/extract_dynamics.py` runs DG step 3 from the command line (`--filter-only` re-filters an existing `environment_dynamics.json`). `bfcl evaluate` needs results for the whole category and the handler's API key in the environment.
- GTTA prompt text lives in `bfcl/constants/{exploration_prompts,env_dynamics_prompt,tutorial_prompts}.py` and `prompts/*.txt`.
- Notebooks call `gtta.dg`: `notebooks/synthesize_exploration.ipynb` covers DG step 1 and writes `data/multi_turn_exploration.json`. `notebooks/extract_dynamics.ipynb` covers step 3.
- SA reset: in `inference_multi_turn_prompting` (`base_handler.py`), `BaseHandler._reset_parameters()` writes `"1"` to the flag file before the first step of **each turn** and `_toggle_reset_off()` writes `"0"` after it. The exploration and single-turn paths do no handshake.

## WebArena

`run_exploration.sh` and `run_webarena.sh` `cd` into `WebArena/` themselves. The Python entry points use cwd-relative paths (`src/...`, `seed_states_webarena/`, `./env_dynamics/`), so run anything else from `WebArena/`.

```bash
bash WebArena/run_exploration.sh   # DG step 1: persona-based exploration (vLLM provider, Qwen2.5-14B by default)
bash WebArena/run_webarena.sh      # task evaluation (OpenAI provider by default)
```

- Setup follows the BrowserGym WebArena README. Site URLs come from the `WA_SHOPPING`, `WA_SHOPPING_ADMIN`, `WA_REDDIT`, `WA_GITLAB`, `WA_WIKIPEDIA`, `WA_MAP` and `WA_HOMEPAGE` env vars, set at the top of each script. The `--webarena_url` flag of `run_agent.py` overrides them with the standard WebArena ports instead.
- Entry points: `src/run_exploration.py` runs exploration and `src/run_agent.py` runs evaluation. The agents are in `src/agent/agentlab_agent.py`: the exploration agent records dynamics through the `change_summarizer_env_dynamics` module, and `NNetNavBrowserGymAgent` is the task agent.
- Env flags. These are compared to the exact lowercase string `"true"`, unlike BFCL:
  - `ENV_DYNAMICS_EXPLORATION=true`: the exploration agent appends `{initial_state, action, environmental_dynamics}` at each step and saves them to `./env_dynamics/{website}/{task}.json`.
  - `USE_ENV_DYNAMICS=true` + `ENV_DYNAMICS_PATH`: `NNetNavBrowserGymAgent` builds an `EnvDynamicsInjector` (`src/agent/env_dynamics.py`). In `get_action` it renders the rules of every site visited so far in the episode (matched against the `WA_*` URLs; all rules if none matched yet) and passes them as `env_dynamics_str`. `prompt_constructor.py` appends that to the prompt intro and raises if it is empty. `tests/test_webarena_injector.py` covers the injector.
- Prompts are JSON files under `src/agent/prompts/jsons*/`. Edit them directly. `to_json.py` only regenerates `jsons_workarena/` from `raw_workarena/`.
- Precomputed dynamics live in `env_dynamics/env_dynamics_webarena_{gpt4.1,gpt4o_mini,qwen2.5_14b_inst}_v1/`. `all_env_dynamics_cleaned.json` is keyed by site (`shopping`, `shopping_admin`, `reddit`, `gitlab`, `map`).
- Notebooks call `gtta.dg`: `notebooks/dynamic_modelling.ipynb` filters dynamics (DG step 2). `notebooks/persona_synthesis.ipynb` synthesizes personas. `evaluation/eval_webarena_analysis.ipynb` shows results.

## Known gaps

- WebArena SA: `ResetCommunicator` POSTs to `http://localhost:$RESET_PORT/set_pa_reset_{on,off}`. No such server is in the repo and nothing calls these methods, so with the legacy patch the vector is re-initialized on every prefill.
- BFCL DG has been run end to end with API models (exploration, extraction, filtering, injection, scoring). The WebArena injector, the BFCL local-model path and the legacy patch attributes have only been import- and unit-tested.
- There is no vLLM integration of `gtta.sa` other than the legacy patch.
