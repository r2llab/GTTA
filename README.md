## Test-Time Adaptation for LLM Agents via Environment Interaction
This is the codebase of the paper [Test-Time Adaptation for LLM Agents via Environment Interaction](https://arxiv.org/abs/2511.04847). We propose the adaptation framework Grounded Test-Time Adaptation (GTTA).

| Syntactic Alignment (SA) | Dynamics Grounding (DG) |
|:-------------------------------:|:-----------------------------------:|
| <img src="assets/pa.png" width="400"/> | <img src="assets/npa.png" width="400"/> |

The two methods are available as a small library, `gtta`, that you can call from your own agent:

- `gtta.sa`: Syntactic Alignment. A single vector is added to the final hidden states and updated on the agent's own input context. Needs model weights (open models).
- `gtta.dg`: Dynamics Grounding. Rules about how the environment reacts are extracted from exploration and added to the prompt. Works with any model, including API models.

### Install
```bash
pip install -e .              # gtta.dg only, no dependencies
pip install -e ".[hf]"        # + gtta.sa with Hugging Face transformers
pip install -e ".[openai]"    # + helper for OpenAI-compatible endpoints
```

### Syntactic Alignment in your agent
```python
from gtta import sa

adapter = sa.attach(model, lr=0.1, steps=1)      # any Hugging Face causal LM

with adapter.session():                          # the vector starts at zero for each episode
    for input_ids in episode_prompts:            # one prompt per agent step
        output = adapter.generate(input_ids, max_new_tokens=256)
        # call adapter.reset() here to reset per turn instead of per episode
```
- `adapter.generate` runs one SA update on the prompt, then generates with the vector applied.
- The defaults (Adam, weight decay 1e-5, loss on all context tokens) follow the vLLM patch in `legacy/`. Use `optimizer="sgd", extra_position_norm=False` for the plain gradient step of Eq. 3, and `mask="user"` to leave user turns out of the loss. See `gtta/sa/core.py` for every option.
- For another inference engine, use the engine-agnostic functions `sa.step(hidden, lm_head_weight, input_ids, state)` and `sa.apply(hidden, state)`. They need only the final hidden states of the prompt and the LM head weight.
- Runnable example: `python examples/sa_hf_quickstart.py`.

### Dynamics Grounding in your agent
At test time, two lines are enough. Rules for WebArena are included in this repository:
```python
from gtta import dg

rules = dg.load("WebArena/env_dynamics/env_dynamics_webarena_gpt4.1_v1/all_env_dynamics_cleaned.json")
system_prompt += "\n\n" + dg.render(rules, envs=["shopping"])
```
To build rules for a new environment:
```python
llm = dg.openai_llm("gpt-4.1")                    # or any function: messages -> str

goals = dg.synthesize_goals("my_env", env_description, n=10, llm=llm)

recorder = dg.Recorder(env="my_env", llm=llm)
for goal in goals:                                # your own agent loop
    obs = env.reset()
    while not done:
        action = agent.act(goal, obs)
        next_obs = env.step(action)
        recorder.observe(obs, action, next_obs)   # one rule per step
        obs = next_obs

rules = dg.consolidate(recorder.rules, llm=dg.openai_llm("o3"))   # drop trivial and repeated rules
dg.save(rules, "my_env_dynamics.jsonl")
```
- If you only have finished trajectories, use `dg.extract(env, goal, steps, llm)` instead of the recorder.
- The same steps are available on the command line: `python -m gtta.dg --help`.
- Runnable offline example: `python examples/dg_quickstart.py`.

### Tests
```bash
pip install -e ".[dev]"
pytest
```

## Reproducing the paper

### WebArena
We adopt NNetnav's codebase for web navigation exploration and task evaluation. To reproduce our results on WebArena, please refer to [this](WebArena/README.md).

### BFCLv3
For BFCLv3 experiment, we modify our method based on the official gorilla codebase. To reproduce our results on BFCLv3, please refer to [this](BFCLv3/README.md).

### Tau-Bench
For Tau-Bench experiment, please refer to [official codebase](https://github.com/sierra-research/tau-bench) with syntactic alignment (SA) (parametric adaptation) enabled.

### Syntactic Alignment with vLLM
The paper's SA experiments ran on vLLM through a patched model runner, kept in [`legacy/vllm_0.7/model_runner.py`](legacy/vllm_0.7/model_runner.py). It targets vLLM 0.7.x, assumes a Qwen2.5 (ChatML) tokenizer, and keeps one adaptation vector for the whole server, so serve one episode at a time (`--max-num-seqs 1`). The benchmark READMEs explain how to install it. For new work, prefer `gtta.sa`.

## Citation
If you find this work useful, please cite:
```bibtex
@inproceedings{chentest,
  title={Test-Time Adaptation for LLM Agents via Environment Interaction},
  author={Chen, Arthur and Liu, Zuxin and Zhang, Jianguo and Prabhakar, Akshara and Liu, Zhiwei and Heinecke, Shelby and Savarese, Silvio and Zhong, Victor and Xiong, Caiming},
  booktitle={The Fourteenth International Conference on Learning Representations}
}
```

## License
This work is licensed under the [MIT License](LICENSE).
