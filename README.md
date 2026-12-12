# Grounded Test-Time Adaptation (GTTA)

Code for the paper [Test-Time Adaptation for LLM Agents via Environment Interaction](https://arxiv.org/abs/2511.04847).

An agent dropped into a new environment fails for two reasons: it does not know the environment's **format** (how observations and tool calls look), and it does not know its **dynamics** (what actions actually do). GTTA fixes each one at test time, without any training data.

| | Syntactic Alignment (SA) | Dynamics Grounding (DG) |
|---|:---:|:---:|
| **Fixes** | unfamiliar format | unknown dynamics |
| **How** | learns one small vector from the prompt the agent is already reading | explores first, writes down rules, puts them in the prompt |
| **Changes** | the model's last hidden states | only the prompt |
| **Works with** | models you host (needs weights) | any model, including API models |
| **Module** | `gtta.sa` | `gtta.dg` |

**Syntactic Alignment**

<p align="center"><img src="assets/pa.png" width="100%" alt="Syntactic Alignment"/></p>

**Dynamics Grounding**

<p align="center"><img src="assets/npa.png" width="100%" alt="Dynamics Grounding"/></p>

Both are in a small library, `gtta`, that you can call from your own agent.

```bash
pip install -e .              # gtta.dg only, no dependencies
pip install -e ".[hf]"        # + gtta.sa with Hugging Face transformers
pip install -e ".[openai]"    # + helper for OpenAI-compatible endpoints
```

## Dynamics Grounding

### What a rule is

A rule records one thing the agent saw happen: a state, an action, and the effect. This one comes from the WebArena shopping site:

```json
{
  "initial_state": "Checkout page at the shipping step, with shipping address and shipping methods visible and the 'Next' button available.",
  "action": "click [816] where [816] is Next",
  "effect": "An alert appeared stating 'Current customer does not have an active cart,' and the 'Next' button became focused but no progress was made to the next checkout step."
}
```

An agent that has read this rule does not need to discover the problem by trial and error in the middle of a task.

### Use rules that already exist

Rules for the five WebArena sites ship with this repository. Adding them to your agent takes two lines:

```python
from gtta import dg

rules = dg.load("WebArena/env_dynamics/env_dynamics_webarena_gpt4.1_v1/all_env_dynamics_cleaned.json")
system_prompt += "\n\n" + dg.render(rules, envs=["shopping"])
```

`dg.render` returns plain text, one rule per line:

```text
Here are environment dynamics observed in this environment. Each line gives a state, an action, and how the environment changed. Use them to predict the effect of your actions.
- State: Checkout page at the shipping step ... | Action: click [816] where [816] is Next | Effect: An alert appeared stating ...
- State: ...
```

### Build rules for your own environment

```mermaid
flowchart LR
    A["1. Goals<br/><code>synthesize_goals</code>"] --> B["2. Explore<br/>your agent loop"]
    B --> C["3. Record rules<br/><code>Recorder</code> or <code>extract</code>"]
    C --> D["4. Filter<br/><code>consolidate</code>"]
    D --> E["5. Use<br/><code>load</code> + <code>render</code>"]
```

```python
from gtta import dg

llm = dg.openai_llm("gpt-4.1")                    # or any function: messages -> str

# 1. Ask an LLM for things worth trying in the environment
goals = dg.synthesize_goals("my_env", env_description, n=10, llm=llm)

# 2 + 3. Let your agent explore, and record one rule per step
recorder = dg.Recorder(env="my_env", llm=llm)
for goal in goals:
    obs = env.reset()
    while not done:
        action = agent.act(goal, obs)
        next_obs = env.step(action)
        recorder.observe(obs, action, next_obs)
        obs = next_obs

# 4. Drop trivial and repeated rules (a strong reasoning model works best here)
rules = dg.consolidate(recorder.rules, llm=dg.openai_llm("gpt-5.4"))
dg.save(rules, "my_env_dynamics.jsonl")

# 5. At test time
system_prompt += "\n\n" + dg.render(dg.load("my_env_dynamics.jsonl"))
```

| If you... | Use |
|---|---|
| already have finished trajectories | `dg.extract(env, goal, steps, llm)` instead of the recorder |
| prefer the command line | `python -m gtta.dg --help` (`goals`, `extract`, `consolidate`, `render`, `convert`) |
| want to see it run without an API key | `python examples/dg_quickstart.py` |

## Syntactic Alignment

### What it does

Before each generation, SA takes the prompt the agent is about to answer and runs one gradient step of next-token prediction on it. Only one vector is trained, with the size of the hidden state. It is added to the final hidden states, so the model itself is untouched:

```text
prompt ──► model (frozen) ──► hidden states ──(+ δ)──► LM head ──► next tokens
                                                 ▲
                         one gradient step on the prompt itself
```

The vector starts at zero for every episode, so nothing carries over between tasks.

### Use it with a Hugging Face model

```python
from gtta import sa

adapter = sa.attach(model, lr=0.1, steps=1)      # any Hugging Face causal LM

with adapter.session():                          # δ starts at zero for this episode
    for input_ids in episode_prompts:            # one prompt per agent step
        output = adapter.generate(input_ids, max_new_tokens=256)
```

`adapter.generate` does the update on the prompt, then generates with the vector applied.

| If you want... | Do this |
|---|---|
| a reset per turn instead of per episode | call `adapter.reset()` where the turn starts |
| the plain gradient step of the paper's Eq. 3 | `sa.attach(model, optimizer="sgd", extra_position_norm=False)` |
| user turns left out of the loss | `sa.attach(model, tokenizer)`, then `adapter.generate(input_ids, mask="user")` (ChatML prompts) |
| another inference engine | `sa.step(hidden, lm_head_weight, input_ids, state)` and `sa.apply(hidden, state)`; they need only the prompt's final hidden states and the LM head weight |
| to see it run offline | `python examples/sa_hf_quickstart.py` |

The defaults (Adam, weight decay 1e-5, loss on all context tokens) follow the code used for the paper's experiments. Every option is documented in `gtta/sa/core.py`.

## Repository layout

| Path | What it is |
|---|---|
| `gtta/` | the library: `gtta.sa` and `gtta.dg` |
| `examples/` | two runnable offline examples |
| `tests/` | unit tests: `pip install -e ".[dev]" && pytest` |
| `BFCLv3/` | BFCL benchmark fork, wired to `gtta.dg` |
| `WebArena/` | WebArena benchmark fork, wired to `gtta.dg` |
| `legacy/vllm_0.7/` | the patched vLLM model runner used for SA in the paper |

## Reproducing the paper

| Benchmark | Guide | Notes |
|---|---|---|
| WebArena | [WebArena/README.md](WebArena/README.md) | built on NNetNav's exploration and evaluation code |
| BFCLv3 | [BFCLv3/README.md](BFCLv3/README.md) | built on the official gorilla codebase |
| Tau-Bench | [official codebase](https://github.com/sierra-research/tau-bench) | run it with SA enabled; no code for it in this repository |

**SA in the benchmarks.** The benchmark scripts apply SA inside vLLM through a patched model runner, [`legacy/vllm_0.7/model_runner.py`](legacy/vllm_0.7/model_runner.py). It targets vLLM 0.7.x, assumes a Qwen2.5 (ChatML) tokenizer, and keeps one vector for the whole server, so serve one episode at a time (`--max-num-seqs 1`). The benchmark READMEs explain how to install it. For new work, prefer `gtta.sa`.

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
