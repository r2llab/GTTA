"""Grounded Test-Time Adaptation (GTTA) for LLM agents.

Two independent modules:

- ``gtta.sa``: Syntactic Alignment, a small adaptation vector added to the
  final hidden states and updated on the agent's own input context.
- ``gtta.dg``: Dynamics Grounding, environment rules extracted from
  exploration and injected into the prompt.

Paper: https://arxiv.org/abs/2511.04847
"""

__version__ = "0.1.0"
