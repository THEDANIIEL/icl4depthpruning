# ICL rehearsal for depth pruning — reference implementation

**TL;DR:** This repository implements the paper's two-stage *layer-selection logic* and an inference-backend protocol for computing the answer-token ICL probe. The score selects layers; it does not, by itself, demonstrate that pruning improves a model. The paper's official repository currently contains a project page only and states that source code is pending release review.

Paper: [arXiv:2612.29360](https://arxiv.org/abs/2612.29360) · Authors: Geewook Kim and Sangdoo Yun · ICLR 2027.

## What the method does

Given a layer-removal budget `T`:

1. Score each layer by **block influence** `1 - cosine(h_in, h_out)` (paper default).
2. Keep the `2T` lowest-damage candidates.
3. For each candidate, ablate that one layer and score the intact vs ablated model's next-token distributions on answer tokens after demonstrations of a new/counterfactual rule, using Jensen–Shannon divergence.
4. Select the `T` candidates with the smallest ICL-probe damage. Lower score means the model retained more of the demonstrated in-context learning behavior after that ablation.
5. The selected layers can then be removed together and repaired once (repair is not implemented here).

The method is a screening heuristic motivated by the paper's hypothesis that in-context learning probes recovery capacity. The hypothesis is tested empirically by the paper; it is not guaranteed by this reference code.

## What is implemented

- `icl_depth_pruning/selection.py`: block influence, stable softmax, Jensen–Shannon divergence, per-layer probe aggregation, two-stage candidate selection, independent two-tower selection.
- `icl_depth_pruning/probe.py`: backend-independent answer-token scoring. An adapter supplies intact and single-layer-ablated next-token logits for identical token sequences.
- `tests/`: independent formula, selection, and answer-span tests.

### Usage

```python
from icl_depth_pruning.selection import block_influence, select_layers

present_damage = {i: block_influence(layer_input[i], layer_output[i]) for i in layers}
probe_damage = {i: compute_probe(model, prompts, answer_lengths, i) for i in candidates}
chosen = select_layers(present_damage, probe_damage, budget=T)
```

To supply the probe, `score_layer_probe(forward, prompts, answer_lengths, layer)` expects `forward(token_ids, ablate_layer)` to return one next-token logit vector per input-token position. For a Hugging Face model, the adapter must implement correct per-layer ablation and preserve causal alignment; this package intentionally does not guess model architecture hooks. Prompts must include demonstrations, query, and gold answer prefix identically for intact/ablated passes. The average is over the answer-token positions, matching the paper's target positions.

## Run the tests

Python 3.10+; standard library only:

```bash
python3 -m unittest discover -s tests -v
```

No model was downloaded or evaluated in this repository. Tests verify the selection and scoring math using synthetic logits, not paper benchmark outcomes.

## Differences and limitations

- **Not the authors' implementation:** their repo [naver-ai/ICL4DepthPruning](https://github.com/naver-ai/ICL4DepthPruning) says source code, selection method, and probe suite are pending institutional code-release review.
- This is a dependency-free reference for the scoring/selection mechanics, not a fully runnable model pruning pipeline.
- No task-family/prompt generator, model-specific layer-ablation adapter, repair fine-tuning, benchmark harness, checkpoint, or dataset is included.
- The paper's seven probe task families, language/VLM experiments, 1.6K+ prune-and-repair runs, 3% overhead, and benchmark results are **not reproduced or independently verified** here.
- `select_two_towers` implements independent per-tower selection scores, but no vision-language model or paper-specific TrueMICL suite is included.

## Citation

```bibtex
@inproceedings{kim2027icl,
  title        = {In-Context Learning as a Rehearsal of Recovery for Depth Pruning},
  author       = {Kim, Geewook and Yun, Sangdoo},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2027},
  eprint       = {2612.29360},
  archivePrefix = {arXiv},
  url          = {https://arxiv.org/abs/2612.29360}
}
```

## License

MIT. This independent reference does not copy code from the authors' repository.
