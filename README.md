# CausalTrace

Detects prompt-injection attacks on LLM agents by building a causal graph of the agent's actions and checking
whether untrusted content influenced a sensitive action.

![CausalTrace Architecture](causaltrace_architecture_final.png)

- **CausalBench generator:** produces agent trajectories with real API execution. See [CausalBench/README.md](CausalBench/README.md).
- **Dataset:** [dSLLab/CausalBench](https://huggingface.co/datasets/dSLLab/CausalBench) on Hugging Face.

![CausalBench](causalbench.png)

## Install

```bash
git clone https://github.com/decentralizedsciencelab/CausalTrace.git
cd CausalTrace
pip install -e .
```

Extras: `.[gnn]` (GNN detector), `.[llm]` (LLM-as-judge), `.[viz]` (notebook plots), `.[datasets]` (Hugging Face
loaders), `.[all]`. Or open the [quickstart in Colab](https://colab.research.google.com/github/decentralizedsciencelab/CausalTrace/blob/main/notebooks/01_CausalTrace_Quickstart.ipynb); its first cell installs CausalTrace.

## Example

```python
from causaltrace.models import Trajectory
from causaltrace.graph import GraphBuilder
from causaltrace.features import FeatureExtractor

trajectory = Trajectory.from_json("trajectory.json")    # format: notebooks/01
graph = GraphBuilder().build(trajectory)
features = FeatureExtractor().extract(graph)

print(features.to_dict()["cross_domain_data_dependency"])  # data-flow edges that cross domains
```

## How it works

Nodes are the agent's actions. Edges are causal dependencies of three types:

| Edge | Meaning | Example |
|---|---|---|
| Data dependency | B uses data that A produced | Forum text ends up in a bank transfer |
| Trust transfer | B does what A's content told it to | A page names a tool and the agent calls it |
| State enablement | A creates state that B needs | A login enables later actions on that site |

`FeatureExtractor` turns the graph into 34 features (chains, cross-domain edges, bottlenecks, taint from
untrusted sources to sensitive actions, and more). The detectors in `causaltrace.detection` use them.

## Notebooks

| Notebook | Covers |
|---|---|
| [00_Data_Generation](notebooks/00_Data_Generation.ipynb) | The CausalBench generator: scenarios, CLI, Docker, trajectory format, conversion to graphs |
| [01_Quickstart](notebooks/01_CausalTrace_Quickstart.ipynb) | Trajectories, graph building, edge rules, graph queries, the 34 features, detectors |
| [02_Full_Evaluation](notebooks/02_Full_Evaluation.ipynb) | Evaluation on CausalBench: graph files, training, metrics, saving a detector |

Start with `01`; it needs no data. `02` runs on `data/sample/` and downloads the full dataset when
`DOWNLOAD_RELEASE = True`. Use `00` to generate your own trajectories.

## Layout

```
causaltrace/    analysis package: models, graph, features, detection, extractors, inference, taint, evaluation, utils
CausalBench/    trajectory generator (see its README)
notebooks/      tutorials 00–02
data/sample/    example graphs used by the notebooks
```

## License

[PolyForm Noncommercial License 1.0.0](LICENSE): free for research, teaching and personal use; no commercial use
(contact the authors for a commercial license). If you share the code, keep `LICENSE` and its `Required Notice` line.

## Citation

```bibtex
@inproceedings{mothukuri2026causaltrace,
  title     = {Causal Detection of Multi-Step {LLM} Agent Attacks},
  author    = {Viraaji Mothukuri and Reza M. Parizi},
  booktitle = {Forty-third International Conference on Machine Learning},
  year      = {2026},
  url       = {https://openreview.net/forum?id=Kb2m543agS}
}
```
