
This repository is an experimental framework for comparing compression
techniques on PyTorch models. It loads a model and test dataset, applies one or
more compression backends, compares the original and compressed models, and
writes the metrics to CSV. Optional Vivado simulation is available for hardware
experiments.

## Repository layout

| Path | Purpose |
| --- | --- |
| `main.py` | Main experiment runner and YAML/CLI configuration handling |
| `configs/` | YAML experiment configurations |
| `models/` | Model architectures discovered by the runner |
| `frameworks/` | Compression backend implementations |
| `dataset_folder/` | Dataset loading/adaptation code and project dataset examples |
| `results/` | Default CSV output location |
| `vivado_simulation.py`, `hls_convert.py` | Hardware and HLS utilities |

## Running an experiment

Run commands from the repository root so paths in configuration files resolve
as expected:

```bash
python main.py --config configs/config.yaml
```

`--config` may be a YAML filename in `configs/` (for example,
`--config config.yaml`) or a path beginning with `configs/`. If omitted, the
runner uses `configs/config.yaml`. Config files must be inside `configs/`.

The runner requires a configuration with `model`, `technique`, `framework`,
and either `dataset_path` or `dataset_files`. It creates a CSV at
`results/<config-name>_results.csv` by default, creating the output directory
if needed. If `vivado: true` is set in the YAML, it also runs the hardware flow and
writes `results/<config-name>_vivado_results.csv`; that flow requires a
working Vivado/HLS environment.

### Vivado/Vitis environment setup

For Vivado/Vitis hardware experiments, source the settings script from your
installation. This example uses `$HOME` rather than a user-specific absolute
home-directory path:

```bash
source "$HOME/vivado/2026.1/Vitis/settings64.sh"
```

### CPU energy measurement

Software experiments use pyRAPL to measure CPU energy. If pyRAPL cannot measure energy, grant read access to the powercap files:

```bash
sudo chmod -R a+r /sys/class/powercap/intel-rapl
```

## Configuration files

Configurations are YAML mappings. The following is a template; replace the
example model, dataset path, and parameters with classes and data available in
your project:

```yaml
model: MyRegressor
model_file: models/my_regressor.pth  # Optional pretrained checkpoint

technique: prune
framework: MicrosoftNNI

dataset_path: dataset_folder/my_dataset.py
dataset_class: MyDataset

model_params:
  MyRegressor:
    input_size: 16

vivado: false
```

### Configuration keys

- **`model`**: One model class name or a YAML list of model class names. A
  model class must be discoverable in a Python module under `models/`.
- **`model_file`** *(optional)*: Checkpoint path for the model. For multiple
  models, provide one checkpoint per model in the same order, or one shared
  checkpoint path. Checkpoints should contain a PyTorch state dict (or a
  mapping with a `state_dict` entry) compatible with the model.
- **`technique`**: One compression technique or a list of techniques.
- **`framework`**: One compression framework class name or a list of names.
  Technique and framework lists are paired by position and must have the same
  number of entries. For example, `technique: [l1, prune]` and
  `framework: [MicrosoftNNI, ModelOptimizer]` define two alternatives.
- **`dataset_path`**: Path to one `.pkl`/`.pickle` dataset or a `.py` dataset
  module. A mapping keyed by model name can select a different dataset per
  model.
- **`dataset_files`** *(alternative to `dataset_path`)*: Either a list of
  dataset paths to combine, or a mapping with `test` and optionally `train`
  paths. The evaluator needs the `test` entry when using this mapping. Paths
  can be strings or lists of strings. A mapping keyed by model name can select
  files per model.
- **`dataset_class`** *(optional)*: Name of the class to load from a Python
  dataset module. It can also be a mapping keyed by model name.
- **`model_params`** *(optional)*: Constructor keyword arguments. Prefer a
  mapping keyed by model class name when a configuration includes multiple
  models. Each model is instantiated as `ModelClass(**parameters)`.
- **`vivado`** *(optional)*: Set to `true` to run the Vivado simulation after
  the software comparison.
- **`csv_output`**, **`csv_vivado_output`** *(optional)*: Custom paths for the
  software and hardware CSV results.

Each `model` is evaluated against each framework/technique pair. To apply
multiple compression steps sequentially, put comma-separated techniques and
frameworks in one entry, keeping them positionally matched; for example:

```yaml
technique:
  - l1,prune
framework:
  - MicrosoftNNI,ModelOptimizer
```

Paths in `dataset_path` and `dataset_files` are resolved from the repository
root. Checkpoint paths are checked relative to the current working directory
and then relative to the configuration file's directory.

## Adding a model

1. Add a Python module under `models/`, for example `models/my_regressor.py`.
2. Define the model class in that module. The runner imports modules under
   `models/` and discovers classes defined in each module.
3. Make the class constructible with the values supplied under its
   `model_params` entry. If using `model_file`, implement a PyTorch module whose
   state dict matches that checkpoint.
4. Add the class name, constructor parameters, dataset, and optional checkpoint
   to a YAML file under `configs/`.

The evaluator expects the model to accept the batches produced by the dataset
adapter and return predictions compatible with the labels. Check existing
models in `models/` and the evaluation helper in `comparison.py` for examples
of supported forward signatures.

## Adding a dataset

The shared adapter is `dataset_folder/myDataset.py`. It supports pickle data
and Python modules. A Python module should expose a dataset class, dataset
instance, or a `load_dataset`/`get_dataset` function. The runner looks for the
configured `dataset_class` first, then common names such as `dataset`,
`Dataset`, and `load_dataset`. Classes and functions may accept a `split`
argument.

Samples should provide a feature and label, either as a two-item pair or a
mapping such as `{"feature": ..., "label": ...}`. Other common key pairs
including `input`/`target` and `x`/`y` are also adapted. If a custom dataset
module returns an object directly, its samples must follow one of these
formats. Pickle files are executable when loaded; only use trusted files.

## Adding a compression backend

1. Add a Python module under `frameworks/`.
2. Define a class that directly subclasses `Framework` from
   `frameworks/framework.py`.
3. Implement `compress(self, model, technique, **kwargs)` and return the
   compressed model.
4. Name the class in the YAML `framework` field and select a technique string
   supported by its `compress` implementation.

The runner imports framework modules and discovers direct `Framework`
subclasses, so use the class name (case-insensitive) in configurations. Keep
optional third-party imports inside the backend's methods where possible; all
framework modules are imported during runner startup. See
`frameworks/example_framework.py` for a minimal implementation.

## Results

The software CSV contains one row per model/compression configuration,
including compression identity, sparsity, prediction error, energy, and
latency metrics. When enabled, the Vivado flow writes a separate hardware
results CSV.

### Implemented compression backends and references

References:

1. [Microsoft NNI: Model Compression](https://nni.readthedocs.io/en/stable/compression/overview.html)
2. [PyTorch: TorchAO documentation](https://docs.pytorch.org/ao/stable/)
3. [NVIDIA: Model Optimizer documentation](https://nvidia.github.io/Model-Optimizer/)
4. [OpenVINO: NNCF repository](https://github.com/openvinotoolkit/nncf)
5. [Intel Neural Compressor repository](https://github.com/intel/neural-compressor)
6. [Hugging Face: Optimum Quanto repository](https://github.com/huggingface/optimum-quanto)
7. [Google: QKeras repository](https://github.com/google/qkeras)
8. [TensorFlow Model Optimization Toolkit](https://www.tensorflow.org/model_optimization)


