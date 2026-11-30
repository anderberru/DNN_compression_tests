import argparse
import copy
import csv
import importlib
import inspect
import itertools
import json
import pkgutil
import sys
import torch
from pathlib import Path
from typing import Any

from torch.utils.data import ConcatDataset, DataLoader
from copy import deepcopy
from comparison import compare_models, compute_comparison_metrics, unpack_batch
from conversion import convert_pytorch_to_keras
from vivado_simulation import simulate_vivado
from dataset_folder.myDataset import MyDataset
import frameworks
from frameworks.framework import Framework
from hls_convert import _prepare_pytorch_model_for_hls

try:
    import yaml
except ImportError:  # pragma: no cover - optional dependency
    yaml = None

import models

model_list = {}

for _, module_name, _ in pkgutil.iter_modules(frameworks.__path__):
    importlib.import_module(f"frameworks.{module_name}")

for _, module_name, _ in pkgutil.iter_modules(models.__path__):
    try:
        module = importlib.import_module(f"models.{module_name}")
    except Exception:
        continue

    for name, obj in inspect.getmembers(module, inspect.isclass):
        if obj.__module__ == module.__name__:
            model_list[name] = obj


def _resolve_config_path(config_path: str | Path | None) -> Path:
    project_root = Path(__file__).resolve().parent
    configs_dir = project_root / "configs"

    if config_path is None:
        target = configs_dir / "config.yaml"
    else:
        candidate = Path(config_path)
        if candidate.is_absolute():
            target = candidate
        elif candidate.parts and candidate.parts[0] == "configs":
            target = project_root / candidate
        else:
            target = configs_dir / candidate.name if candidate.suffix.lower() in {".yaml", ".yml"} else configs_dir / candidate

    resolved = target.resolve()
    try:
        resolved.relative_to(configs_dir.resolve())
    except ValueError as exc:
        raise ValueError(
            f"Config file must be inside the configs folder: {resolved}"
        ) from exc

    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found at {resolved}")

    return resolved


def _load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    path = _resolve_config_path(config_path)

    if yaml is None:
        raise RuntimeError(
            "PyYAML is required to read YAML configuration files. "
            "Install it with `pip install pyyaml`."
        )

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    if not isinstance(config, dict):
        raise ValueError("YAML config root must be a dictionary")

    return config


def _parse_model_params(raw_model_params: Any) -> dict[str, Any]:
    if raw_model_params is None:
        return {}

    if isinstance(raw_model_params, str):
        raw_model_params = json.loads(raw_model_params)

    if not isinstance(raw_model_params, dict):
        raise ValueError("Model parameters must be a JSON object or a YAML dictionary")

    return raw_model_params


def _get_model_params(model_params: dict[str, Any], model_name: str) -> dict[str, Any]:
    model_specific_params = model_params.get(model_name)
    if model_specific_params is None:
        if any(isinstance(value, dict) for value in model_params.values()):
            raise ValueError(f"No model_params entry found for model '{model_name}'")
        return model_params

    if not isinstance(model_specific_params, dict):
        raise ValueError(f"model_params['{model_name}'] must be a dictionary")
    return model_specific_params


def _merge_runtime_config(config: dict[str, Any] | None, cli_args: dict[str, Any]) -> dict[str, Any]:
    merged = dict(config or {})
    runtime = {
        "model": cli_args.get("model"),
        "model_file": cli_args.get("model_file"),
        "technique": cli_args.get("technique"),
        "framework": cli_args.get("framework"),
        "model_params": cli_args.get("model_params"),
        "dataset_path": cli_args.get("dataset_path"),
        "dataset_files": cli_args.get("dataset_files"),
        "dataset_class": cli_args.get("dataset_class"),
        "csv_output": cli_args.get("csv_output"),
    }

    for key, value in runtime.items():
        if value is None:
            continue
        if key == "model_params":
            yaml_model_params = dict(merged.get("model_params") or {})
            cli_model_params = _parse_model_params(value)
            yaml_model_params.update(cli_model_params)
            merged[key] = yaml_model_params
        elif key in {"model", "technique", "framework", "model_file"} and isinstance(value, str):
            try:
                parsed_value = json.loads(value)
            except json.JSONDecodeError:
                parsed_value = value
            merged[key] = parsed_value
        elif key == "dataset_files" and isinstance(value, str):
            merged[key] = json.loads(value)
        else:
            merged[key] = value

    if "model_params" not in merged:
        merged["model_params"] = {}

    return merged


def _load_pretrained_model(model_path: Path, model_instance):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to load pretrained checkpoint files") from exc

    try:
        ckpt = torch.load(model_path, map_location="cpu")

        if isinstance(ckpt, dict):
            state_dict = ckpt.get("state_dict", ckpt)
            model_instance.load_state_dict(state_dict)
            return model_instance

        if isinstance(ckpt, torch.nn.Module):
            model_instance.load_state_dict(ckpt.state_dict())
            return model_instance

        raise RuntimeError(
            f"Unsupported checkpoint format {type(ckpt)}; expected state dict or nn.Module"
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load pretrained model from {model_path}: {exc}") from exc


def _resolve_model_path(model_file: str, base_dir: Path | None = None) -> Path:
    candidates = [Path(model_file)]
    if base_dir is not None:
        candidates.append(base_dir / model_file)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(f"Model file not found at {model_file}")

def _get_dataset_for_model(runtime_config: dict[str, Any], model_name: str):
    dataset_path = runtime_config.get("dataset_path")
    dataset_files = runtime_config.get("dataset_files")
    dataset_class = runtime_config.get("dataset_class")

    if isinstance(dataset_path, dict):
        model_dataset_path = dataset_path.get(model_name)
    else:
        model_dataset_path = dataset_path

    if isinstance(dataset_files, dict):
        if "test" in dataset_files or "train" in dataset_files:
            model_dataset_files = dataset_files
        else:
            model_dataset_files = dataset_files.get(model_name)
    else:
        model_dataset_files = dataset_files

    if isinstance(dataset_class, dict):
        model_dataset_class = dataset_class.get(model_name)
    else:
        model_dataset_class = dataset_class

    if model_dataset_files:
        return _load_dataset_files(model_dataset_files, split="test", dataset_class=model_dataset_class)
    if model_dataset_path:
        return _load_dataset_from_path(model_dataset_path, dataset_class=model_dataset_class, split="test")

    raise ValueError(f"No se ha especificado 'dataset_path' o 'dataset_files' para el modelo '{model_name}'")


def _resolve_dataset_path(dataset_path: str | Path | None) -> Path:
    if dataset_path is None:
        raise ValueError("Dataset path is required.")

    project_root = Path(__file__).resolve().parent
    candidate = Path(dataset_path)
    if candidate.is_absolute():
        target = candidate
    else:
        target = project_root / candidate

    resolved = target.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset file not found at {resolved}")

    return resolved


def _load_dataset_from_path(dataset_path: str | Path | None, dataset_class: str | None = None, split: str = "test"):
    resolved_path = _resolve_dataset_path(dataset_path)

    if resolved_path.suffix.lower() in {".pkl", ".pickle"}:
        return MyDataset(source=resolved_path, split=split)

    if resolved_path.suffix.lower() != ".py":
        raise ValueError(f"Dataset path must point to a Python or pickle file: {resolved_path}")

    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location("custom_dataset_module", resolved_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not import dataset module from {resolved_path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        candidate_names = []
        if dataset_class:
            candidate_names.append(dataset_class)
        candidate_names.extend(["dataset", "Dataset", "MyDataset", "load_dataset", "get_dataset"])

        for name in candidate_names:
            obj = getattr(module, name, None)
            if obj is None:
                continue

            if isinstance(obj, type):
                try:
                    return obj(split=split)
                except TypeError:
                    return obj()

            if callable(obj):
                try:
                    return obj(split=split)
                except TypeError:
                    return obj()

            return obj

        raise AttributeError(
            f"No usable dataset object found in {resolved_path}. "
            "Expected a dataset instance, a dataset class, or a load_dataset/get_dataset function."
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load dataset from {resolved_path}: {exc}") from exc


def _load_dataset_files(dataset_files: Any, split: str = "test", dataset_class: str | None = None):
    """Load files that together form one dataset and select its split."""
    if isinstance(dataset_files, list):
        if not dataset_files:
            raise ValueError("dataset_files must be a non-empty list of paths")

        complete_datasets = [
            _load_dataset_from_path(path, dataset_class=dataset_class, split="all")
            for path in dataset_files
        ]
        complete_dataset = complete_datasets[0]
        if len(complete_datasets) > 1:
            complete_dataset = ConcatDataset(complete_datasets)
        return MyDataset(source=complete_dataset, split=split)

    if not isinstance(dataset_files, dict):
        raise ValueError("dataset_files must be a list of paths or a train/test mapping")

    paths = dataset_files.get(split)
    if paths is None:
        raise ValueError(f"dataset_files does not contain a '{split}' entry")
    if isinstance(paths, (str, Path)):
        paths = [paths]
    if not isinstance(paths, list) or not paths:
        raise ValueError(f"dataset_files['{split}'] must be a path or a non-empty list of paths")

    datasets = [
        _load_dataset_from_path(path, dataset_class=dataset_class, split=split)
        for path in paths
    ]
    if len(datasets) == 1:
        return datasets[0]
    return ConcatDataset(datasets)


def build_test_loader(
    dataset: Any = None,
    batch_size: int = 32,
    shuffle: bool = False,
    feature_length: int | None = None,
    sequence_length: int | None = None,
):
    """Create a DataLoader for the selected dataset's test split.

    Works with:
    - a dataset object with a .test attribute
    - a dict like {'test': (X_test, y_test)}
    - a raw (features, labels) tuple
    - a custom dataset already returning (feature, label) or {'feature': ..., 'label': ...}
    """
    if dataset is None:
        raise ValueError("A dataset object is required to build the test loader.")

    if isinstance(dataset, MyDataset):
        adapted = dataset
        if feature_length is not None:
            adapted.feature_length = feature_length
        adapted.sequence_length = sequence_length
        if getattr(adapted, "split", "train") != "test":
            adapted = MyDataset(
                source=dataset,
                split="test",
                feature_length=feature_length,
                sequence_length=sequence_length,
            )
    elif hasattr(dataset, "test"):
        adapted = MyDataset(
            source=dataset.test,
            split="test",
            feature_length=feature_length,
            sequence_length=sequence_length,
        )
    elif isinstance(dataset, dict) and "test" in dataset:
        adapted = MyDataset(
            source=dataset["test"],
            split="test",
            feature_length=feature_length,
            sequence_length=sequence_length,
        )
    elif isinstance(dataset, (tuple, list)) and len(dataset) == 2:
        adapted = MyDataset(
            features=dataset[0],
            labels=dataset[1],
            split="test",
            feature_length=feature_length,
            sequence_length=sequence_length,
        )
    elif hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__"):
        adapted = MyDataset(
            source=dataset,
            split="test",
            feature_length=feature_length,
            sequence_length=sequence_length,
        )
    else:
        raise ValueError(
            "Unsupported dataset format. Provide a dataset, a .test split, or a (features, labels) tuple."
        )

    return DataLoader(
        adapted,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
    )


def _as_grid_values(value: Any, name: str) -> list[Any]:
    values = value if isinstance(value, list) else [value]
    if not values or any(item is None for item in values):
        raise ValueError(f"{name} must contain at least one value")
    return values


def _parse_compression_pipeline(technique: Any, framework: Any) -> list[tuple[str, str]]:
    techniques = [item.strip() for item in str(technique).split(",") if item.strip()]
    frameworks = [item.strip() for item in str(framework).split(",") if item.strip()]
    if not techniques or not frameworks or len(techniques) != len(frameworks):
        raise ValueError(
            "Each technique entry must contain the same number of comma-separated "
            "techniques as its framework entry"
        )
    return list(zip(techniques, frameworks))


def _print_results_table(results: list[dict[str, Any]]) -> None:
    columns = _result_columns(results)
    rows = [[str(result.get(column, "")) for column in columns] for result in results]
    widths = [
        max(len(column), *(len(row[index]) for row in rows))
        for index, column in enumerate(columns)
    ]
    separator = "-+-".join("-" * width for width in widths)

    print("\nGrid search results:")
    print(" | ".join(column.ljust(width) for column, width in zip(columns, widths)))
    print(separator)
    for row in rows:
        print(" | ".join(value.ljust(width) for value, width in zip(row, widths)))


def _result_columns(results: list[dict[str, Any]]) -> list[str]:
    identity_columns = [
        "model",
        "framework",
        "technique",
    ]
    metric_columns = []
    for result in results:
        for column in result:
            if column not in identity_columns and column not in metric_columns:
                metric_columns.append(column)
    return identity_columns + metric_columns


def _export_results_csv(results: list[dict[str, Any]], output_path: str | Path) -> Path:
    path = Path(output_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    path.parent.mkdir(parents=True, exist_ok=True)

    columns = _result_columns(results)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {column: result.get(column, "") for column in columns}
            for result in results
        )

    return path


def main():
    parser = argparse.ArgumentParser(
        description="Test compression frameworks and techniques on deep learning models"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file containing the same parameters as the CLI"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model architecture to use"
    )
    parser.add_argument(
        "--model-file",
        type=str,
        default=None,
        help="Path to a pretrained model checkpoint file (.pth, .pt, .ckpt, .bin)"
    )
    parser.add_argument(
        "--technique",
        type=str,
        default=None,
        help="Compression technique(s); separate sequential techniques with commas"
    )
    parser.add_argument(
        "--framework",
        type=str,
        default=None,
        help="Compression framework(s), paired by position with comma-separated techniques"
    )
    parser.add_argument(
        "--model-params",
        type=str,
        default=None,
        help="JSON object with model initialization parameters"
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to one dataset file; prefer dataset_files in YAML for train/test files"
    )
    parser.add_argument(
        "--dataset-files",
        type=str,
        default=None,
        help="JSON object with train/test dataset file paths"
    )
    parser.add_argument(
        "--dataset-class",
        type=str,
        default=None,
        help="Optional class name inside the dataset module to instantiate"
    )
    parser.add_argument(
        "--csv-output",
        type=str,
        default=None,
        help="Path for the grid search CSV output (default: results/<config>_results.csv)"
    )
    parser.add_argument(
        "--csv-vivado-output",
        type=str,
        default=None,
        help="Path for the grid search of vivado CSV output (default: results/<config>_vivado_results.csv)"
    )
    parser.add_argument(
        "--convert-to-keras",
        action="store_true",
        help="Convert each loaded PyTorch model to Keras through ONNX",
    )
    parser.add_argument(
        "--onnx-output",
        type=str,
        default=None,
        help="Optional ONNX path used during PyTorch-to-Keras conversion",
    )
    parser.add_argument(
            "--vivado",
            type=bool,
            default=False,
            help="Simulate compressed models with Vivado",
        )

    args = parser.parse_args()

    try:
        config_path = _resolve_config_path(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error loading config: {exc}")
        sys.exit(1)

    config = _load_yaml_config(config_path)
    runtime_config = _merge_runtime_config(config, vars(args))
    run_vivado = runtime_config.get("vivado")

    has_dataset_config = runtime_config.get("dataset_path") or runtime_config.get("dataset_files")
    missing = [key for key in ("model", "technique", "framework") if not runtime_config.get(key)]
    if not has_dataset_config:
        missing.append("dataset_path or dataset_files")
    if missing:
        parser.error(
            "Missing required arguments/config values for: " + ", ".join(missing)
        )

    model_params = _parse_model_params(runtime_config.get("model_params", {}))
    framework_list = {
        cls.__name__: cls
        for cls in Framework.__subclasses__()
    }

    print(f"Available frameworks: {list(framework_list.keys())}")

    model_names = _as_grid_values(runtime_config["model"], "model")
    techniques = _as_grid_values(runtime_config["technique"], "technique")
    framework_names = _as_grid_values(runtime_config["framework"], "framework")
    if len(framework_names) != len(techniques):
        raise ValueError(
            "framework and technique must contain the same number of entries "
            "because they are paired by position"
        )
    compression_configs = list(zip(framework_names, techniques))
    model_files = _as_grid_values(runtime_config.get("model_file"), "model_file") if runtime_config.get("model_file") else [None]

    if len(model_files) not in {1, len(model_names)}:
        raise ValueError("model_file must contain one path or one path per model")

    model_file_by_name = dict(zip(model_names, model_files)) if len(model_files) > 1 else {
        model_name: model_files[0] for model_name in model_names
    }


    model_cache = []
    input_shape_cache = []
    grid_results = []
    dataset_cache = {}
    original_model_cache = {}
    original_metrics_cache = {}
    for model_name, (framework_name, technique) in itertools.product(model_names, compression_configs):
        model_class = model_list.get(model_name)
        if model_class is None:
            raise ValueError(f"Model '{model_name}' not found")

        if model_name not in dataset_cache:
            try:
                dataset_cache[model_name] = _get_dataset_for_model(runtime_config, model_name)
            except Exception as exc:
                print(f"Error loading dataset for model '{model_name}': {exc}")
                sys.exit(1)

        dataset = dataset_cache[model_name]

        current_model_params = _get_model_params(model_params, model_name)
        model = model_class(**current_model_params)
        model_file = model_file_by_name[model_name]
        if model_file:
            resolved_path = _resolve_model_path(
                model_file,
                base_dir=Path(config_path).resolve().parent if config_path else None,
            )
            if resolved_path.suffix.lower() not in {".pth", ".pt", ".ckpt", ".bin"}:
                raise ValueError("Only pretrained checkpoint files are supported")
            model = _load_pretrained_model(resolved_path, model)

        model_original = copy.deepcopy(model)
        if model_name not in original_model_cache:
            original_model_cache[model_name] = model_original

        test_loader = build_test_loader(
            dataset,
            batch_size=32,
            shuffle=False,
            feature_length=current_model_params.get("input_width"),
            sequence_length=(
                current_model_params.get("input_height")
            ),
        )

        first_batch = next(iter(test_loader))
        dummy_feature, dummy_label = unpack_batch(first_batch)
        input_shape_cache.append(tuple(dummy_feature.shape[1:]))
        dummy_input = (dummy_feature[:1], dummy_label[:1])
        if args.convert_to_keras:
            keras_model = convert_pytorch_to_keras(
                model,
                dummy_input,
                output_path=args.onnx_output,
            )
            print(f"Converted {model_name} to Keras: {keras_model.__class__.__name__}")
        
        compression_pipeline = _parse_compression_pipeline(technique, framework_name)
        model_compressed = deepcopy(model)
        sparsity_pct = 0.0
        for pipeline_technique, pipeline_framework in compression_pipeline:
            framework_class = next(
                (
                    framework
                    for name, framework in framework_list.items()
                    if name.casefold() == pipeline_framework.casefold()
                ),
                None,
            )
            if framework_class is None:
                raise ValueError(
                    f"Framework '{pipeline_framework}' not found in available frameworks: "
                    f"{list(framework_list.keys())}"
                )

            framework_instance = framework_class(technique=pipeline_technique)
            model_compressed = framework_instance.compress(
                model_compressed,
                technique=pipeline_technique,
                dummy_input=dummy_input,
            )

            total_params = sum(p.numel() for p in model_compressed.parameters())
            # zeros = sum((p == 0).sum().item() for p in model_compressed.parameters())
            zeros = 0
            total_params = 0

            for p in model_compressed.parameters():
                total_params += p.numel()
                try:
                    zeros += (p == 0).sum().item()
                except (NotImplementedError, TypeError, RuntimeError):
                    try:
                        if hasattr(p, 'dequantize'):
                            zeros += (p.dequantize() == 0).sum().item()
                        else:
                            zeros += (p.to(torch.float32) == 0).sum().item()
                    except Exception:
                        pass

            sparsity_pct = (zeros / total_params) * 100 if total_params > 0 else 0.0
            print(f"Real sparsity in {framework_instance.__class__.__name__}: {sparsity_pct:.2f}%")
            # sparsity = zeros / total_params if total_params > 0 else 0
            # print(f"Real sparsity in {framework_instance.__class__.__name__}: {(zeros/total_params)*100:.2f}%")
            print(type(model_compressed))

            # Si el pipeline incluye pruning (y no es cuantización pura en CPU), compactar físicamente
            pruning_keywords = ("prun", "l1", "l2", "fpgm", "wanda", "magnitude", "struct")
            if any(k in pipeline_technique.lower() for k in pruning_keywords):
                model_compressed = _prepare_pytorch_model_for_hls(
                    model_compressed, reference_model=model_original
                )
        # print("Original model:", model_original)
        # print("Compressed model:", model_compressed)
        model_cache.append(model_compressed)

        comparison_results = compare_models(
            model_original,
            model_compressed,
            test_loader,
            device="cpu",
            cached_orig_results=original_metrics_cache.get(model_name)
        )

        if model_name not in original_metrics_cache:
            original_metrics_cache[model_name] = comparison_results["original"]

        grid_results.append(
            {
                "model": model_name,
                "framework": "->".join(
                    pipeline_framework for _, pipeline_framework in compression_pipeline
                ),
                "technique": "->".join(
                    pipeline_technique for pipeline_technique, _ in compression_pipeline
                ),
                "sparsity_pct": round(sparsity_pct, 2),
                "original_rmse": comparison_results["original"]["rmse"],
                "compressed_rmse": comparison_results["compressed"]["rmse"],
                "original_energy_consumption_J": comparison_results["original"]["energy_consumption_J"],
                "compressed_energy_consumption_J": comparison_results["compressed"]["energy_consumption_J"],
                "original_latency_ms": comparison_results["original"]["latency_ms_per_sample"],
                "compressed_latency_ms": comparison_results["compressed"]["latency_ms_per_sample"],
                **{
                    metric_name: compute_comparison_metrics(
                        comparison_results, metric_name=metric_name
                    )
                    for metric_name in (
                        "rmse_increase",
                        "speedup_factor",
                        # "mse_increase",
                        # "mae_increase",
                        # "mape_increase",
                        # "abs_error_increase",
                    )
                },
            }
        )

    _print_results_table(grid_results)
    default_csv_output = Path("results") / f"{config_path.stem}_results.csv"
    csv_output = runtime_config.get("csv_output") or default_csv_output
    csv_path = _export_results_csv(grid_results, csv_output)
    print(f"Grid search results exported to {csv_path}")

    if run_vivado == True:
        print("Starting Vivado experiments...")
        vivado_results = simulate_vivado(model_cache, grid_results, dataset_cache, input_shape_cache, original_model_cache=original_model_cache)
        _print_results_table(vivado_results)
        default_csv_output = Path("results") / f"{config_path.stem}_vivado_results.csv"
        csv_output = runtime_config.get("csv_vivado_output") or default_csv_output
        csv_path = _export_results_csv(vivado_results, csv_output)
        print(f"Vivado results exported to {csv_path}")


if __name__ == "__main__":
    main()
