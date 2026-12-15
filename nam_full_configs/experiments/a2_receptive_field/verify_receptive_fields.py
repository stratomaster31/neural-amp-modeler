"""Generate and verify the Phase 1 A2 receptive-field experiment JSON files."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "nam" / "train" / "_resources" / "config_model_packed.json"
OUTDIR = Path(__file__).resolve().parent

EXPERIMENTS = {
    "A_reference": {
        "added_dilations": [],
        "target_rf": 6347,
        "channels": {"channels_3": 3, "channels_8": 8},
        "epochs": 300,
    },
    "B_extended": {
        "added_dilations": [479, 997],
        "target_rf": 13727,
        "channels": {"channels_3": 3, "channels_8": 8},
        "epochs": 300,
    },
    "C_XL": {
        "added_dilations": [479, 997, 1999],
        "target_rf": 23722,
        "channels": {"channels_3": 3, "channels_8": 8},
        "epochs": 300,
    },
    "D_XXL": {
        "added_dilations": [479, 997, 1999, 4001],
        "target_rf": 43727,
        "channels": {"channels_3": 3, "channels_8": 8},
        "epochs": 300,
    },
    "E_capacity": {
        "added_dilations": [479, 997, 1999],
        "target_rf": 23722,
        "channels": {"channels_3": 6, "channels_8": 16},
        "epochs": 300,
    },
    "F_convergence": {
        "added_dilations": [479, 997, 1999],
        "target_rf": 23722,
        "channels": {"channels_3": 3, "channels_8": 8},
        "epochs": 1000,
    },
}


def receptive_field(config):
    """Calculate WaveNet receptive field from an exported layer array."""
    total = 0
    submodels = config["net"]["config"]["submodels"]
    if not submodels:
        raise ValueError("PackedWaveNet requires at least one submodel")

    fields = []
    for submodel in submodels:
        rf = 1
        for layer in submodel["config"]["layers_configs"]:
            kernel_sizes = layer.get("kernel_sizes")
            if kernel_sizes is None:
                kernel_size = layer.get("kernel_size", 1)
                kernel_sizes = [kernel_size] * len(layer["dilations"])
            if len(kernel_sizes) != len(layer["dilations"]):
                raise ValueError("kernel_sizes and dilations lengths differ")
            rf += sum(
                (kernel_size - 1) * dilation
                for kernel_size, dilation in zip(kernel_sizes, layer["dilations"])
            )
            head = layer.get("head")
            if head is not None:
                rf += head["kernel_size"] - 1
        fields.append(rf)
    if len(set(fields)) != 1:
        raise ValueError(f"Submodels have incompatible receptive fields: {fields}")
    return fields[0]


def main():
    with SOURCE.open() as fp:
        baseline = json.load(fp)
    if receptive_field(baseline) != 6347:
        raise RuntimeError(
            f"Expected A2 baseline RF=6347, got {receptive_field(baseline)}"
        )

    for name, experiment in EXPERIMENTS.items():
        config = json.loads(json.dumps(baseline))
        submodels = config["net"]["config"]["submodels"]
        for submodel in submodels:
            submodel_name = submodel["name"]
            submodel["config"]["layers_configs"][0]["channels"] = experiment[
                "channels"
            ][submodel_name]
            layer = submodel["config"]["layers_configs"][0]
            for dilation in experiment["added_dilations"]:
                layer["kernel_sizes"].append(6)
                layer["dilations"].append(dilation)

        actual_rf = receptive_field(config)
        if actual_rf != experiment["target_rf"]:
            raise RuntimeError(
                f"{name}: expected RF={experiment['target_rf']}, got {actual_rf}"
            )

        experiment_dir = OUTDIR / name
        experiment_dir.mkdir(parents=True, exist_ok=True)
        with (experiment_dir / "model.json").open("w") as fp:
            json.dump(config, fp, indent=4)
            fp.write("\n")

        learning = {
            "train_dataloader": {
                "batch_size": 16,
                "shuffle": True,
                "pin_memory": True,
                "drop_last": True,
                "num_workers": 0,
            },
            "val_dataloader": {},
            "trainer": {
                "accelerator": "gpu",
                "devices": 1,
                "max_epochs": experiment["epochs"],
                "check_val_every_n_epoch": 1,
            },
            "trainer_fit_kwargs": {},
        }
        with (experiment_dir / "learning.json").open("w") as fp:
            json.dump(learning, fp, indent=4)
            fp.write("\n")
        print(
            f"{name}: RF={actual_rf}, "
            f"window={1000 * (actual_rf - 1) / 48000:.3f} ms, "
            f"epochs={experiment['epochs']}"
        )


if __name__ == "__main__":
    main()
