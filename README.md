# Geometric Deep Learning experiments

This repository contains experiments with different implementations of
Geometric Deep Learning (GDL). Each experiment is developed on its own branch
so that its implementation and configuration can evolve independently.

## Experiments

The `main` branch is the project overview. The `gdl_mlp_patch_linear_embd`
branch contains a PyTorch prototype that classifies MNIST digits with a
Geometric MLP:

- Each 28 × 28 grayscale image is divided into non-overlapping 2 × 2 patches.
- A patch is represented as a four-component multivector in the
  `Cl(2,0)` algebra.
- Geometric linear layers and a grade-gated GELU activation process the
  patches; squared component magnitudes are used as class logits.
- Evaluation measures accuracy on the MNIST test set at rotations of 0°,
  15°, 30°, 45°, 60°, 75°, and 90°.

To check out the experiment:

```bash
git fetch origin
git switch --track origin/gdl_mlp_patch_linear_embd
```

## Run the MNIST experiment

The experiment branch requires Python and the packages listed in
`requirements.txt` (`torch`, `torchvision`, `PyYAML`, and `numpy`). From the
repository root, create and activate a virtual environment, then install the
dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Start training with:

```bash
python -m geometric_mlp.train
```

The training data is downloaded to `data/` if it is not already present.
Training saves a model checkpoint after each epoch under `checkpoints/`, and
runs the rotated-test evaluation every two epochs. The bundled
`run_training.sh` script also installs the requirements and starts training.

## Configuration

Edit `config.yaml` on the experiment branch to change:

- Training epochs, batch size, learning rate, and device.
- Geometric algebra, patch size, hidden dimension, and number of layers.
- Rotation angles used in evaluation.
- The checkpoint output directory.

The checked-in configuration uses 10 epochs, a batch size of 64, a learning
rate of 0.001, 2 × 2 patches, and `Cl(2,0)`. It selects Apple MPS when
available and otherwise uses CPU.

## Repository status

These are exploratory implementations rather than a packaged Python library.
The experiment branch contains its own implementation, configuration,
dependencies, and training entry point; consult that branch for the current
code and for subsequent experiments.

## License

This project is distributed under the MIT License. See `LICENSE`.
