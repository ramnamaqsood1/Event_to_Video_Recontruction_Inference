# Event_to_Video_Reconstruction_Inference

This repository provides a unified inference framework for evaluating multiple **event-to-video reconstruction** methods on event camera datasets.

## Installation

### 1. Create a Conda environment

```bash
conda create --name ev_inference python=3.10
conda activate ev_inference
```

### 2. Install the required dependencies

```bash
pip install -r requirements.txt
```

---

## Running Inference

To evaluate an event-to-video reconstruction method, run:

```bash
python run_inference.py \
    --method <method_name> \
    --dataset /path/to/dataset \
    --strategy between_frame \
    --num_events 15000 \
    --checkpoint /path/to/checkpoint
```

### Example

```bash
python run_inference.py \
    --method e2vid \
    --dataset ./data \
    --strategy between_frame \
    --num_events 15000
```

---

## Command Line Arguments

| Argument | Description |
|----------|-------------|
| `--method` | Reconstruction method to evaluate. |
| `--dataset` | Path to the event dataset. |
| `--strategy` | Event accumulation strategy (e.g., `between_frame`). |
| `--num_events` | Number of events used for each reconstruction. |
| `--checkpoint` | Path to a model checkpoint (optional). |

---

## Checkpoints

Pretrained checkpoints for all supported reconstruction methods are available from the following OneDrive folder:

**Download link:**  
https://iscteiul365-my.sharepoint.com/:f:/g/personal/rmdaa_iscte-iul_pt/IgBeO1aBDQPlTKglcX-d3-A1Ac4oJ9ANdH5eaXabYXW7Gus?e=5x7A0u

After downloading the checkpoint files:

1. Place all checkpoint files inside the `checkpoints/` directory of this repository.
2. When running inference, provide the path to the desired checkpoint using the `--checkpoint` argument.

For example:

```bash
python run_inference.py \
    --method e2vid \
    --dataset ./data \
    --strategy between_frame \
    --num_events 15000 \
    --checkpoint checkpoints/e2vid.pth
```

If `--checkpoint` is **not specified**, the code will automatically use the default checkpoint associated with the selected reconstruction method (provided it exists in the `checkpoints/` folder).

---

## Repository Structure

```text
.
├── run_inference.py          # Main inference script
├── requirements.txt          # Python dependencies
├── checkpoints/              # Download pretrained checkpoints here
├── models/                   # Reconstruction models
├── utils/                    # Utility functions
└── README.md
```

---

## Notes

- Make sure the dataset path is correct.
- Download the pretrained checkpoints from the OneDrive link and place them in the `checkpoints/` directory before running inference.
- If a checkpoint is not explicitly provided, the default checkpoint for the selected method will be used (if available in the `checkpoints/` folder).
- Supported reconstruction methods depend on the implementations included in this repository.
---

## Contact

If you encounter any issues while setting up the repository or running the inference code, or if you have any questions, please feel free to contact:

📧 **ramna_maqsood@iscte-iul.pt**
