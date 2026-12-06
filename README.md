# MosaicMRI wrist reconstruction analysis

Reproducibility code for the paired technical evaluation of a fixed fastMRI knee E2E-VarNet checkpoint and ESPIRiT on the 1.5 T MosaicMRI wrist test subset at eightfold retrospective undersampling. The pipeline performs input quality control, shared-mask reconstruction, volume-level image fidelity analysis, independent verification, and figure and table generation.

## Data access

The University of Southern California provides MosaicMRI. Each user must request access and accept the USC Data Sharing Agreement. This repository contains code and protocol documentation. It does not distribute raw MRI, local data manifests, participant-level outputs, or model weights. Preserve the original HDF5 basenames during extraction because they seed the prespecified masks. [Request access](https://huggingface.co/datasets/adminmosaic/MosaicMRI) · [Dataset paper](https://arxiv.org/abs/2604.11762v2) · [Data sharing agreement](https://www.mosaicmri.ai/data-sharing-agreement.html)

## Setup and run

The reference run used Python 3.12 on macOS ARM64. The runner uses POSIX file locking. Install the pinned dependencies and download the official fastMRI weights and BART separately.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p 03_data/raw models
chmod 700 03_data/raw
hf auth login
hf download adminmosaic/MosaicMRI multicoil_test/multicoil_test_wrist_hand_thumb.tar.part-00000 \
  --repo-type dataset --revision 92d858422c8d2c56dc5e2b38089f3dadd5dda67f \
  --local-dir 03_data/raw
python 03_data/audit_wrist_headers.py \
  03_data/raw/multicoil_test/multicoil_test_wrist_hand_thumb.tar.part-00000 \
  --source-record 03_data/archive_source.json \
  --out 03_data/raw/header_audit.json --extract-wrist 03_data/raw/wrist_test
python 03_data/qc_wrist.py
curl --fail --location https://dl.fbaipublicfiles.com/fastMRI/trained_models/varnet/knee_leaderboard_state_dict.pt \
  --output models/knee_leaderboard_state_dict.pt
```

Build BART v1.0.01 at commit `381039c424dc7ad7ec7b00b95e20f14ffeb53ed9` using the upstream build instructions. On macOS with Xcode command-line tools, the [study build recipe](tools/build_bart_macos.sh) can be copied to a private build directory and run there. The exact study executable SHA-256 is `99e372a1c6706920506e497644d651504b135b7686a05d6905ab2e45ac91194f`. For a locally rebuilt executable, pass its SHA-256 using the option below. The runner checks the rebuild's digest and reported version and records them. Byte-for-byte agreement across builds and platforms is unverified. [BART source](https://codeberg.org/mrirecon/bart/src/tag/v1.0.01)

```sh
bart_bin=/absolute/path/to/bart
bart_sha256=$(python -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$bart_bin")
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
python 04_analysis/reconstruction_preflight.py \
  --checkpoint models/knee_leaderboard_state_dict.pt \
  --bart "$bart_bin" --out 03_data/raw/synthetic_preflight.json
python 04_analysis/run.py --checkpoint models/knee_leaderboard_state_dict.pt \
  --bart "$bart_bin" --bart-sha256 "$bart_sha256"
python 04_analysis/verify_results.py > 04_analysis/results/verification.json
python 05_figures/render_figures.py
python 05_figures/make_tables.py
```

The preflight uses simulated inputs and can run before downloading MRI data. The formal runner saves private per-slice checkpoints. Repeat the same command to resume, or pass `--summarize-only` after the complete run to regenerate statistical outputs. Outputs under `03_data/raw/` and `04_analysis/results/` should stay local. The [analysis plan](02_design/sap.md) describes the locked study methods. The public runner differs in how it locates and checks local executables and records rebuild provenance.

## Attribution and licensing

The included MIT license covers the repository code. MosaicMRI data, fastMRI weights, and BART are subject to their respective terms. Cite Arguello et al., *MosaicMRI: A Diverse Dataset and Benchmark for Raw Musculoskeletal MRI*, arXiv:2604.11762v2. [MosaicMRI paper](https://arxiv.org/abs/2604.11762v2)
