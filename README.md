# Bidirectional Cross-Pipeline Transfer on COCOXGEN

This repository contains the scripts and result records for a prompt-stratified comparison of real-versus-generated image detection across the SDXL and Fooocus pipelines represented in COCOXGEN.

## Study scope

The experiment uses 750 COCO source groups and 3,750 images after an operational filter excluded groups marked with NoDerivs licenses. It evaluates the two same-pipeline controls and both cross-pipeline directions, with short and long prompt strata reported separately.

The detector uses frozen ImageNet MobileNetV3-Small features and a logistic-regression head. This is a closed-set benchmark comparison on two fixed COCOXGEN pipelines. It does not evaluate open-world discovery, continual adaptation, unseen generator architectures, or real-world deployment.

## Repository contents

- The scripts folder contains the download, license, data, feature, training, analysis, codec-sensitivity, and figure-generation scripts.
- The experiment configuration and split files record the pre-specified primary analysis.
- The data folder contains source metadata and split files. It does not contain image pixels.
- The experiment results folder contains metric summaries, prediction-level results, and audit records.
- `experiments/v1_protocol/cross_minus_same_paired_bootstrap.csv` contains source-ID-paired transfer-gap intervals. `experiments/v1_protocol/prompt_overlap_by_seed.csv` and `prompt_overlap_metrics.csv` contain the exploratory prompt-overlap audit. `experiments/codec_sensitivity` contains summaries for the two intermediate codec round-trips.
- Downloaded images, derived feature tensors, and trained model files are not included.

## Data and licensing

The COCOXGEN benchmark and its source metadata are available from the [COCOXGEN repository](https://github.com/heikeadel/cocoxgen). The COCOXGEN repository is licensed under CC BY 4.0. COCO photographs retain the terms associated with their individual Flickr sources. The manifest records source URLs and license metadata. Check the applicable terms before downloading, processing, or redistributing any image. This repository does not redistribute images or image-derived feature tensors.

## Reproduction environment

The recorded runs used Python 3.12.10, CPU-only PyTorch 2.8.0, torchvision 0.23.0, scikit-learn 1.10.0, and two CPU threads. A CUDA device is not required.

In PowerShell from the repository root:

~~~powershell
uv python install 3.12.10
uv venv --python 3.12.10 .venv
$python = Join-Path $PWD '.venv\Scripts\python.exe'
uv pip install --python $python -r requirements.txt
uv pip install --python $python -r requirements-cpu.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
$env:COCOXGEN_DATA_DIR = Join-Path $env:LOCALAPPDATA 'cocoxgen-course-data'
$env:COCOXGEN_TORCH_HOME = Join-Path $env:LOCALAPPDATA 'cocoxgen-course-cache\torch-cache'
~~~

Download the MobileNetV3-Small checkpoint to the configured Torch cache:

~~~powershell
$checkpointDir = Join-Path $env:COCOXGEN_TORCH_HOME 'checkpoints'
New-Item -ItemType Directory -Force -Path $checkpointDir | Out-Null
Invoke-WebRequest 'https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth' -OutFile (Join-Path $checkpointDir 'mobilenet_v3_small-047dcff4.pth')
~~~

The feature script verifies the checkpoint SHA-256 before extracting features.

## Full workflow

Run the commands from the repository root after reviewing the dataset terms:

~~~powershell
& $python '.\scripts\audit_cocoxgen_licenses.py'
& $python '.\scripts\download_cocoxgen_dataset.py'
& $python '.\scripts\audit_cocoxgen_dataset.py'
& $python '.\scripts\register_experiment.py'
& $python '.\scripts\extract_cocoxgen_features.py'
& $python '.\scripts\run_cocoxgen_experiment.py'
& $python '.\scripts\analyze_cocoxgen_results.py'
& $python '.\scripts\analyze_cross_pipeline_gap_bootstrap.py'
& $python '.\scripts\analyze_prompt_overlap.py'
& $python '.\scripts\write_results_summary.py'
& $python '.\scripts\generate_figures_and_tables.py'
~~~

The codec sensitivity run is secondary and requires the same local image cache. After the primary run has completed, execute `& $python '.\scripts\run_codec_sensitivity.py'` followed by `& $python '.\scripts\summarize_codec_sensitivity.py'`. It trains six lightweight heads for each of the PNG round-trip and JPEG-Q95 variants. The data downloader writes image files to COCOXGEN_DATA_DIR. Do not commit that directory, images, generated features, or trained models. The pre-specified config and split files record the completed run; executing registration again regenerates run metadata for the locally downloaded manifest.

## Interpreting the results

The three test splits overlap by 15, 19, and 17 source IDs pairwise. Cross-seed means and standard deviations describe split sensitivity rather than independent test replications. Pipeline identity is coupled to original image resolution and encoding. Short and long prompt strata also differ in wording and semantic construction. Interpret observed differences within these limits.

See the results summary and experiment audit in experiments/v1_protocol for the reported measurements and their audit.
