# DFCCNet
![image](https://github.com/2226450890/DCCNet/blob/master/eight.jpg)
A dense flock of chickens counting model based on density map regression.
If you want to learn more about the method, read the article: https://doi.org/10.3390/ani13233729
## Prerequisites
We strongly recommend Anaconda as the environment.

Python: 3.8

PyTorch: 1.11

CUDA: 11.3

## Data Setup
Download Dense-Chicken Dataset from
OneDrive: [link](https://stuscaueducn-my.sharepoint.com/:u:/g/personal/3170062_stu_scau_edu_cn/ETT-vDigmvZBu6EgSRtSn0sBnNHLojY_tDmiVaoZteVP3g?e=rGa2yO) 

If you want to explore video based chicken counting, download these videos：
Baidu Netdisk: [link](https://pan.baidu.com/s/1CcNxEQ9XB2PJrxSBOHvpqw?pwd=crx3)

All references to data need to cite our article and indicate the source of the data.

## Evaluation
&emsp;1. We are providing our pretrained model, and the evaluation code can be used without the training. Download pretrained model from OneDrive: [link](https://stuscaueducn-my.sharepoint.com/:u:/g/personal/3170062_stu_scau_edu_cn/EV5-CSBgb2NPmBfWz_ks9woBKOb5vc42cW4BG6IfWQF4rQ?e=ydp6FM).  
&emsp;2. To run code quickly, we have to set up the following directory structure in our project directory.
    
```
DFCCNet                                           # Project folder. Typically we run our code from this folder.
│   
│───chicken                                      # Folder where we save run-related files.
│   │───conv                                     # Folder that contains the feature convolution kernels 
│   │───images                                   # Folder where we save images.
│   │───chicken_annotation.json                  # Annotation file. 
│   └───Train_Test_Val_chicken.json              # File that divides the dataset
│                               
│───result                                       # Folder where we save pretrained model.
│   │───backbone.pth
│   └───generate_density.pth     
│                               
│───configs                                      # YAML configs - ALL run parameters live here.
│   │───default.yaml                             # Default config (= base of every other config)
│   ├───finetune_decoder.yaml                    # Freeze backbone, fine-tune DensityRegressor only
│   └───example.yaml                             # Documented schema: every key + type + default
│                               
│───density_show.py                              # Density map visualization file.
│───generate_conv.py                             # File that generates feature convolution kernels.
│───model.py                                     # File of the model.
│───train.py                                     # File with the code to train the model.
│───evaluation.py                              # Generic evaluation (section `evaluation:`): split + artifacts + vis_mode.
│───test.py                                      # File with the code to test the model.
│───utils.py                                     # File contains functions that other files need to use
│───config.py                                    # Config loader: every script takes only --config.
│───requirements.txt                             # Python dependencies (incl. PyYAML).
│───MANUAL.md                                    # Per-module manual: config keys + examples.
├───notebooks/annocation.ipynb                  # Rebuild chicken_annocation.json (points + boxs) from dataset/{json,xml}.
├───notebooks/kaggle.ipynb                       # Run the whole pipeline on a Kaggle GPU.
└───README.md                                    # Readme of the project.
```
&emsp;3. Evaluate the model (all parameters live in the YAML config)
```
python test.py --config configs/default.yaml
```  

## Training
&emsp;1. Every run parameter lives in a YAML config under [`configs/`](configs/).
Set `common.data_path` (keep the trailing `/`) to your dataset location.
Each script takes exactly **one argument: `--config`**.  
&emsp;2. Generates feature convolution kernels:
```
python generate_conv.py --config configs/default.yaml
```  
&emsp;3. Run train.py (change config name for specific model): 
```
python train.py --config configs/default.yaml
```
&emsp;4. Only fine-tune the decoder (`DensityRegressor`) with the backbone frozen
(the group's goal is swapping the decoder - see `train.freeze_backbone`):
```
python train.py --config configs/finetune_decoder.yaml
```  

## Contributing

### Setup a virtual environment

Python **3.8** is required (see *Prerequisites*). Run everything from the repository root.
All third-party dependencies live in [`requirements.txt`](requirements.txt).

**Windows (PowerShell)**

```powershell
py -3.8 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113
```

**macOS / Linux**

```bash
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113
```

**Conda alternative** (the environment originally recommended above):

```bash
conda create -n dfccnet python=3.8 -y
conda activate dfccnet
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113
```

Notes:

* `.venv/` is already listed in [`.gitignore`](.gitignore), so the environment is never committed.
* `--extra-index-url https://download.pytorch.org/whl/cu113` selects the CUDA 11.3 wheels.
  For a CPU-only machine use `--extra-index-url https://download.pytorch.org/whl/cpu`
  instead, or install `torch`/`torchvision` first and then run `pip install -r requirements.txt`.
* If `torch`/`torchvision` are already present (Kaggle notebook, a shared conda env),
  skip them and install only the remaining packages - see the comments inside `requirements.txt`.
* `train.py`, `test.py` and `generate_conv.py` all call `.cuda()` directly, so a CUDA GPU
  is mandatory for training and evaluation. Verify the environment with:

```bash
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

### Leaving / refreshing the environment

```bash
deactivate                                   # leave the venv
rm -rf .venv && python3.8 -m venv .venv      # recreate it from scratch
```

### More documentation

* [`MANUAL.md`](MANUAL.md) - every module, its command-line arguments and runnable examples.
* [`notebooks/kaggle.ipynb`](notebooks/kaggle.ipynb) - run the pipeline on a Kaggle GPU notebook.

## More diagnose files
Frozen backbone, original decoder fine-tuned on the train split; baseline = pretrained checkpoint. Everything (config, logs, per-image errors,
plots, decisions, conclusions) is under [`outputs/fine_tune/`](outputs/fine_tune/): start with `experiment_notes.md` and `decisions.md`.
Tools: `evaluation.py` (metrics + per-image CSV + timing; `artifacts:` limits what is written), `analyze_errors.py`, `compare_models.py`, `plot_curves.py`,
`generate_density.py` (GT maps), `probe_gt_density.py`, `check_configs.py` (config lint); configs `baseline_eval.yaml`, `finetune_decoder.yaml`, `finetuned_eval.yaml`.

## Citing
&emsp;Please cite this article if our code and data were helpful to you! https://doi.org/10.3390/ani13233729

&emsp;Further research results can be found at https://doi.org/10.1016/j.compag.2025.111172
