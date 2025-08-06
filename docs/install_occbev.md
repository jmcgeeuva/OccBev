# Step-by-step installation instructions for OpenOccupancy and BevFormer Together


**1. Create a conda virtual environment and activate it.**
```shell
conda create -n OpenOccupancy python=3.7 -y
source activate OpenOccupancy
```

**2. Install PyTorch and torchvision (tested on torch==1.10.1 & cuda=11.3).**
```shell
conda install pytorch==1.10.1 torchvision==0.11.2 torchaudio==0.10.1 cudatoolkit=11.3 cudatoolkit-dev -c pytorch -c conda-forge -y
```

**3. Install gcc>=5 in conda env.**
```shell
conda install -c omgarcia gcc-6 -y # gcc-6.2
```

**4. Install MMCV following the [official instructions](https://github.com/open-mmlab/mmcv).**
```shell
pip install mmcv-full==1.4.0 --upgrade --force-reinstall -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html
```

**5. Install mmdet and mmseg.**
```shell
pip install mmdet==2.14.0
pip install mmsegmentation==0.14.1
conda install ninja
```

**6. Install mmdet3d from source code.**
```shell
git clone https://github.com/open-mmlab/mmdetection3d.git
cd mmdetection3d
git checkout v0.17.1 # Other versions may not be compatible.
python -m pip install -v -e .
python setup.py install
```

**7. Install other dependencies.**
```shell
pip install iopath==0.1.9 
pip install timm==0.6.13
pip install typing-extensions==4.5.0
pip install pylint 
pip install ipython==8.12
pip install numpy==1.19.5 numba==0.48.0 
pip install matplotlib==3.5.2 
pip install pandas
pip install scikit-image==0.19.3 
pip install fvcore
pip install einops
pip install seaborn
pip install open3d-python
pip install pymcubes==0.1.4
pip install spconv-cu113
pip install gdown
pip install yapf==0.40.1
pip install setuptools==59.5.0
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git@v0.6'
```


**8. Clone BEVFormer.**
```
mkdir project
cd project
git clone https://github.com/fundamentalvision/BEVFormer.git
cd bevformer
mkdir ckpts

cd ckpts & wget https://github.com/zhiqi-li/storage/releases/download/v1.0/bevformer_r101_dcn_24ep.pth
```

**9. Install occupancy pooling.**
```shell
cd ..
git clone https://github.com/JeffWang987/OpenOccupancy.git
cd OpenOccupancy
export PYTHONPATH=“.”
python setup.py develop
```

**10. Install xvfb**
```bash 
conda install -c conda-forge xvfbwrapper
conda install xorg-x11-server-xvfb-conda-x86_64
# `find $CONDA_PREFIX -name Xvfb` should result in $CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/usr/bin/
export PATH=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/usr/bin/:$PATH
```