
# Prepare nuScenes-Occupancy

Add `mkdir data` in project folder so current structure looks like
```
project
├── OpenOccupancy
├── BevFormer
├── data
```

## Download nuScenes v1.0-mini and lidarseg [Here](https://www.nuscenes.org/tutorials/nuscenes_lidarseg_panoptic_tutorial.html)

```
project
├── data/
│   ├── nuscenes/
│   │   ├── maps/
│   │   ├── samples/
│   │   ├── sweeps/
│   │   ├── lidarseg/
│   │   ├── v1.0-mini/
```


## Download CAN bus expansion [HERE](https://www.nuscenes.org/download)

Create an account and then download can_bus.zip
```
cd ./data/nuscenes
unzip can_bus.zip 
```

## Generate pkl files for v1.0-mini

```bash
cd ./BevFormer
python tools/create_data.py nuscenes --root-path ./../data/nuscenes --out-dir ./../data/nuscenes --extra-tag nuscenes --version v1.0 --canbus ./../data --version v1.0-mini
```

**Folder structure:**
```
OpenOccupancy
├── data/
│   ├── nuscenes/
│   │   ├── can_bus/
│   │   ├── maps/
│   │   ├── samples/
│   │   ├── sweeps/
│   │   ├── lidarseg/
│   │   ├── v1.0-mini/
│   │   ├── nuscenes_occ_infos_train.pkl
│   │   ├── nuscenes_occ_infos_val.pkl
```

## Pre-compute depth map for fast training (depth-aware view transform module, same logic as [BEVDepth](https://github.com/Megvii-BaseDetection/BEVDepth)):
```
cd ../OpenOccupancy
python ./tools/gen_data/gen_depth_gt.py
```
**Folder structure:**
```
OpenOccupancy
├── data/
│   ├── nuscenes/
│   ├── depth_gt/
```

## Download and unzip our annotation for nuScenes-Occupancy:

| Subset | Google Drive <img src="https://ssl.gstatic.com/docs/doclist/images/drive_2022q3_32dp.png" alt="Google Drive" width="18"/> | Baidu Cloud <img src="https://nd-static.bdstatic.com/m-static/v20-main/favicon-main.ico" alt="Baidu Yun" width="18"/> | Size |
| :---: | :---: | :---: | :---: |
| trainval-v0.1 | [link](https://drive.google.com/file/d/1vTbgddMzUN6nLyWSsCZMb9KwihS7nPoH/view?usp=sharing) | [link](https://pan.baidu.com/s/1Wu1EYa7vrh8KS8VPTIny5Q) (code:25ue) | approx. 5G |

```bash
gdown https://drive.google.com/uc?id=1vTbgddMzUN6nLyWSsCZMb9KwihS7nPoH
mv nuScenes-Occupancy-v0.1.7z ./project/data
cd ./data
7za x nuScenes-Occupancy-v0.1.7z
mv nuScenes-Occupancy-v0.1 nuScenes-Occupancy
```

**Folder structure:**
```
OpenOccupancy
├── data/
│   ├── nuscenes/
│   ├── depth_gt/
│   ├── nuScenes-Occupancy/

```

# Basic information of nuScenes-Occupancy

<div align="center">
  
| Type |  Info |
| :----: | :----: |
| train           | 28,130 frames |
| val             | 6,019 frames |
| cameras         | 6 |
| voxel size      | 0.2m |
| range           | [-51.2m, -51.2m, -5m, 51.2m, 51.2m, 3m]|
| volume size     | [512, 512, 40]|
| classes         | 0 - 16 (see bellow) |
  
</div>

<div align="center">

| Label |  Category |
| :----: | :----: |
| 0*      | noise |
| 1      | barrier |
| 2      | bicycle |
| 3      | bus |
| 4      | car |
| 5      | construction |
| 6      | motorcycle  |
| 7      | pedestrian  |
| 8      | trafficcone  |
| 9      | trailer  |
| 10      | truck  |
| 11      | driveable_surface  |
| 12      | other  |
| 13      | sidewalk  |
| 14      | terrain  |
| 15      | mannade  |
| 16      | vegetation  |

</div>

*Note that we ignore **noise**, and set **empty** as label 0 in the training phase.


