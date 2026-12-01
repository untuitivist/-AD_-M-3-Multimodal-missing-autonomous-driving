# 数据准备

实验脚本默认从仓库根目录下的 `data/raw/nuScenes` 读取 nuScenes Trainval。下载元数据和所需的传感器文件，并按以下结构解压。传感器文件在 `samples/` 和 `sweeps/` 中的相对路径应与 `sample_data.json` 一致。

```text
data/raw/nuScenes/
└── data/
    ├── v1.0-trainval/
    │   ├── sample.json
    │   ├── sample_data.json
    │   └── … 其他 Trainval 元数据
    ├── samples/
    └── sweeps/
```

[nuScenes 官方下载](https://www.nuscenes.org/download)

`data/interim/`、`data/processed/` 和 `data/external/` 可用于存放中间数据、预处理数据和补充数据。这些目录按需创建，数据文件由 Git 忽略。
