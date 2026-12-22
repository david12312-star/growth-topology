# Growth Topology

受骨生长与骨折愈合启发的二维结构拓扑演化方法，并附 SIMP 变密度法对照代码。

![evolution](docs/evolution.png)

闲置材料逐步流失；受力大处和断口附近以“晶核 + 多方向突起”的方式长出新材料，新材料由柔到硬逐渐成熟。结构在随机冲击下发生屈曲和断裂，又在断口处重新长回，最终在损伤与修复之间达到动态平衡。演化过程的平均帧给出长期稳定的传力骨架。

![timeline](docs/timeline.png)

## SIMP 对照

`simp/top88.py` 是 Andreassen 等 (2011) 88 行代码的 Python 版本，MBB 梁，支持灵敏度过滤和密度过滤。

![simp](docs/simp_mbb.png)

```bash
python simp/top88.py 150 50 0.5 6 2   # nelx nely volfrac rmin ft
```

## 目录

| 路径 | 内容 |
|---|---|
| `growth_topo_simple.py` | 生长拓扑主程序（有限元、信号场、生长与流失、冲击、断裂、屈曲、平均帧） |
| `config.example.py` | 参数模板 |
| `simp/top88.py` | SIMP 最小柔度拓扑优化 |
| `make_figures.py` | 生成本页插图 |

## 参数说明

标定后的模型参数暂不公开，仓库中只提供参数名模板 `config.example.py`。运行生长程序需要自行复制为 `config.py` 并填写参数。

## 环境

```bash
pip install -r requirements.txt
```
