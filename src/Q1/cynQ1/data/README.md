把官方 B 题 Data.7z 放到本目录。在工程根目录运行 python scripts/prepare.py --source data/Data.7z 和 python scripts/reconstruct.py 即可生成十炉完整曲面。

从原始数据复现时，把补发的“附件1.炉号-6B03205.xlsb”与英文原包 Data.7z 一同放入 data/。程序将优先使用补充簿，并校验其内容摘要。
