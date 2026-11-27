"""从随包评分表重绘正文四图。中间表写入临时目录。"""
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import summarize_injections


def redraw(output):
    code = Path(__file__).resolve().parent
    tables = code.parent / "数据/注入统计"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        work = Path(temp)
        inputs = work / "注入统计"
        inputs.mkdir()
        for name in ("360副本评分.csv", "逐事件误差与坐标.csv.gz", "首炉注入案例.csv"):
            copy2(tables / name, inputs)
        summarize_injections.TABLE = inputs
        summarize_injections.FIG = work
        cell, byheat, avg, events = summarize_injections.collect(from_tables=True)
        summarize_injections.paired(byheat, avg)
        summarize_injections.heatmaps(cell, events)
        summarize_injections.local()
        for name in ("01_逐炉配对差值.png", "02_增量召回热图.png",
                     "03_盲修复热图.png", "06_首炉注入谱线与残差.png"):
            copy2(work / name, output)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="重绘文件的输出目录")
    redraw(parser.parse_args().output)
