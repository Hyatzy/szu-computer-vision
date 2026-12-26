# 实验一　进阶图像拼接

[完整工程 ZIP](https://github.com/Hyatzy/szu-computer-vision/releases/download/labs-v2.0/lab01.zip) · [实验报告 PDF](https://github.com/Hyatzy/szu-computer-vision/blob/main/reports/01-panorama.pdf) · [全部实验](https://github.com/Hyatzy/szu-computer-vision/tree/main/labs)

如何判断一条跑道线是真的对齐了？我让同一部手机原地转身拍九张，再横移拍三张。代码先做特征匹配和旋转优化，再分别处理远景与地面。下图是横移组的柱面全景，地面做了单应修正，重叠区用动态规划选缝。

![横移组三张手机照片的最终拼接](输出/失败例/ours_cylindrical_fixseam.jpg)

## 复现

下载完整工程，解压进入 `lab01`。在 Python 3.12 的独立环境中运行下列命令。照片已按拍摄顺序编号，公开副本保留朝向与焦距，去掉了定位信息。

```bash
python -m pip install -r requirements.txt
python code/run_compare.py 原图/宽视角 --out 输出/宽视角
python code/run_compare.py 原图/失败例 --out 输出/失败例
python code/field_test.py
```

## 怎样核对改进

- `输出/失败例/metrics.json` 和宽视角目录的同名文件记录平差、投影和地面修正。`code/panorama_stitch` 使用[课程基础示例](https://github.com/hub-fover/Vision-Hu13/tree/main/lab-002)，保留原作者的 MIT 许可。
- [共同像素残差](输出/field/common.csv)将评价范围固定在修正前后都能测到光流的位置。以中图为参照，左右地面的中位残差分别从 143.59、115.10 降至 0.51、1.21 像素。
- [跑道边缘](输出/field/boundary.csv)不用光流读数。按列取红灰交界相对中图的纵向偏差，左侧 75 列的平均绝对偏差从 2.95 降至 0.57 像素，右侧 77 列从 0.77 降至 0.30。结果只覆盖能稳定取到交界的列。
- [接缝对照](输出/field/fusion.csv)固定接缝位置。窄带融合在本组上的跨缝灰度跳变小于四层多频带融合。把地面修正起点下移能保留部分立柱形状，却增加了过渡区的错位。因此保留原过渡位置和窄带融合。

![同一侧图局部，从上至下为原投影、标准修正、延后修正](输出/field/rail1.png)

原始投影、标准修正和延后修正自上而下排列。完整工程中的 `运行说明.md` 另列出匹配图、热图和运行参数。
