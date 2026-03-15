[Kindling the Darkness: a Practical Low-light Image Enhancer](http://doi.acm.org/10.1145/3343031.3350926)

[KinD++](https://github.com/zhangyhuaee/KinD_plus)

---

1、准备环境

```
conda create -n kind python=3.9 -y
conda activate kind

pip install tensorflow==2.10.0 numpy==1.26.4 tensorflow-estimator==2.10.0 tf_slim pillow scipy scikit-image -i https://pypi.tuna.tsinghua.edu.cn/simple

# pip install piq torch -i https://pypi.tuna.tsinghua.edu.cn/simple # 计算NIQE
```

2、下载数据集

- LOLdataset：[google drive](https://drive.google.com/open?id=1-MaOVG7ylOkmGv1K4HWWcrai01i_FeDK)，对原始 LOL 数据集进行了重新整理，并添加了几张全黑图像，以改善分解效果和恢复效果
- 训练数据对：./LOLdataset/our485/
- 评估数据对：./test/eval15/

3、测试

- 训练权重[google drive](https://drive.google.com/open?id=1-ljWntl7FExf6BSQtl5Mz3rMGWgnXDz4)
- evaluate.py：手工固定ratio=5.0，任意低照图增强（无 GT），PSNR、SSIM无意义（亮度不对齐）
- evaluate_LOLdataset.py： 从 GT 自动计算，LOL 数据集定量测评，PSNR、SSIM有意义（亮度对齐 GT）

```shell
# evalute.py测试/test中的三张图片，最终结果在result/test
python evaluate.py
```
<img src="img/README_img/image-20260315210047747.png" alt="image-20260315210047747" style="zoom:67%;" />

```
# evalute.py测试/test/eval15中的15对图片，最终结果在result/LOLdataset_eval15
python evaluate_LOLdataset.py
```

<img src="img/README_img/image-20260315211935073.png" alt="image-20260315211935073" style="zoom:80%;" />

指标：原仓库没有提供，AI生成的

- PSNR和SSIM都是调包计算，和原论文相同
- LOE和LOEref是AI生成的，论文公式一致，但是由于实现细节（降采样、亮度选择、像素数）不同，jie'guo和原论文相差较大

```
python compute_metrics.py
```

<img src="img/README_img/image-20260315221315840.png" alt="image-20260315221315840" style="zoom:80%;" />

4、训练

```shell
python decomposition_net_train.py
python adjustment_net_train.py
python reflectance_restoration_net_train.py
```
You can also evaluate on the LOLdataset, just run
```shell
python evaluate_LOLdataset.py
```


# 项目结构

model.py：定义三个子网络结构

- DecomNet_simple：分解输入图像为反射分量 R 和光照分量 I
- Restoration_net：修复反射图
- Illumination_adjust_net：按比例调节光照图

utils.py：数据增强、图像读取和归一化、梯度算子、SSIM、保存可视化结果

测试

- evaluate.py：对任意低照图做增强并输出结果图，输入目录是 test，输出目录是 results/test
- evaluate_LOLdataset.py：对 LOL 的配对测试集做增强，输出到 results/LOLdataset_eval15

训练

- decomposition_net_train.py：训练分解网络 DecomNet
- adjustment_net_train.py：训练光照调整网络
- reflectance_restoration_net_train.py：训练反射恢复网络

test：evalute.py测试的三张图片，最终结果在result/test
