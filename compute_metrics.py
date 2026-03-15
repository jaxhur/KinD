# coding: utf-8
"""
计算低照度图像增强的常用图像质量指标
用法:
    # 评测 evaluate_LOLdataset.py 的输出
    python compute_metrics.py

    # 自定义路径
    python compute_metrics.py \
        --enhanced ./results/LOLdataset_eval15 \
        --gt       ./test/eval15/high \
        --low      ./test/eval15/low

指标说明
--------
PSNR   峰值信噪比 (dB), 越高越好
SSIM   结构相似度 [0,1], 越高越好
LOE    光亮度顺序误差, 越低越好 —— 衡量增强是否破坏原图亮度顺序
LOEref 参考型 LOE, 越低越好 —— 衡量增强结果与 GT 亮度顺序差异
NIQE   无参考自然图像质量评估, 越低越好 (需安装 piq)
"""
from __future__ import print_function

import os
import glob
import argparse
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity  as _ssim

try:
    _BICUBIC = Image.Resampling.BICUBIC
except AttributeError:
    _BICUBIC = getattr(Image, 'BICUBIC', 3)


# ─────────────────────────────────────────────────────────────────────────────
# 辅助函数
# ─────────────────────────────────────────────────────────────────────────────

def load_img(path):
    """读取图像, 返回 uint8 numpy 数组 [H, W, 3]"""
    return np.array(Image.open(path).convert('RGB'), dtype=np.uint8)


def resize_to_match(img, ref):
    """若 img 尺寸与 ref 不同, 双三次插值对齐"""
    if img.shape[:2] != ref.shape[:2]:
        img = np.array(
            Image.fromarray(img).resize(
                (ref.shape[1], ref.shape[0]), _BICUBIC))
    return img


def max_channel_lum(img):
    """最大通道亮度 (原始 LOE 论文所用)"""
    return img.max(axis=2).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 指标计算
# ─────────────────────────────────────────────────────────────────────────────

def calc_psnr(img_enhanced, img_gt):
    """
    PSNR = 10 * log10(255^2 / MSE)
    img_enhanced, img_gt: uint8 [H, W, 3]
    """
    return _psnr(img_gt, img_enhanced, data_range=255)


def calc_ssim(img_enhanced, img_gt):
    """
    SSIM 衡量亮度/对比度/结构三方面相似性
    取值范围 [0, 1], 越高越好
    """
    return _ssim(img_gt, img_enhanced, data_range=255, channel_axis=2)


def _downsample_lum_for_loe(lum, loe_mode='resize', loe_size=100, n_sample=200):
    """
    将亮度图降采样到 LOE 计算所用网格。

    loe_mode='resize': 统一缩放到 loe_size x loe_size (推荐, 可比性更好)
    loe_mode='stride': 按步长抽样 (兼容旧实现)
    """
    if loe_mode == 'resize':
        if loe_size <= 1:
            raise ValueError('loe_size 必须大于 1')
        lum_uint8 = np.clip(lum, 0, 255).astype(np.uint8)
        lum_ds = np.array(
            Image.fromarray(lum_uint8).resize((loe_size, loe_size), _BICUBIC),
            dtype=np.float32
        )
        return lum_ds.ravel()

    if loe_mode == 'stride':
        if n_sample <= 0:
            raise ValueError('n_sample 必须为正整数')
        h, w = lum.shape
        sh = max(1, h // n_sample)
        sw = max(1, w // n_sample)
        return lum[::sh, ::sw].ravel()

    raise ValueError("loe_mode 必须是 'resize' 或 'stride'")


def calc_loe(img_a, img_b, loe_mode='resize', loe_size=100, n_sample=200):
    """
    Lightness Order Error (LOE)
    原始论文: "Naturalness Preserved Enhancement Algorithm for
               Non-Uniform Illumination Images", TIP 2013

    公式:
        LOE = (1/N) * Σ_x RD(x)
        RD(x) = Σ_y [ U(L_a(x) >= L_a(y))  XOR  U(L_b(x) >= L_b(y)) ]
        U 为 Heaviside 阶跃函数 (≥0 为 1, 否则为 0)

    参数:
        img_a   参考/原始图, uint8 [H, W, 3]
        img_b   对比/增强图, uint8 [H, W, 3]
        loe_mode  'resize' 或 'stride'
        loe_size  当 loe_mode='resize' 时, 统一缩放边长
        n_sample  当 loe_mode='stride' 时, 抽样密度参数

    LOE 越低表示亮度顺序保持越好
    """
    La = max_channel_lum(img_a)
    Lb = max_channel_lum(img_b)

    La = _downsample_lum_for_loe(La, loe_mode=loe_mode, loe_size=loe_size, n_sample=n_sample)
    Lb = _downsample_lum_for_loe(Lb, loe_mode=loe_mode, loe_size=loe_size, n_sample=n_sample)

    # 构建顺序矩阵 U: U[i,j] = 1 if L[i] >= L[j]
    Ua = (La[:, None] >= La[None, :])   # [N, N] bool
    Ub = (Lb[:, None] >= Lb[None, :])   # [N, N] bool

    # XOR 后按行求和 (RD), 再求均值
    loe = float(np.mean(np.sum(Ua ^ Ub, axis=1)))
    return loe


def calc_loe_ref(img_enhanced, img_gt, loe_mode='resize', loe_size=100, n_sample=200):
    """
    LOEref: 参考型 LOE
    用 GT (参考图) 代替原始低照图, 衡量增强结果与 GT 之间的亮度顺序差异
    越低表示增强结果的亮度顺序越接近 GT
    """
    return calc_loe(
        img_gt,
        img_enhanced,
        loe_mode=loe_mode,
        loe_size=loe_size,
        n_sample=n_sample,
    )


def calc_niqe(img_uint8):
    """
    NIQE: 无参考质量评估指标 (Natural Image Quality Evaluator)
    基于自然图像统计模型, 不需要参考图
    越低表示图像质量越接近自然清晰图像

    优先使用 piq (兼容老/新 API), 失败时尝试 pyiqa。
    未安装可用库时返回 None。
    """
    try:
        import torch
    except ImportError:
        return None

    t = torch.from_numpy(
        img_uint8.transpose(2, 0, 1)
    ).unsqueeze(0).float() / 255.0

    # 1) Try PIQ first (function API in some versions).
    try:
        import piq
        niqe_fn = getattr(piq, 'niqe', None)
        if callable(niqe_fn):
            return float(niqe_fn(t, data_range=1.0).item())
        niqe_cls = getattr(piq, 'NIQE', None)
        if niqe_cls is not None:
            metric = niqe_cls()
            return float(metric(t).item())
    except Exception:
        pass

    # 2) Fallback to pyiqa if PIQ NIQE is unavailable.
    try:
        import pyiqa
        metric = pyiqa.create_metric('niqe', device='cpu')
        return float(metric(t).item())
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='计算 PSNR / SSIM / LOE / LOEref / NIQE')
    parser.add_argument(
        '--enhanced', default='./results/LOLdataset_eval15',
        help='增强结果目录 (evaluate_LOLdataset.py 的输出, *_kindle.png)')
    parser.add_argument(
        '--gt', default='./test/eval15/high',
        help='GT 高质量图目录')
    parser.add_argument(
        '--low', default='./test/eval15/low',
        help='原始低照图目录 (用于计算 LOE)')
    parser.add_argument(
        '--n_sample', type=int, default=200,
        help='仅在 --loe_mode stride 时生效: 步长抽样密度参数')
    parser.add_argument(
        '--loe_mode', choices=['resize', 'stride'], default='resize',
        help='LOE 降采样协议: resize=固定分辨率(推荐), stride=兼容旧实现')
    parser.add_argument(
        '--loe_size', type=int, default=100,
        help='仅在 --loe_mode resize 时生效: 固定分辨率边长')
    args = parser.parse_args()

    if args.loe_mode == 'resize' and args.loe_size <= 1:
        raise ValueError('--loe_size 必须大于 1')
    if args.loe_mode == 'stride' and args.n_sample <= 0:
        raise ValueError('--n_sample 必须为正整数')

    enhanced_paths = sorted(glob.glob(os.path.join(args.enhanced, '*.png')))
    if not enhanced_paths:
        print(f'[错误] 在 {args.enhanced} 中未找到任何 .png 文件')
        print('请先运行 python evaluate_LOLdataset.py 生成增强结果')
        return

    # 探测 NIQE 是否可用
    niqe_ok = calc_niqe(np.zeros((16, 16, 3), dtype=np.uint8)) is not None

    # 打印表头
    col = 32
    hdr = f'{"Image":<{col}} {"PSNR(↑)":>9} {"SSIM(↑)":>9} {"LOE(↓)":>9} {"LOEref(↓)":>10}'
    if niqe_ok:
        hdr += f' {"NIQE(↓)":>9}'
    print(hdr)
    print('─' * len(hdr))
    if args.loe_mode == 'resize':
        print(f'[LOE协议] mode=resize, grid={args.loe_size}x{args.loe_size}')
    else:
        print(f'[LOE协议] mode=stride, n_sample={args.n_sample}')

    psnr_all, ssim_all, loe_all, loer_all, niqe_all = [], [], [], [], []

    for enh_path in enhanced_paths:
        raw_name = os.path.basename(enh_path).replace('_kindle.png', '')

        # 匹配 GT & low 文件 (支持 .png / .jpg / .bmp)
        gt_cands  = sorted(glob.glob(os.path.join(args.gt,  raw_name + '.*')))
        low_cands = sorted(glob.glob(os.path.join(args.low, raw_name + '.*')))

        if not gt_cands:
            print(f'  [跳过] 找不到 {raw_name} 对应的 GT 文件')
            continue

        enh = load_img(enh_path)
        gt  = load_img(gt_cands[0])
        enh = resize_to_match(enh, gt)

        p  = calc_psnr(enh, gt)
        s  = calc_ssim(enh, gt)
        lr = calc_loe_ref(
            enh,
            gt,
            loe_mode=args.loe_mode,
            loe_size=args.loe_size,
            n_sample=args.n_sample,
        )

        if low_cands:
            low = resize_to_match(load_img(low_cands[0]), gt)
            l = calc_loe(
                low,
                enh,
                loe_mode=args.loe_mode,
                loe_size=args.loe_size,
                n_sample=args.n_sample,
            )
        else:
            l = float('nan')

        row = (f'{raw_name:<{col}} {p:>9.4f} {s:>9.4f} '
               f'{l:>9.2f} {lr:>10.2f}')

        if niqe_ok:
            nv = calc_niqe(enh)
            if nv is not None:
                row += f' {nv:>9.4f}'
                niqe_all.append(nv)
            else:
                row += f' {"err":>9}'
        print(row)

        psnr_all.append(p)
        ssim_all.append(s)
        loe_all.append(l)
        loer_all.append(lr)

    # 均值汇总
    if psnr_all:
        print('─' * len(hdr))
        mean_row = (f'{"Mean":<{col}} {np.mean(psnr_all):>9.4f} {np.mean(ssim_all):>9.4f} '
                    f'{np.nanmean(loe_all):>9.2f} {np.mean(loer_all):>10.2f}')
        if niqe_ok and niqe_all:
            mean_row += f' {np.mean(niqe_all):>9.4f}'
        elif niqe_ok:
            mean_row += f' {"N/A":>9}'
        print(mean_row)

    if not niqe_ok:
        print('\n[提示] NIQE 未计算。可安装以下任一方案:')
        print('  1) pip install piq torch   (部分版本无 niqe 接口)')
        print('  2) pip install pyiqa torch')


if __name__ == '__main__':
    main()
