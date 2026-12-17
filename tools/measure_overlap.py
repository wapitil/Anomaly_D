"""第一趟前15秒，只读原图；位移正方向为图像右、下。"""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path('/tmp/trip_photos_20261215_0847/1')
FPS = 3.37
W, H = 1800, 915
S = 144


def read(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None or im.shape != (1080, 1920):
        return None
    roi = im[105:1020, 60:1860].astype(np.float32)
    return roi - cv2.GaussianBlur(roi, (0, 0), 5)


def locate(image, block):
    if block.std() < 2:
        return None
    scores = cv2.matchTemplate(image, block, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    if peak < 0.60:
        return None
    scores[max(0, y-8):y+9, max(0, x-8):x+9] = -1
    if peak - scores.max() < 0.08:
        return None
    return x, y, peak


def measure(a, b):
    hits = []
    for y in (36, 270, 501, 735):
        for x in (36, 432, 828, 1224, 1620):
            f = locate(b, a[y:y+S, x:x+S])
            if f is None:
                continue
            u, v, score = f
            r = locate(a, b[v:v+S, u:u+S])
            if r and np.hypot(r[0]-x, r[1]-y) <= 2:
                hits.append((u-x, v-y, min(score, r[2]), x, y))
    if len(hits) < 4:
        return None, f'双向合格块不足 {len(hits)}/20'
    data = np.array(hits)
    d = data[:, :2]
    near = np.linalg.norm(d[:, None] - d[None, :], axis=2) <= 5
    group = data[near[near.sum(axis=1).argmax()]]
    info = f'一致/双向/总块={len(group)}/{len(data)}/20'
    if len(group) < max(4, 0.7 * len(data)):
        return None, '位移分散 ' + info
    if np.ptp(group[:, 3]) < 396 or np.ptp(group[:, 4]) < 230:
        return None, '空间分布不足 ' + info
    dx, dy, ncc = np.median(group[:, :3], axis=0)
    return np.array([dx, dy]), f'{info} NCC中位={ncc:.3f}'


def overlap(delta):
    return np.maximum(0, 1 - abs(delta) / [W, H]).prod()


def main():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    frames = sorted((float(p.name[:-5]), p) for p in ROOT.glob('[01][0-9].[0-9][0-9][0-9]s.jpg')
                    if float(p.name[:-5]) < 15)
    if len(frames) < 2:
        raise SystemExit('前15秒原图不足')
    t, path = frames[0]
    a = read(path)
    estimates = []
    print('图像位移单位px，右下为正；按局部匀速平移推算面积重叠')
    for end, path in frames[1:]:
        b = read(path)
        dt = end - t
        label = f'{t:.3f}->{end:.3f}s dt={dt:.3f}s'
        if a is None or b is None or dt <= 0:
            print(label, '无效图像或时间')
        else:
            d, info = measure(a, b)
            if d is None:
                print(label, '低置信，跳过', info)
            else:
                projected = d / (dt * FPS)
                ratio = overlap(projected)
                estimates.append(ratio)
                gap = np.maximum(0, abs(projected) - [W, H])
                print(label, info, f'dx={d[0]:+.1f} dy={d[1]:+.1f} 原间隔={overlap(d):.1%}',
                      f'{FPS}FPS位移=({projected[0]:+.1f},{projected[1]:+.1f})',
                      f'重叠={ratio:.1%} 横纵缺口=({gap[0]:.1f},{gap[1]:.1f})')
        t, a = end, b
    total = len(frames) - 1
    print(f'有效={len(estimates)}/{total} 失败={total-len(estimates)}；失败段覆盖未知')
    if estimates:
        low, p10, mid = np.percentile(estimates, [0, 10, 50])
        print(f'仅有效对：{FPS}FPS面积重叠 最低={low:.1%} P10={p10:.1%} 中位={mid:.1%}')
    if len(estimates) < 0.8 * total:
        print('有效率不足80%，整体低置信；大位移可能更易失配')


if __name__ == '__main__':
    main()
