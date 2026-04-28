#!/usr/bin/env python3
"""生成 11 张测试图（PPM），与 demo_config.yaml 内参一致。

- 真实针孔：相机在 (tx,0,0)、姿态 I，射线 (xn,yn,1) 与波纹面相交后上色。
- 波纹解除严格共面退化；哈希微纹理减轻周期混叠。
- 默认写出 **gt_pixel_tracks.txt**。存在时 image_seq_to_pointcloud **跳过 LK**，可得到稠密、低重投影点云。
  删除该文件则走纯 LK；程序会将重投影阈值自动放宽（见可执行文件说明）。`--no_gt_tracks` 生成时不写此文件。

依赖：NumPy。
"""
import argparse
import os

import numpy as np


def ray_depth(tx, xn, yn, pz, rip, iters=14):
    """与渲染相同的 t 迭代。"""
    t = np.full_like(xn, float(pz), dtype=np.float64)
    for _ in range(iters):
        t = pz + rip * np.sin(tx + t * xn) * np.cos(t * yn)
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--w", type=int, default=752)
    p.add_argument("--h", type=int, default=480)
    p.add_argument("--fx", type=float, default=460.0)
    p.add_argument("--fy", type=float, default=460.0)
    p.add_argument("--cx", type=float, default=376.0)
    p.add_argument("--cy", type=float, default=240.0)
    p.add_argument("--plane_z", type=float, default=5.0)
    p.add_argument("--ripple_amp", type=float, default=0.02)
    p.add_argument("--cell_m", type=float, default=0.07)
    p.add_argument("--step_m", type=float, default=0.028)
    p.add_argument("--gt_step", type=int, default=28, help="GT 网格像素步长（越小点越多）")
    p.add_argument("--no_gt_tracks", action="store_true", help="不写 gt_pixel_tracks.txt")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    w, h = args.w, args.h
    fx, fy, cx, cy = args.fx, args.fy, args.cx, args.cy
    pz = args.plane_z
    rip = args.ripple_amp
    num_fr = 11

    uu = np.arange(w, dtype=np.float64)
    vv = np.arange(h, dtype=np.float64)
    xn = (uu[np.newaxis, :] - cx) / fx
    yn = (vv[:, np.newaxis] - cy) / fy

    # --- 世界点：由第 0 帧像素网格反投（与首帧渲染共用同一曲面模型）---
    world_pts = []
    tx0 = 0.0
    for v in range(args.gt_step // 2, h - args.gt_step // 2, args.gt_step):
        for u in range(args.gt_step // 2, w - args.gt_step // 2, args.gt_step):
            x = (u - cx) / fx
            y = (v - cy) / fy
            t = float(pz)
            for _ in range(14):
                t = pz + rip * np.sin(tx0 + t * x) * np.cos(t * y)
            world_pts.append((tx0 + t * x, t * y, t))

    nf = len(world_pts)
    tracks = [[(0.0, 0.0) for _ in range(num_fr)] for _ in range(nf)]
    for fi in range(num_fr):
        tx = fi * args.step_m
        for k, (px_w, py_w, pz_w) in enumerate(world_pts):
            x_c = px_w - tx
            z_c = pz_w
            y_c = py_w
            if z_c < 1e-9:
                u_p, v_p = -1.0, -1.0
            else:
                u_p = fx * (x_c / z_c) + cx
                v_p = fy * (y_c / z_c) + cy
            tracks[k][fi] = (u_p, v_p)

    valid_tracks = []
    for tr in tracks:
        ok = len(tr) == num_fr
        for u, v in tr:
            if not ok:
                break
            if u < 1 or v < 1 or u >= w - 1 or v >= h - 1:
                ok = False
        if ok:
            valid_tracks.append(tr)

    if not args.no_gt_tracks and valid_tracks:
        gt_path = os.path.join(args.out_dir, "gt_pixel_tracks.txt")
        with open(gt_path, "w") as gf:
            gf.write(f"{num_fr} {len(valid_tracks)}\n")
            for tr in valid_tracks:
                parts = []
                for u, v in tr:
                    parts.append(f"{u:.6f} {v:.6f}")
                gf.write(" ".join(parts) + "\n")
        print("wrote", gt_path, "with", len(valid_tracks), "tracks")

    for i in range(num_fr):
        tx = i * args.step_m
        t = ray_depth(tx, xn, yn, pz, rip)
        px = tx + t * xn
        py = t * yn

        ci = np.floor(px / args.cell_m) + np.floor(py / args.cell_m)
        g = np.where(ci % 2 == 0, np.uint8(255), np.uint8(30))
        ix = np.floor(px * 120.0).astype(np.int64)
        iy = np.floor(py * 120.0).astype(np.int64)
        hid = (np.bitwise_xor(np.bitwise_xor(ix * 1315423911, iy * 2654435761), ix + iy)) % 41 - 20
        g = np.clip(g.astype(np.int32) + hid, 0, 255).astype(np.uint8)
        rgb = np.stack([g, g, g], axis=-1)

        path = os.path.join(args.out_dir, f"{i:02d}.ppm")
        with open(path, "wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode())
            f.write(rgb.tobytes())
    print("wrote 11 pinhole images to", args.out_dir)
    if not args.no_gt_tracks:
        print("hint: demo_config.yaml pointcloud_gt_pure_tx_step_m should match --step_m (default 0.028)")


if __name__ == "__main__":
    main()
