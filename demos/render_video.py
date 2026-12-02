import os
import sys
import argparse
import glob
import numpy as np
import cv2
import torch
import imageio.v2 as iio
from natsort import natsorted

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # demos/ -> repo root
PROJECT_ROOT = os.path.dirname(REPO_ROOT)  # 3d_project/ (holds logs/, outputs/, slurm/)
sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))
from ovggt.models.ovggt import OVGGT
from ovggt.utils.load_fn import load_and_preprocess_images
from ovggt.utils.pose_enc import pose_encoding_to_extri_intri


def get_image_paths(seq_path, interval=1):
    exts = ('*.png', '*.jpg', '*.jpeg')
    paths = []
    for e in exts:
        paths += glob.glob(os.path.join(seq_path, e))
    paths = natsorted(paths)
    paths = [p for p in paths if '.depth.' not in os.path.basename(p).lower()]
    paths = paths[::interval]
    return paths


@torch.no_grad()
def run_inference(model, img_paths, device, size=518):
    images = load_and_preprocess_images(img_paths).to(device)
    inputs = [{"img": img.unsqueeze(0)} for img in images]
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.amp.autocast('cuda', dtype=dtype):
        output = model.inference(inputs)
    res_keys = ['pts3d_in_other_view', 'conf', 'depth', 'depth_conf', 'camera_pose']
    raw = {k: torch.stack([r[k].squeeze(0) for r in output.ress]) for k in res_keys}
    pose_enc = raw['camera_pose']
    pose_enc_in = pose_enc.unsqueeze(0) if pose_enc.ndim == 2 else pose_enc
    ext, intr = pose_encoding_to_extri_intri(pose_enc_in, images.shape[-2:])
    return {
        "world_points": raw['pts3d_in_other_view'].cpu().numpy(),
        "conf": raw['conf'].cpu().numpy(),
        "images": images.permute(0, 2, 3, 1).cpu().numpy(),
        "extrinsic": ext.squeeze(0).cpu().numpy(),
        "intrinsic": intr.squeeze(0).cpu().numpy() if intr is not None else None,
    }


def project_points(pts3d, c2w, K, H, W):
    """Project 3D points to 2D using camera intrinsics/extrinsics."""
    w2c = np.linalg.inv(c2w)
    pts_h = np.concatenate([pts3d, np.ones((*pts3d.shape[:-1], 1))], axis=-1)
    pts_cam = (w2c @ pts_h[..., None]).squeeze(-1)[..., :3]
    pts_img = (K @ pts_cam[..., None]).squeeze(-1)
    pts_img = pts_img[..., :2] / (pts_img[..., 2:3] + 1e-8)
    depth = pts_cam[..., 2]
    return pts_img, depth


def render_frame(pts_list, colors_list, confs_list, c2w_list, K, H, W, conf_thresh=1.5, canvas_h=480, canvas_w=640):
    """Render accumulated point cloud onto a canvas via software rasterization."""
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    zbuffer = np.full((canvas_h, canvas_w), np.inf)

    if not pts_list:
        return canvas

    # Use last camera as viewpoint
    view_c2w = c2w_list[-1]

    for pts, colors, confs in zip(pts_list, colors_list, confs_list):
        N, H_pts, W_pts, _ = pts.shape
        for i in range(N):
            mask = confs[i] > conf_thresh
            p3d = pts[i][mask]
            col = colors[i][mask]
            if len(p3d) == 0:
                continue
            uv, depth = project_points(p3d, view_c2w, K, H_pts, W_pts)
            # Scale uv to canvas
            uv[:, 0] = uv[:, 0] / W_pts * canvas_w
            uv[:, 1] = uv[:, 1] / H_pts * canvas_h
            valid = (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < canvas_w) & \
                    (uv[:, 1] >= 0) & (uv[:, 1] < canvas_h)
            uv = uv[valid].astype(int)
            col_v = (col[valid] * 255).clip(0, 255).astype(np.uint8)
            dep_v = depth[valid]
            # Z-buffer
            for j in range(len(uv)):
                x, y = uv[j, 0], uv[j, 1]
                if dep_v[j] < zbuffer[y, x]:
                    zbuffer[y, x] = dep_v[j]
                    canvas[y, x] = col_v[j]
    return canvas


def make_video(data, output_path, conf_thresh=1.5, fps=10):
    N = data['world_points'].shape[0]
    H_img, W_img = data['images'].shape[1:3]

    # Build c2w list
    w2c = np.eye(4, dtype=np.float32)[None].repeat(N, 0)
    w2c[:, :3, :] = data['extrinsic']
    c2w = np.linalg.inv(w2c)

    # Intrinsics
    if data['intrinsic'] is not None:
        K0 = data['intrinsic'][0]
    else:
        K0 = np.array([[W_img/2, 0, W_img/2],
                       [0, W_img/2, H_img/2],
                       [0, 0, 1]], dtype=np.float32)

    canvas_h, canvas_w = 480, 640
    out_w = canvas_w + W_img

    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, canvas_h))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, canvas_h))

    pts_acc, col_acc, conf_acc = [], [], []

    print(f"Rendering {N} frames...")
    for i in range(N):
        pts_acc.append(data['world_points'][i:i+1])
        col_acc.append(data['images'][i:i+1])
        conf_acc.append(data['conf'][i:i+1])

        # Render 3D view
        scene_img = render_frame(pts_acc, col_acc, conf_acc,
                                  [c2w[j] for j in range(i+1)],
                                  K0, H_img, W_img,
                                  conf_thresh, canvas_h, canvas_w)

        # RGB input frame (resize to canvas_h)
        rgb = (data['images'][i] * 255).clip(0, 255).astype(np.uint8)
        rgb_resized = cv2.resize(rgb, (W_img, canvas_h))

        # Side-by-side: RGB | 3D reconstruction
        combined = np.concatenate([rgb_resized, scene_img], axis=1)

        # Add frame counter text
        cv2.putText(combined, f"Frame {i+1}/{N}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(combined, "Input RGB", (10, canvas_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(combined, "3D Reconstruction (growing)", (W_img + 10, canvas_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # cv2 uses BGR
        writer.write(cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
        if i % 10 == 0:
            print(f"  Frame {i+1}/{N}")

    writer.release()
    size = os.path.getsize(output_path) if os.path.exists(output_path) else 0
    print(f"Video saved: {output_path} ({size/1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_path", required=True)
    parser.add_argument("--ckpt", default=os.environ.get("OVGGT_CKPT", os.path.join(REPO_ROOT, "..", "..", "ckpt", "checkpoints.pth")))
    parser.add_argument("--output", default=os.path.join(PROJECT_ROOT, "outputs", "demo", "reconstruction.mp4"))
    parser.add_argument("--frame_interval", type=int, default=5)
    parser.add_argument("--conf_thresh", type=float, default=1.5)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int, default=518)
    args = parser.parse_args()

    print(f"Loading images from {args.seq_path}...")
    img_paths = get_image_paths(args.seq_path, args.frame_interval)
    print(f"Found {len(img_paths)} images (every {args.frame_interval} frames)")

    print("Loading model...")
    model = OVGGT().to(args.device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt, strict=True)
    del ckpt
    model.eval()

    print("Running inference...")
    data = run_inference(model, img_paths, args.device, args.size)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    make_video(data, args.output, args.conf_thresh, args.fps)


if __name__ == "__main__":
    main()
