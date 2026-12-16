"""Video I/O helpers."""
import cv2
import numpy as np


def video_info(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info


def sample_frames(path: str, n: int) -> list[tuple[int, np.ndarray]]:
    """Return n evenly spaced (index, BGR frame) pairs across the whole video."""
    total = video_info(path)["frame_count"]
    indices = np.linspace(0, total - 1, n).round().astype(int)
    cap = cv2.VideoCapture(path)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Failed to read frame {idx}")
        frames.append((int(idx), frame))
    cap.release()
    return frames


class MotionReference:
    """ORB + RANSAC homography of any frame onto a fixed reference frame."""

    def __init__(self, ref_bgr: np.ndarray, n_features: int = 3000):
        self.orb = cv2.ORB_create(n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.kr, self.dr = self.orb.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
        h, w = ref_bgr.shape[:2]
        self.corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)

    def homography(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, int]:
        """(H frame->reference, max image-corner displacement px, RANSAC inliers)."""
        k, d = self.orb.detectAndCompute(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), None)
        m = self.bf.match(d, self.dr) if d is not None else []
        if len(m) < 8:
            raise RuntimeError("Too few feature matches to estimate camera motion")
        src = np.float32([k[x.queryIdx].pt for x in m])
        dst = np.float32([self.kr[x.trainIdx].pt for x in m])
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        disp = float(np.linalg.norm(cv2.perspectiveTransform(self.corners, H) - self.corners, axis=2).max())
        return H, disp, int(inl.sum())


def estimate_motion(frames: list[np.ndarray]) -> tuple[list[np.ndarray], list[float], list[int]]:
    """Homography of every frame onto frames[0] (ORB + RANSAC).

    Returns (homographies, max image-corner displacement in px, RANSAC inliers).
    """
    ref = MotionReference(frames[0])
    hs, disps, inliers = [np.eye(3)], [0.0], [len(ref.kr)]
    for f in frames[1:]:
        H, disp, inl = ref.homography(f)
        hs.append(H)
        disps.append(disp)
        inliers.append(inl)
    return hs, disps, inliers
