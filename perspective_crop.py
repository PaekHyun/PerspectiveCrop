# -*- coding: utf-8 -*-
"""
책 사진 원근 자르기 (PhotoScape X '원근 자르기' 자동화)
- 파일 선택 창에서 사진을 고르면 책 표지 4귀퉁이를 자동 검출해
  사다리꼴을 펴서 저장합니다.
- 기본: 선택한 파일 폴더 아래 "보정" 폴더를 만들어 결과를 저장합니다.
- --same-dir 옵션: 원본과 같은 폴더에 "파일명_보정.jpg" / "파일명_검출.jpg" 로 저장합니다.

실행: python perspective_crop.py [--same-dir]
필요: pip install opencv-python numpy
"""

import os
import glob
import sys

import cv2
import numpy as np


# ---------- 이미지 입출력 (한글 경로 대응) ----------

def load_image(path):
    """한글 경로도 읽히도록 imdecode 사용. \\?\\ 접두사는 역슬래시 경로에서만 유효."""
    path = os.path.abspath(path)  # 슬래시를 역슬래시로 정규화
    data = np.fromfile(r"\\?\\" + path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_image(path, img, quality=95):
    ext = os.path.splitext(path)[1]
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError(f"저장 실패: {path}")
    buf.tofile(r"\\?\\" + os.path.abspath(path))


# ---------- 책 4귀퉁이 검출 ----------

def robust_line(pts):
    """점들에 직선을 피팅하되 이상치(머리카락 등 방해물)를 제거하며 반복."""
    pts = np.array(pts, float)
    for _ in range(3):
        a, b = np.polyfit(pts[:, 0], pts[:, 1], 1)
        resid = np.abs(pts[:, 1] - (a * pts[:, 0] + b))
        keep = resid < max(3.0, 2.5 * np.median(resid))
        if keep.all():
            break
        pts = pts[keep]
    return np.polyfit(pts[:, 0], pts[:, 1], 1)


def isect(lx, ly):
    """x = a*y+b 직선과 y = a*x+b 직선의 교점."""
    a1, b1 = lx
    a2, b2 = ly
    y = (a2 * b1 + b2) / (1 - a1 * a2)
    return (a1 * y + b1, y)


def find_book_corners(img):
    """책(밝은 표지)의 4귀퉁이를 원본 해상도 좌표로 반환. 실패 시 None."""
    H, W = img.shape[:2]
    s = 1200 / W
    small = cv2.resize(img, (1200, int(H * s)))
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)

    # Otsu 이진화: 밝은 표지 vs 어두운 배경 분리
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 머리카락 등이 경계를 가르는 구멍 메우기
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    # 너무 작은 조각(배경 밝은 부분) 제거
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th)
    mask = np.zeros_like(th)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 3000:
            mask[lab == i] = 255

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()

    # 각 변의 경계점을 모아 직선으로 피팅
    L, R, T, B = [], [], [], []
    for y in range(y0, y1 + 1):
        row = np.where(mask[y] > 0)[0]
        if len(row):
            L.append((y, row.min()))
            R.append((y, row.max()))
    for x in range(x0, x1 + 1):
        col = np.where(mask[:, x] > 0)[0]
        if len(col):
            T.append((x, col.min()))
            B.append((x, col.max()))

    lx = robust_line(L)   # x = a*y + b (왼쪽 변)
    rx = robust_line(R)   # x = a*y + b (오른쪽 변)
    ty = robust_line(T)   # y = a*x + b (위 변)
    by = robust_line(B)   # y = a*x + b (아래 변)

    TL = isect(lx, ty)
    TR = isect(rx, ty)
    BR = isect(rx, by)
    BL = isect(lx, by)
    return np.array([TL, TR, BR, BL], np.float32) / s  # 원본 해상도 좌표로 환산


def warp_book(img, quad):
    """4귀퉁이 사다리꼴을 직사각형으로 펴기."""
    tl, tr, br, bl = quad
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    M = cv2.getPerspectiveTransform(
        quad.astype(np.float32),
        np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC)


# ---------- 메인 처리 ----------

def process_file(path, out_dir=None):
    """파일 하나 보정. (성공 여부, 메시지) 반환.
    out_dir: 결과 저장 폴더. None이면 원본과 같은 폴더."""
    base = os.path.splitext(path)[0]
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0])
    img = load_image(path)
    if img is None:
        return False, f"읽기 실패: {path}"

    quad = find_book_corners(img)
    if quad is None:
        return False, f"책 검출 실패: {os.path.basename(path)}"

    out = warp_book(img, quad)
    save_image(base + "_보정.jpg", out)

    # 검출 확인용 이미지 (사각형 표시)
    dbg = cv2.resize(img, (1200, int(img.shape[0] * 1200 / img.shape[1])))
    q = quad * 1200 / img.shape[1]
    cv2.polylines(dbg, [q.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 4)
    save_image(base + "_검출.jpg", dbg, 90)
    return True, f"{os.path.basename(path)} -> {out.shape[1]}x{out.shape[0]}"


def pick_files():
    """파일 열기 창(다중 선택). 취소하면 None."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        print("tkinter 를 사용할 수 없어 파일 선택 창을 열 수 없습니다.")
        return None
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    paths = filedialog.askopenfilenames(
        title="보정할 사진 선택 (여러 개 선택 가능)",
        filetypes=[("이미지", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("모든 파일", "*.*")],
    )
    root.destroy()
    return list(paths) if paths else None


def main():
    # --same-dir 옵션: 결과를 원본과 같은 폴더에 저장 (기본은 원본 폴더 아래 검출/보정 폴더)
    same_dir = "--same-dir" in sys.argv
    paths = pick_files()
    if not paths:
        print("선택한 파일이 없습니다. 종료합니다.")
        return

    src_dir = os.path.dirname(os.path.abspath(paths[0]))
    out_dir = None if same_dir else os.path.join(src_dir, "보정")
    if not same_dir:
        print(f"결과 저장 폴더: {out_dir}")

    ok_cnt = 0
    for p in paths:
        try:
            ok, msg = process_file(p, out_dir)
            print(("OK  " if ok else "FAIL") + "  " + msg)
            if ok:
                ok_cnt += 1
        except Exception as e:
            print(f"FAIL  {os.path.basename(p)}: {e}")

    if same_dir:
        print(f"\n완료: {ok_cnt}/{len(paths)} 장 보정됨. 결과는 원본 옆에 *_보정.jpg / *_검출.jpg")
    else:
        print(f"\n완료: {ok_cnt}/{len(paths)} 장 보정됨. 결과는 {out_dir} 폴더에 있습니다.")


if __name__ == "__main__":
    main()
