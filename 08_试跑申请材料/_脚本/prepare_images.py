"""Prepare deck images: erase dashcam OSD text (plate/time/speed/ADAS/GPS),
crop raw frames, and cut regions out of the enterprise PDF.

usage: python -I prepare_images.py <project_dir> <enterprise_pdf> <out_dir>
"""
import os
import sys

import cv2
import fitz
import numpy as np

proj, pdf_path, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
rec = os.path.join(proj, "07_整理记录", "普通与快速模式配对实测_v0.29.0_20261120")

# OSD boxes on the 1280x720 dashcam frames (x0, y0, x1, y1)
OSD_A = [(0, 26, 142, 70), (418, 14, 748, 60), (1076, 4, 1202, 50),
         (1076, 84, 1168, 126), (0, 646, 438, 692)]
OSD_B = OSD_A + [(0, 288, 128, 332)]          # 云E29729 also burns "Rollover"
CROP = (0, 132, 1280, 644)                    # raw road photos: drop OSD bands
TECH = (0, 0, 1229, 640)                      # software renders: drop status strip; 1.92:1 keeps the left panel

JOBS = [  # src, osd boxes, crop, out name
    ("normal/29415_1_14590.jpg", OSD_A, TECH, "tech_curve.jpg"),
    ("normal/29729_2_4724.jpg", OSD_B, TECH, "tech_detect.jpg"),
    ("normal/29415_1_2907.jpg", OSD_A, TECH, "tech_straight.jpg"),
    ("raw/29415_1_12502.jpg", OSD_A, CROP, "road_rain.jpg"),
    ("raw/29415_2_2101.jpg", OSD_A, CROP, "road_bend.jpg"),
    ("raw/29729_2_4724.jpg", OSD_B, CROP, "road_narrow.jpg"),
    ("raw/29415_2_399.jpg", OSD_A, CROP, "road_village.jpg"),
]

# enterprise PDF regions: page (1-based), clip in pt, zoom, out name
PDF_CLIPS = [
    (2, (46, 352, 797, 521), 4, "ent_plaques.jpg"),
    (2, (770, 64, 842, 105), 8, "ent_logo.png"),
    (8, (0, 108, 842, 532), 3, "ent_platform.jpg"),
    (11, (500, 405, 796, 531), 4, "ent_sorting.jpg"),
    (11, (500, 208, 796, 312), 4, "ent_stations.jpg"),
]


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def imwrite(p, im):
    ext = os.path.splitext(p)[1]
    ok, buf = cv2.imencode(ext, im, [cv2.IMWRITE_JPEG_QUALITY, 93])
    assert ok, p
    buf.tofile(p)


for src, boxes, crop, name in JOBS:
    im = imread(os.path.join(rec, src))
    mask = np.zeros(im.shape[:2], np.uint8)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = 255
    im = cv2.inpaint(im, mask, 9, cv2.INPAINT_TELEA)
    if crop:
        x0, y0, x1, y1 = crop
        im = im[y0:y1, x0:x1]
    imwrite(os.path.join(out, name), im)
    print(name, im.shape[1], "x", im.shape[0])

doc = fitz.open(pdf_path)
for pno, clip, zoom, name in PDF_CLIPS:
    pix = doc[pno - 1].get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=fitz.Rect(*clip))
    pix.save(os.path.join(out, name))
    print(name, pix.width, "x", pix.height)
