import cv2
import pytest
import torch
import numpy as np
from scipy.optimize import linear_sum_assignment

from modules.utils.image import calculate_bbox_iou
from modules.yolov5_face.model import YOLOV5FaceModel


def test_torch_blank_jpg(mock_yolov5_face_torch_model, mock_0_faces_image):
    model = mock_yolov5_face_torch_model
    fpath, _ = mock_0_faces_image

    image = cv2.imread(fpath)
    post_dets = model(image)

    assert len(post_dets.boxes) == 0
    assert len(post_dets.bbox_confs) == 0
    assert len(post_dets.bbox_areas) == 0


def test_onnx_blank_jpg(mock_yolov5_face_onnx_model, mock_0_faces_image):
    model = mock_yolov5_face_onnx_model
    fpath, _ = mock_0_faces_image

    image = cv2.imread(fpath)
    post_dets = model(image)

    assert len(post_dets.boxes) == 0
    assert len(post_dets.bbox_confs) == 0
    assert len(post_dets.bbox_areas) == 0


def test_torch_3_faces_jpg(mock_yolov5_face_torch_model, mock_3_faces_image):
    model = mock_yolov5_face_torch_model
    fpath, _ = mock_3_faces_image

    image = cv2.imread(fpath)
    post_dets = model(image)

    gt_areas = np.array([
        0.01492533, 0.01248067, 0.05370667
    ])
    gt_boxes = np.array([
        [408, 212, 472, 301],
        [283, 230, 344, 309],
        [511, 200, 637, 366]
    ], dtype=np.float32)

    # Check that IoU with GT if reasonable
    pred_boxes = np.array(post_dets.boxes, dtype=np.float32)
    assert len(gt_boxes) == len(pred_boxes)

    ious = [calculate_bbox_iou(a, b) for a, b in zip(gt_boxes, pred_boxes)]
    iou_mat = np.zeros([len(gt_boxes), len(gt_boxes)])
    np.fill_diagonal(iou_mat, ious)
    gt_idxs, pred_idxs = linear_sum_assignment(-iou_mat)
    is_kept = iou_mat[gt_idxs, pred_idxs] >= 0.8

    assert gt_idxs[is_kept].shape[0] == gt_boxes.shape[0]
    assert np.allclose(gt_areas, post_dets.bbox_areas, atol=0.001)


def test_onnx_3_faces_jpg(mock_yolov5_face_onnx_model, mock_3_faces_image):
    model = mock_yolov5_face_onnx_model
    fpath, _ = mock_3_faces_image

    image = cv2.imread(fpath)
    post_dets = model(image)

    gt_areas = np.array([
        0.01492533, 0.01248067, 0.05370667
    ])
    gt_boxes = np.array([
        [408, 212, 472, 301],
        [283, 230, 344, 309],
        [511, 200, 637, 366]
    ], dtype=np.float32)

    # Check that IoU with GT if reasonable
    pred_boxes = np.array(post_dets.boxes, dtype=np.float32)
    assert len(gt_boxes) == len(pred_boxes)

    ious = [calculate_bbox_iou(a, b) for a, b in zip(gt_boxes, pred_boxes)]
    iou_mat = np.zeros([len(gt_boxes), len(gt_boxes)])
    np.fill_diagonal(iou_mat, ious)
    gt_idxs, pred_idxs = linear_sum_assignment(-iou_mat)
    is_kept = iou_mat[gt_idxs, pred_idxs] >= 0.8

    assert gt_idxs[is_kept].shape[0] == gt_boxes.shape[0]
    assert np.allclose(gt_areas, post_dets.bbox_areas, atol=0.001)


@pytest.mark.parametrize("input_size", [(640, 640), (300, 400)])
def test_box_in_orig_image_pixels(input_size):
    # non-square image with one white rectangle, (300, 400) is not a multiple of the stride 32
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[200:360, 400:560] = 255

    def find_rectangle(_, net_img):
        assert net_img.shape[0] % 32 == 0 and net_img.shape[1] % 32 == 0
        ys, xs = np.where(net_img[..., 0] > 200)
        return torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.9]])

    post_dets = YOLOV5FaceModel(None, 0.7, 0.12, find_rectangle, input_size)(image)

    assert np.allclose(post_dets.boxes, [[400, 200, 560, 360]], atol=2)
    assert np.allclose(post_dets.bbox_areas, 160 * 160 / (1280 * 720), atol=0.001)
