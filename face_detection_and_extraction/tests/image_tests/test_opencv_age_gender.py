import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from modules.utils.image import calculate_bbox_iou
from modules.opencv2_dnn.model import OpenCVFaceDetAgeGenderModel


def test_blank_jpg(mock_opencv_dnn_face_age_gender_model, mock_0_faces_image):
    model = mock_opencv_dnn_face_age_gender_model
    fpath, _ = mock_0_faces_image

    image = cv2.imread(fpath)
    post_dets = model(image)

    assert len(post_dets.boxes) == 0
    assert len(post_dets.bbox_confs) == 0
    assert len(post_dets.bbox_areas) == 0
    assert len(post_dets.bbox_labels) == 0


def test_3_faces_jpg(mock_opencv_dnn_face_age_gender_model, mock_3_faces_image):
    model = mock_opencv_dnn_face_age_gender_model
    fpath, _ = mock_3_faces_image

    image = cv2.imread(fpath)
    post_dets = model(image)

    gt_areas = np.array([
        0.05055820, 0.01414398, 0.01108309
    ])
    gt_boxes = np.array([
        [513, 203, 634, 365],
        [408, 213, 469, 299],
        [285, 231, 342, 307],
    ], dtype=np.float32)
    gt_gender_labels = ["Male", "Male", "Male"]
    gt_age_labels = ["38-43", "38-43", "25-32"]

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
    assert all([pred_gender in gt_label for pred_gender, gt_label in zip(gt_gender_labels, post_dets.bbox_labels)])
    assert all([pred_age in gt_label for pred_age, gt_label in zip(gt_age_labels, post_dets.bbox_labels)])


def test_one_label_for_each_box():
    class FakeNet:
        def __init__(self, out):
            self.out = np.array(out, dtype=np.float32)

        def setInput(self, blob):
            pass

        def forward(self):
            return self.out

    # the area filter removes the first face, which is too small
    face_net = FakeNet([[[[0, 1, 0.9, 0.5, 0.5, 0.51, 0.51],
                          [0, 1, 0.8, 0.2, 0.2, 0.6, 0.6]]]])
    age_net, gender_net = FakeNet([[1, 0, 0, 0, 0, 0, 0, 0]]), FakeNet([[1, 0]])
    model = OpenCVFaceDetAgeGenderModel(face_net, age_net, gender_net, (300, 300), 0.7, 0.12)

    post_dets = model(np.zeros((300, 300, 3), dtype=np.uint8))

    assert post_dets.boxes.tolist() == [[60, 60, 180, 180]]
    assert len(post_dets.bbox_labels) == 1
