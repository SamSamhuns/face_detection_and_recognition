# base Model and Detections classes
import numpy as np
from typing import Tuple, Optional, List, Any

from modules.utils.image import pad_resize_image, scale_coords


class Model:

    __slots__ = ["input_size", "det_thres", "bbox_area_thres"]

    def __init__(
            self,
            input_size: Optional[Tuple[int, int]],
            det_thres: float,
            bbox_area_thres: float):
        """
        Model class that runs the face detection inference
        Args:
            input_size: input shape (width, height), None if the net accepts images of all sizes
            det_thres: detection threshold
            bbox_area_thres: detection bbox area threshold, percentage of the orig image area
        """
        self.input_size = input_size
        self.det_thres = det_thres
        self.bbox_area_thres = bbox_area_thres

    def _detect(self, net_img: np.ndarray) -> np.ndarray:
        """
        Runs the net on a BGR image that is padded and resized to input_size
        Returns rows of [xmin, ymin, xmax, ymax, [lmarks...,] conf], with coords as fractions (0 to 1) of net_img
        """
        raise NotImplementedError("_detect method has not been implemented")

    def __call__(self, cv2_img: np.ndarray) -> "PostProcessedDetection":
        """
        Detects faces in a BGR image. This is the only place that adds and removes the padding.
        """
        h, w = cv2_img.shape[:2]
        iw, ih = self.input_size or (w, h)
        dets = self._detect(pad_resize_image(cv2_img, (iw, ih)))

        dets = dets[dets[:, -1] > self.det_thres]
        coords, confs = dets[:, :-1], dets[:, -1]
        coords *= [iw, ih] * (coords.shape[1] // 2)  # fractions to net_img pixels
        coords = scale_coords((ih, iw), coords, (h, w))
        areas = (coords[:, 2] - coords[:, 0]) * (coords[:, 3] - coords[:, 1]) / (w * h)
        keep = 100 * areas > self.bbox_area_thres
        coords = coords[keep].round()
        return PostProcessedDetection(
            boxes=coords[:, :4], bbox_confs=confs[keep], bbox_areas=areas[keep], bbox_lmarks=coords[:, 4:])


class PostProcessedDetection:

    __slots__ = ["boxes", "bbox_confs", "bbox_areas", "bbox_lmarks", "bbox_labels"]

    def __init__(
            self,
            boxes: np.ndarray,
            bbox_confs: np.ndarray,
            bbox_areas: np.ndarray,
            bbox_lmarks: Optional[np.ndarray] = None,
            bbox_labels: Optional[List[Any]] = None):
        """
        Stores the post-processed detection results that can be used for drawing on orig input image
        Args:
            boxes: Bounding box coords in pixels of the orig image, 2D np.ndarray [[xmin, ymin, xmax, ymax], ...]
            bbox_confs: Bbox conf scores, np.ndarray [float, float, ...]
            bbox_areas: Bbox areas as fractions (0 to 1) of the orig image area [float, float, ...]
            bbox_lmarks: Optional bbox face landmark coords in pixels of the orig image, 2D np.ndarray [[x1, y1, x2, y2, ...], ...]
            bbox_labels: Optional bbox labels with info such as face age, gender, etc
        """
        self.boxes = boxes
        self.bbox_confs = bbox_confs
        self.bbox_areas = bbox_areas
        self.bbox_lmarks = bbox_lmarks
        self.bbox_labels = bbox_labels
