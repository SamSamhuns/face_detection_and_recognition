from typing import Any, Callable, Tuple

import numpy as np
from modules.models.base import Model
from modules.utils.image import check_img_size


class YOLOV5FaceModel(Model):

    __slots__ = ["net", "inf_func"]

    def __init__(
            self,
            net: Any,
            det_thres: float,
            bbox_area_thres: float,
            inf_func: Callable,
            input_size: Tuple[int, int]):
        """
        Args:
            inf_func: runs net on an image of input_size, returns rows of [xmin, ymin, xmax, ymax, conf, ...]
                      in pixels of that image, or None if there is no face
            input_size: (width, height), increased to the next multiples of the max stride 32
        """
        Model.__init__(self, tuple(map(check_img_size, input_size)), det_thres, bbox_area_thres)

        self.net = net
        self.inf_func = inf_func

    def _detect(self, net_img: np.ndarray) -> np.ndarray:
        iw, ih = self.input_size
        detections = self.inf_func(self.net, net_img)

        if detections is not None:
            detections = detections.cpu().numpy()
            # normalize coords to range [0, 1]
            detections[:, :4] = detections[:, :4] / np.array([iw, ih, iw, ih])
            # reorder dets to have [xmin, ymin, xmax, ymax, conf, landmarks...] fmt
            detections = detections[:, :5]
        else:
            detections = np.ndarray(shape=(0, 5))

        return detections
