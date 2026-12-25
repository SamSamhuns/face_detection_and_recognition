import os

import cv2
import numpy as np

from modules.models.base import Model
from modules.utils.image import draw_bbox_on_image


def inference_img(
        net: Model,
        img: np.ndarray,
        wname: str = "Output",
        waitKey_val: int = 0) -> None:
    """Run inference on an image and display it"""
    if isinstance(img, str):
        if os.path.exists(img):
            image = cv2.imread(img)
        else:
            raise FileNotFoundError(f"{img} does not exist")
    elif isinstance(img, np.ndarray):
        image = img
    else:
        raise Exception("image cannot be read")
    draw_bbox_on_image(image, net(image))

    cv2.imshow(wname, image)
    cv2.waitKey(waitKey_val)


def inference_vid(
        net: Model,
        vid: str,
        wname: str = "Output") -> None:
    """Run inference on video and display it"""
    cap = cv2.VideoCapture(vid)
    ret, frame = cap.read()

    while ret:
        # inference and display the resulting frame
        inference_img(net, frame, wname=wname, waitKey_val=5)
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
        ret, frame = cap.read()
    cap.release()
    cv2.destroyAllWindows()


def inference_webcam(
        net: Model,
        cam_index: int,
        wname: str = "Output") -> None:
    """Run inference on webcam video input and display it"""
    inference_vid(net, vid=cam_index, wname=wname)
