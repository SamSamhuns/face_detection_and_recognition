import torch

from utils.general import non_max_suppression_face
from models.experimental import attempt_load
from modules.yolov5_face.onnx.onnx_utils import preprocess_image


def inference_pytorch_model_yolov5_face(net, net_img):
    outputs = net(torch.from_numpy(preprocess_image(net_img)))[0]
    detections = non_max_suppression_face(
        outputs, conf_thres=0.4, iou_thres=0.5)
    return detections[0]
