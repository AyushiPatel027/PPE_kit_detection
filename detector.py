import cv2
import os
import numpy as np
import onnxruntime

# YOLO Versions
YOLO_V5 = 5
YOLO_V8 = 8

# Constants
_INPUT_WIDTH = 640
_INPUT_HEIGHT = 640
_SCORE_THRESHOLD = 0.2
_NMS_THRESHOLD = 0.4
_CONFIDENCE_THRESHOLD = 0.4
# CPU threads used by the model, keep it low so the laptop doesn't overheat
_NUM_THREADS = 2


class YoloDetector:

    # model_name is the prefix of the files inside the model folder,
    # e.g. "HGGS" -> model/HGGS_model.onnx and model/HGGS_classes.txt
    def __init__(self, model_name, version=YOLO_V5, is_cuda=False, onnx_file_path=None, class_list_file_path=None):
        self._version = version
        model_dir = os.path.join(os.path.dirname(__file__), "model")

        if onnx_file_path is None:
            onnx_file_path = os.path.join(model_dir, model_name + "_model.onnx")

        if class_list_file_path is None:
            class_list_file_path = os.path.join(model_dir, model_name + "_classes.txt")

        self._build_model(onnx_file_path, is_cuda)

        self._class_list = []
        with open(class_list_file_path, "r") as classes_file:
            self._class_list = [class_name.strip() for class_name in classes_file.readlines()]

    def apply(self, image):
        yolo_image = self._format_yolo(image)
        detections = self._detect(yolo_image)
        return self._wrap_detection(yolo_image, detections[0])

    def _build_model(self, onnx_file_path, is_cuda):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = _NUM_THREADS

        if is_cuda and "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            print("Attempty to use CUDA")
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            if is_cuda:
                print("CUDA is not available (install onnxruntime-gpu), using CPU")
            print("Running on CPU")
            providers = ["CPUExecutionProvider"]

        self._session = onnxruntime.InferenceSession(onnx_file_path, options, providers=providers)
        self._input_name = self._session.get_inputs()[0].name

    def _detect(self, image):
        blob = cv2.dnn.blobFromImage(image, 1 / 255.0, (_INPUT_WIDTH, _INPUT_HEIGHT), swapRB=True, crop=False)
        output = self._session.run(None, {self._input_name: blob})[0]

        if self._version == YOLO_V8:
            output = output.transpose((0, 2, 1))

        return output

    def _wrap_detection(self, image, detections):
        class_ids = []
        confidences = []
        boxes = []

        # drop the low confidence rows first, looping over all 25200 of them in python is slow
        if self._version == YOLO_V5:
            detections = detections[detections[:, 4] >= _CONFIDENCE_THRESHOLD]

        rows = detections.shape[0]

        image_height, image_width, _ = image.shape

        x_factor = image_width / _INPUT_WIDTH
        y_factor = image_height / _INPUT_HEIGHT

        for r in range(rows):
            row = detections[r]
            confidence = row[4]

            if self._version == YOLO_V5:
                classes_scores = row[5:]
            elif self._version == YOLO_V8:
                classes_scores = row[4:]

            _, _, _, max_index = cv2.minMaxLoc(classes_scores)
            class_id = max_index[1]

            if classes_scores[class_id] >= _SCORE_THRESHOLD:
                if self._version == YOLO_V5:
                    confidences.append(confidence)
                elif self._version == YOLO_V8:
                    confidences.append(classes_scores[class_id])

                class_ids.append(class_id)

                x, y, w, h = row[0].item(), row[1].item(), row[2].item(), row[3].item()

                left = int((x - w / 2) * x_factor)
                top = int((y - h / 2) * y_factor)
                width = int(w * x_factor)
                height = int(h * y_factor)

                box = np.array([left, top, width, height])
                boxes.append(box)

        indexes = cv2.dnn.NMSBoxes(boxes, confidences, _CONFIDENCE_THRESHOLD, _NMS_THRESHOLD)

        result_class_ids = []
        result_class_names = []
        result_confidences = []
        result_boxes = []

        for i in indexes:
            result_class_ids.append(class_ids[i])
            result_class_names.append(self._class_list[class_ids[i]])
            result_confidences.append(confidences[i])
            result_boxes.append(boxes[i])

        return result_class_ids, result_class_names, result_confidences, result_boxes

    def _format_yolo(self, image):
        row, col, _ = image.shape
        _max = max(col, row)
        result = np.zeros((_max, _max, 3), np.uint8)
        result[0:row, 0:col] = image
        return result
