from ensemble_boxes import weighted_boxes_fusion
import numpy as np
import config

class EnsembleModel:
    def __init__(self):
        pass

    def fuse_results(self, predictions_list, image_shape):
        """
        Accepts a list of prediction dictionaries from different models.
        """
        boxes_list = []
        scores_list = []
        labels_list = []

        h, w, _ = image_shape

        for pred in predictions_list:
            if len(pred['boxes']) == 0:
                continue
                
            # Copy boxes to avoid modifying original
            normalized_boxes = pred['boxes'].copy()
            
            # Normalize coordinates (0 to 1)
            normalized_boxes[:, [0, 2]] /= w
            normalized_boxes[:, [1, 3]] /= h
            
            # Clip values to [0, 1] to prevent warnings
            normalized_boxes = np.clip(normalized_boxes, 0.0, 1.0)
            
            boxes_list.append(normalized_boxes.tolist())
            scores_list.append(pred['scores'].tolist())
            labels_list.append(pred['labels'].tolist())

        if not boxes_list:
            return [], [], np.array([])

        # --- THE FIX: WEIGHTED VOTING ---
        # We give Model 1 (Faster R-CNN) a weight of 2.
        # We give Model 2 (EfficientDet) a weight of 1.
        # This means if EfficientDet hallucinates a box that Faster R-CNN doesn't see,
        # its score will be crushed by the "0" from Faster R-CNN.
        
        weights = [2, 1] 
        
        boxes, scores, labels = weighted_boxes_fusion(
            boxes_list, 
            scores_list, 
            labels_list, 
            weights=weights, 
            iou_thr=config.IOU_THRESHOLD, 
            skip_box_thr=config.CONFIDENCE_THRESHOLD,
            conf_type='avg' # Averaging forces consensus
        )

        # Convert back to absolute pixel coordinates
        if len(boxes) > 0:
            boxes[:, [0, 2]] *= w
            boxes[:, [1, 3]] *= h

        return boxes, scores, labels