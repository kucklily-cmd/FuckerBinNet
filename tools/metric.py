import numpy as np


class Evaluator(object):
    def __init__(self, num_class):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
        self.eps = 1e-8

    def get_tp_fp_tn_fn(self):
        tp = np.diag(self.confusion_matrix)
        fp = self.confusion_matrix.sum(axis=0) - np.diag(self.confusion_matrix)
        fn = self.confusion_matrix.sum(axis=1) - np.diag(self.confusion_matrix)
        tn = np.diag(self.confusion_matrix).sum() - np.diag(self.confusion_matrix)
        return tp, fp, tn, fn

    def Precision(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        return tp / (tp + fp)

    def Recall(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        return tp / (tp + fn)

    def F1(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        return (2.0 * precision * recall) / (precision + recall)

    def OA(self):
        return np.diag(self.confusion_matrix).sum() / (self.confusion_matrix.sum() + self.eps)

    def Intersection_over_Union(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        return tp / (tp + fn + fp)

    def Dice(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        return 2 * tp / ((tp + fp) + (tp + fn))

    def Pixel_Accuracy_Class(self):
        return np.diag(self.confusion_matrix) / (self.confusion_matrix.sum(axis=0) + self.eps)

    def Frequency_Weighted_Intersection_over_Union(self):
        freq = np.sum(self.confusion_matrix, axis=1) / (np.sum(self.confusion_matrix) + self.eps)
        iou = self.Intersection_over_Union()
        return (freq[freq > 0] * iou[freq > 0]).sum()

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class ** 2)
        return count.reshape(self.num_class, self.num_class)

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)

    def conditional_error_rate(self, src_class, dst_class):
        """P(pred=dst | gt=src)."""
        gt_total = self.confusion_matrix[src_class].sum()
        if gt_total <= 0:
            return float('nan')
        return self.confusion_matrix[src_class, dst_class] / gt_total
