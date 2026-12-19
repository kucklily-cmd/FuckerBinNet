"""Paste Building and Car instances between images in a batch.

Ghiasi et al., CVPR 2021, Simple Copy-Paste. Those two classes are the ones
most often predicted as impervious surface on the APEM boundary band.
"""
import torch


def paste_classes(img, mask, classes=(1, 4), probability=0.5, min_pixels=32):
    if img.shape[0] < 2:
        return img, mask
    out_img = img.clone()
    out_mask = mask.clone()
    height, width = mask.shape[-2:]
    for index in range(img.shape[0]):
        if torch.rand(()) >= probability:
            continue
        source = (index + 1) % img.shape[0]
        order = torch.randperm(len(classes)).tolist()
        for cls in (classes[i] for i in order):
            ys, xs = torch.where(mask[source] == cls)
            if ys.numel() < min_pixels:
                continue
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            box_h, box_w = y1 - y0, x1 - x0
            if box_h >= height or box_w >= width or box_h < 4 or box_w < 4:
                continue
            patch_mask = mask[source, y0:y1, x0:x1]
            patch_img = img[source, :, y0:y1, x0:x1]
            selected = patch_mask == cls
            top = int(torch.randint(0, height - box_h + 1, ()))
            left = int(torch.randint(0, width - box_w + 1, ()))
            dest_img = out_img[index, :, top:top + box_h, left:left + box_w]
            dest_mask = out_mask[index, top:top + box_h, left:left + box_w]
            dest_img[:, selected] = patch_img[:, selected]
            dest_mask[selected] = cls
            break
    return out_img, out_mask
