"""Check that copy-paste moves Building or Car pixels onto another image."""
import torch

from tools.class_paste import paste_classes


def main():
    torch.manual_seed(0)
    img = torch.zeros(2, 3, 32, 32)
    mask = torch.zeros(2, 32, 32, dtype=torch.long)
    img[0, :, 4:12, 6:14] = 1
    mask[0, 4:12, 6:14] = 4
    img[1, :, 18:28, 2:20] = 0.5
    mask[1, 18:28, 2:20] = 1
    out_img, out_mask = paste_classes(img, mask, probability=1.0)
    moved_car = int(((out_mask[1] == 4) & (mask[1] != 4)).sum())
    moved_building = int(((out_mask[0] == 1) & (mask[0] != 1)).sum())
    if moved_car == 0 and moved_building == 0:
        raise RuntimeError("no instance was pasted")
    if moved_car:
        ys, xs = torch.where(out_mask[1] == 4)
        if not torch.allclose(out_img[1, :, ys, xs], torch.ones_like(out_img[1, :, ys, xs])):
            raise RuntimeError("pasted car pixels do not keep the source color")
    print("PASTE_SMOKE_PASS", moved_car, moved_building)


if __name__ == "__main__":
    main()
