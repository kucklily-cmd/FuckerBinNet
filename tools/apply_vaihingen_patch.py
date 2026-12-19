"""Patch for VaihingenDataset: add area_filter support.

Apply on server:
  cp geoseg/datasets/vaihingen_dataset.py geoseg/datasets/vaihingen_dataset.py.bak
  python tools/apply_vaihingen_patch.py
"""
import re
import sys


PATCH_INIT = '''
                 img_size=ORIGIN_IMG_SIZE, area_filter=None):
        self.data_root = data_root
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_suffix = img_suffix
        self.mask_suffix = mask_suffix
        self.transform = transform
        self.mode = mode
        self.mosaic_ratio = mosaic_ratio
        self.img_size = img_size
        self.area_filter = area_filter
        self.img_ids = self.get_img_ids(self.data_root, self.img_dir, self.mask_dir)
        if self.area_filter is not None:
            self.img_ids = self._filter_by_areas(self.img_ids, self.area_filter)
'''

HELPER_METHODS = '''

def extract_tile_prefix(img_id):
    m = re.match(r'^(top_mosaic_09cm_area\\d+)', img_id)
    if m:
        return m.group(1)
    parts = img_id.split('_')
    for i, p in enumerate(parts):
        if p.startswith('area'):
            return '_'.join(parts[: i + 1])
    return img_id
'''

FILTER_METHOD = '''
    def _filter_by_areas(self, img_ids, area_filter):
        allowed = set(area_filter)
        out = [i for i in img_ids if extract_tile_prefix(i) in allowed]
        return out
'''


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'geoseg/datasets/vaihingen_dataset.py'
    with open(path, 'r', encoding='utf-8') as f:
        src = f.read()

    if 'area_filter' in src:
        print('Already patched:', path)
        return

    if 'import re' not in src:
        src = 'import re\n' + src

    if 'def extract_tile_prefix' not in src:
        # insert before class VaihingenDataset
        src = src.replace('class VaihingenDataset(Dataset):', HELPER_METHODS + '\nclass VaihingenDataset(Dataset):')

    old = "img_size=ORIGIN_IMG_SIZE):\n        self.data_root = data_root"
    if old not in src:
        raise SystemExit('Could not find __init__ signature to patch')
    src = src.replace(old, PATCH_INIT.strip() + "\n        # patched: area_filter")

    anchor = '    def __len__(self):\n        return len(self.img_ids)'
    if anchor not in src:
        raise SystemExit('Could not find __len__ anchor')
    src = src.replace(anchor, FILTER_METHOD + '\n' + anchor)

    with open(path, 'w', encoding='utf-8') as f:
        f.write(src)
    print('Patched', path)


if __name__ == '__main__':
    main()
