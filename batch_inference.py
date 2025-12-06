import os
import argparse
from glob import glob

import numpy as np
from PIL import Image
from image_inference import init_segmentor   # your own_file_path init_segmentor
from mmseg.apis import inference_segmentor   # Official_inference_segmentor



def parse_args():
    parser = argparse.ArgumentParser(
        description='Batch inference for SAR-RARP50 images'
    )
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to mmseg config file'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint (.pth)'
    )
    parser.add_argument(
        '--img_dir',
        type=str,
        default='data/images',
        help='Directory of input images'
    )
    parser.add_argument(
        '--out_dir',
        type=str,
        default='results_masks',
        help='Directory to save predicted masks'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        help="Device for inference, e.g. 'cpu'"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # out_put_path
    os.makedirs(args.out_dir, exist_ok=True)

    # 2. load_model(only_once)
    print(f'Loading model from {args.checkpoint} on {args.device} ...')
    model = init_segmentor(args.config, args.checkpoint, device=args.device)
    model.eval()
    print('Model loaded.')

    # find_images_to_inference
    exts = ('*.png', '*.jpg', '*.jpeg')
    img_paths = []
    for ext in exts:
        img_paths.extend(glob(os.path.join(args.img_dir, ext)))
    img_paths = sorted(img_paths)

    if not img_paths:
        print(f'No images found in {args.img_dir}')
        return

    print(f'Found {len(img_paths)} images, start inference...')

    # inference_and_restore
    for i, img_path in enumerate(img_paths, 1):
        rel_name = os.path.basename(img_path)
        out_path = os.path.join(args.out_dir, rel_name)


        result = inference_segmentor(model, img_path)
        seg = result[0].astype(np.uint8)  # H x W


        mask = Image.fromarray(seg, mode='L')
        mask.save(out_path)

        if i % 50 == 0 or i == len(img_paths):
            print(f'[{i}/{len(img_paths)}] saved -> {out_path}')

    print('Done! All masks saved to:', args.out_dir)


if __name__ == '__main__':
    main()
