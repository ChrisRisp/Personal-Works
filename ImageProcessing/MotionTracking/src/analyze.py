import os
import cv2
import argparse

def parse_args():
    parser = argparse.ArgumentParser(
        description='Track a moving object (person) across frames')
    parser.add_argument(
        '--input_dir', default='./input',
        help='Path to directory containing input frames (images). Default: ./input')
    parser.add_argument(
        '--mask_dir', default='./masks',
        help='Output directory where mask frames will be saved. Default: ./masks')
    parser.add_argument(
        '--bbox_dir', default='./bboxes',
        help='Output directory where bounding-box frames will be saved. Default: ./bboxes')
    parser.add_argument(
        '--path_dir', default='./paths',
        help='Output directory where traced-path frames will be saved. Default: ./paths')
    parser.add_argument(
        '--frame_skip', type=int, default=2,
        help='Process every Nth frame for bounding boxes and path visualization. Default: 1')
    return parser.parse_args()

def ensure_dirs(dirs):
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def main():
    args = parse_args()
    ensure_dirs([args.mask_dir, args.bbox_dir, args.path_dir])

    # Background subtractor for foreground mask
    back_sub = cv2.createBackgroundSubtractorMOG2(
        history=500, varThreshold=16, detectShadows=True)

    centroids = []

    # Get sorted list of image files
    frame_files = sorted(
        f for f in os.listdir(args.input_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    )

    for idx, fname in enumerate(frame_files):
        img_path = os.path.join(args.input_dir, fname)
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"Warning: Could not read {img_path}")
            continue

        # Apply background subtraction
        fg_mask = back_sub.apply(frame)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_clean = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)

        # Save mask frame
        mask_name = f"mask_{idx:04d}.png"
        cv2.imwrite(os.path.join(args.mask_dir, mask_name), mask_clean)

        # Find contours of moving object
        contours, _ = cv2.findContours(
            mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            # Only consider significant contour
            if cv2.contourArea(largest) > 500:
                x, y, w, h = cv2.boundingRect(largest)
                cx, cy = x + w // 2, y + h // 2
                centroids.append((cx, cy))

                # Save bbox & path every Nth frame
                if idx % args.frame_skip == 0:
                    # Bounding box frame
                    bbox_frame = frame.copy()
                    cv2.rectangle(
                        bbox_frame, (x, y), (x + w, y + h),
                        (0, 255, 0), 2)
                    bbox_name = f"bbox_{idx:04d}.png"
                    cv2.imwrite(
                        os.path.join(args.bbox_dir, bbox_name),
                        bbox_frame)

                    # Path visualization frame
                    path_frame = frame.copy()
                    for i in range(1, len(centroids)):
                        cv2.line(
                            path_frame,
                            centroids[i - 1],
                            centroids[i],
                            (0, 0, 255), 2)
                    path_name = f"path_{idx:04d}.png"
                    cv2.imwrite(
                        os.path.join(args.path_dir, path_name),
                        path_frame)
            else:
                # Contour too small → treat as disappeared
                centroids.clear()
        else:
            # No contours → object disappeared
            centroids.clear()

    print("Processing Done!")

if __name__ == '__main__':
    main()
