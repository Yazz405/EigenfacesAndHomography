import os
from stitch import *
import cv2


def stitch_all(case):
    """
    [TO DO]
    1) You are not allowed to modify this function—just use it to test and report your stitching implementation.
    2) Capture four images and save them in the corresponding './case#' folder:
        - Ensure the images are saved in temporal (chronological) order.
        - Name the images '1.jpg', '2.jpg', '3.jpg', and '4.jpg'.

    Args:
        case(int): 1, 2, or 3
            1: stitch img1, img2, img3, img4 with panorama order
            2: stitch img1, img2, img3, img4 in a 2x2 grid
            3(optional): A more challenging scenario where images are taken from the same scene but may cause stitching issues.
               - Your algorithm may not perform well in this case.
               - You should analyze the reasons for failure in your report.

    Notice:
        - The 'case' argument should only be used to determine the image file path.
        - Your stitching algorithm *must be case-agnostic*—it should not rely on the value of 'case' to determine how to stitch the images.
        - Hardcoding or conditional logic based on the case value will result in a deduction.
        - You must use 4 images. Using more or fewer images will result in a deduction.

    """
    if case not in [1, 2, 3]:
        raise ValueError("case should be 1 or 2 or 3")
    if case == 1:
        img_path = './case1'
        save_path = './case1_result.jpg'
    elif case == 2:
        img_path = './case2'
        save_path = './case2_result.jpg'
    else:
        img_path = './case3'
        save_path = './case3_result.jpg'
 
    img1 = cv2.imread(os.path.join(img_path, '1.jpg'))
    img2 = cv2.imread(os.path.join(img_path, '2.jpg'))
    img3 = cv2.imread(os.path.join(img_path, '3.jpg'))
    img4 = cv2.imread(os.path.join(img_path, '4.jpg'))

    images = [img1, img2, img3, img4]
    stitched_img = stitch(images)
    cv2.imwrite(save_path, stitched_img)
    
    
if __name__ == '__main__':
    print("Stitching case 1")
    stitch_all(case=1)
    print("Stitching case 2")
    stitch_all(case=2)
    # print("Stitching case 3")
    # stitch_all(case=3)
