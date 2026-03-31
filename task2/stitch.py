import numpy as np
import torch
import torch.nn.functional as F
import cv2
from utils import get_coord
from homography import get_homography, ransac


def warp(src_img, H, target_h, target_w):
    """
    [TO DO]
    1) Warp src_img (using homography matrix H) to the target plane
        with a window size=(target_h,target_w)

    Args:
        src_img: np.ndarray with shape (src_h,src_w,c)
        H: np.ndarray with shape (3,3)
        target_h: int
        target_w: int
    Returns:
        Warped src image
        np.ndarray with shape (target_h,target_w,c)

    Notice:
        RGB value of non-overlapping location between warped src_img
            and target plane should be repersented as [0,0,0](=black)
        hint) torch.nn.functional.grid_sample
    """

    ########### DO NOT MODIFY HERE ###########
    if not isinstance(src_img, np.ndarray):
        raise TypeError("src_img should be numpy array")
    ##########################################

    ##############
    # write your code here

    img_tensor = torch.from_numpy(src_img)
    img_tensor = torch.permute(img_tensor, (2, 0, 1))
    img_tensor = torch.unsqueeze(img_tensor, 0)

    # convert to image coords to homogeneous coordinates
    x, y = torch.meshgrid(torch.linspace(0, target_w-1, target_w), torch.linspace(0, target_h-1, target_h))
    ones = torch.ones_like(x)

    coords = torch.stack((x,y,ones), dim=-1)
    print(coords.shape)

    coords = torch.reshape(coords, (target_h * target_w, 3))

    # warping coords
    inverse_H = torch.from_numpy(np.linalg.inv(H))
    for i in range(coords.shape[0]):
        coord = torch.reshape(coords[i, :], (3,1))
        coords[i,:] = torch.reshape(inverse_H @ coord.double(), (1,3))
    

    # change to heterogeneous coords
    warped_coords = torch.empty((target_h * target_w, 2))
    for i in range(coords.shape[0]):
        warped_coords[i,0] = coords[i,0]/coords[i,2]
        warped_coords[i,1] = coords[i,1]/coords[i,2]

        # normalize values to [-1,1]
        max = torch.max(warped_coords[i,:])
        min = torch.min(warped_coords[i,:])
        
        warped_coords[i,0] = 2 * warped_coords[i,0] / (src_img.shape[1] - 1) -1
        warped_coords[i,1] = 2 * warped_coords[i,1] / (src_img.shape[0] - 1) -1


    warped_coords = torch.reshape(warped_coords, (target_w, target_h, 2))
    print(warped_coords)


    ##############

    return warped_img

def get_transformed_corners(img, H):
    h, w = img.shape[:2]
    corners = np.array([
        [0, 0, 1],
        [w, 0, 1],
        [0, h, 1],
        [w, h, 1]
    ]).T  # shape: (3, 4)
    transformed = H @ corners
    transformed /= transformed[2]
    return transformed[:2].T  # shape: (4, 2)


def stitch(images):
    """
    [TO DO]
    1) Set the middle image as the reference(anchor) image
    2) Find homography matrix H for image pairs
        - If you implemented ransac() function, use it. Only use get_homography() if you didn't implement ransac().
    3) Warp and stitch images in the proper position
        - [HINT] If necessary, you can use get_transformed_corners() for dynamic canvas size calculation

    Args:
        images: list of np.ndarray with shape (h,w,c)

    Returns:
        stitched_img: np.ndarray with shape (stitched_h,stitched_w,c)

    Notice:
        get_coord() function should be used for getting coordinates of the image
        [IMPORTANT] This function should require 'get_coord()' only for 'len(images)-1' times
        get_homography() or ransac() function should be used for computing homography
        warp() function should be used for warping an image

    """
    
        
        
    ##############
    # write your code here
    ##############
    
    
    
    return stitched_img