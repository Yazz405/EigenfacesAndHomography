import numpy as np
import random
import time
from utils import reprojection_error, opencv_error

def mean_square_error(origional, reconstructed):
    sum = ((origional[0] - reconstructed[0]) ** 2) + ((origional[1] - reconstructed[1]) ** 2) 
    return sum / 2

def get_homography(src_points, dst_points):
    """
    [TO DO]
    1) Solve for the homography given arbitrary number of point correspondences

    Args:
        src_points: np.ndarray with shape (num_points,2), 2=> xy(or wh) axis
        dst_points: np.ndarray with shape (num_points,2), 2=> xy(or wh) axis
        (i)th correspondence: src_points[i] <-> dst_points[i]
    Returns:
        Homography matrix H: H(src)->dst
        np.ndarray with shape (3,3)
        
    Notice:
        H[2,2] should be scaled to 1.0
    """
    ##############
    # write your code here
    
    num_points = src_points.shape[0]

    A = np.empty((2*num_points, 9))

    point_index = 0
    for i in range(0, A.shape[0], 2):
        # first equation
        A[i,0] = -(src_points[point_index,0])
        A[i,1] = -(src_points[point_index,1])
        A[i,2] = -1

        A[i,3] = 0
        A[i,4] = 0
        A[i,5] = 0

        A[i,6] = src_points[point_index, 0] * dst_points[point_index, 0]
        A[i,7] = src_points[point_index, 1] * dst_points[point_index, 0]
        A[i,8] = dst_points[point_index, 0]

        # second equation
        A[i+1,0] = 0
        A[i+1,1] = 0
        A[i+1,2] = 0

        A[i+1,3] = -(src_points[point_index,0])
        A[i+1,4] = -(src_points[point_index,1])
        A[i+1,5] = -1

        A[i+1,6] = src_points[point_index, 0] * dst_points[point_index, 1]
        A[i+1,7] = src_points[point_index, 1] * dst_points[point_index, 1]
        A[i+1,8] = dst_points[point_index, 1]

        point_index += 1
    
    SVD_result = np.linalg.svd(A)
    H = SVD_result.Vh[8, :]
    H = H.reshape((3,3))
    H[2,2] = 1.0

    ##############

    return H


def ransac(src_points, dst_points):
    """
    [TO DO]
    1) Run the RANSAC algorithm and find the best homography
    2) Use get_homography() to solve for the homography

    Args:
        src_points: np.ndarray with shape (num_points,2), 2=> xy(or wh) axis
        dst_points: np.ndarray with shape (num_points,2), 2=> xy(or wh) axis
        (i)th correspondence: src_points[i] <-> dst_points[i]
    Returns:
        Homography matrix H: H(src)->dst
        np.ndarray with shape (3,3)

    Notice:
        H[2,2] should be scaled to 1.0
        get_homography() can be used
        Runtime of this function should be less than 10.0 seconds with 10 correspondences
    """
    
    ############## DO NOT MODIFY HERE ##############
    num_iterations = 20000
    threshold = 3.0
    start_time = time.time()
    print("RANSAC started")
    ################################################

    ##############
    # write your code here
    num_points = src_points.shape[0]

    src_points_test = np.empty((4,2))
    dst_points_test = np.empty((4,2))
    best_H = None
    best_inliers = None

    for i in range(num_iterations):
        # Selecting 4 random points
        point1 = random.randrange(0, num_points)
        point2 = random.randrange(0, num_points)
        point3 = random.randrange(0, num_points)
        point4 = random.randrange(0, num_points)

        src_points_test[0,:] = src_points[point1,:]
        src_points_test[1,:] = src_points[point2,:]
        src_points_test[2,:] = src_points[point3,:]
        src_points_test[3,:] = src_points[point4,:]

        dst_points_test[0,:] = dst_points[point1,:]
        dst_points_test[1,:] = dst_points[point3,:]
        dst_points_test[2,:] = dst_points[point3,:]
        dst_points_test[3,:] = dst_points[point4,:]

        # computing H
        H_test = get_homography(src_points_test, dst_points_test)

        inliers = 0
        # counting inliers
        for j in range(num_points):

            # getting homogeneous point
            homogenous_src_pt = src_points[j, :]
            homogenous_src_pt = np.append(homogenous_src_pt, [1])
            homogenous_src_pt = homogenous_src_pt.reshape((3,1))

            reconstructed_pt = H_test @ homogenous_src_pt

            # converting to hererogeneous coordinates
            reconstructed_pt[0] = reconstructed_pt[0]/reconstructed_pt[2]
            reconstructed_pt[1] = reconstructed_pt[1]/reconstructed_pt[2]

            reconstructed_pt = reconstructed_pt.reshape((1,3))
            reconstructed_pt = np.delete(reconstructed_pt, 2)

            error = mean_square_error(src_points[j, :], reconstructed_pt)

            if (error <= threshold):
                inliers += 1
        
        if (i == 0):
            best_H = H_test
            best_inliers = inliers
        
        if(inliers > best_inliers):
            best_H = H_test
            best_inliers = inliers

    H = best_H

    ##############

    ############## DO NOT MODIFY HERE ##############
    end_time = time.time()
    print(f"RANSAC runtime: {end_time - start_time:.2f} seconds")
    if H is not None:
        print(f"Reprojection error for RANSAC homography: {reprojection_error(H, src_points, dst_points):.2f}")
        print(f"OpenCV reprojection error: {opencv_error(src_points, dst_points):.2f}")
    ################################################

    return H


