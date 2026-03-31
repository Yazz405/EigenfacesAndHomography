import argparse
import os
import cv2
import numpy as np
from PIL import Image

# =================================== IMPLEMENT YOUR CODE HERE ===================================

def images_to_array(folder_path):

    counter = 0
    for image_path in os.listdir(folder_path):
        image_path = folder_path + image_path
        image = Image.open(image_path)

        img_array = np.asarray(image)
        
        if (counter == 0):
            images_array = (np.reshape(img_array.flatten(), (1, img_array.shape[0] * img_array.shape[1])))

        else:
            images_array = np.append(images_array, 
                                     np.reshape(img_array.flatten(), (1, img_array.shape[0] * img_array.shape[1])), 
                                     axis=0)

        counter += 1

    return images_array

"""
returns the mean square error between the origional and reconstructed image

    Args: 
        origional: flattened vector representation of the origional image
        reconstructed: flattened vector representation of the reconstructed image
"""
def mean_square_error(origional, reconstructed):
    sum = 0

    for i in range(origional.shape[0]):
        sum += (origional[i] - reconstructed[i]) * (origional[i] - reconstructed[i])

    return sum/origional.shape[0]


"""
returns the L2 distance between two vectors
"""
def l2_distance(vector1, vector2):
    sum = 0

    for i in range(vector1.shape[0]):
        sum += (vector1[i] - vector2[i]) * (vector1[i] - vector2[i])
    
    return sum ** (1/2)



# =================================== IMPLEMENT YOUR CODE HERE ===================================


# ==================================== SHOULD NOT BE MODIFIED ====================================
def save_output_file(output_file, variance_ratio, num_components, average_error, errors, recognized_indices):
    with open(output_file, 'w') as f:
        f.write("########## STEP 1 ##########\n")
        f.write(f"Input Percentage: {variance_ratio}\n")
        dim_str = str(num_components) if num_components is not None else "None"
        f.write(f"Selected Dimension: {dim_str}\n\n")
        
        f.write("########## STEP 2 ##########\n")
        f.write("Reconstruction error\n")
        avg_str = f"{average_error:.4f}" if average_error is not None else "None"
        f.write(f"average: {avg_str}\n")
        
        if errors is None:
            errors = [None] * 40
        for i, error in enumerate(errors, start=1):
            if error is None:
                err_str = "None"
            else:
                err_str = f"{error:.4f}"
            f.write(f"{i:02}: {err_str}\n")
        f.write("\n")
        
        f.write("########## STEP 3 ##########\n")
        if recognized_indices is None:
            recognized_indices = [None] * 5
        for i, index in enumerate(recognized_indices, start=1):
            if index is None:
                idx_str = "None"
            else:
                idx_str = f"face{index+1:02}.pgm"
            f.write(f"test{i:02}.pgm => {idx_str}\n")
# ==================================== SHOULD NOT BE MODIFIED ====================================


def main():
    # ==================================== SHOULD NOT BE MODIFIED ====================================
    parser = argparse.ArgumentParser(description="PCA-based face recognition (Task 1)")

    parser.add_argument("--train_folder", "-tr", required=True,
                        help="Path to training images folder")
    parser.add_argument("--test_folder", "-te", required=True,
                        help="Path to test images folder")
    parser.add_argument("--output_file", "-o", default="output.txt",
                        help="File to save textual results")
    parser.add_argument("--variance_percentage", "-v", type=float,
                        default=0.95, help="Variance ratio for PCA")
    
    args = parser.parse_args()
    # ==================================== SHOULD NOT BE MODIFIED ====================================

    # ========================================= INSTRUCTIONS =========================================
    ### STEP 1: Principal Components Selection ###
    # TODO
    # 1) compute principal components using SVD on training images
    # 2) select the number of components based on the variance ratio
    # NOTE
    # use `num_components` to store the number of selected components (int)
    # ========================================= INSTRUCTIONS =========================================

    # =================================== IMPLEMENT YOUR CODE HERE ===================================
    num_components = None

    # Centering data
    training_data = images_to_array(args.train_folder)
    mean = np.mean(training_data, axis=0)
    training_data = training_data - mean

    # calculating svd of data
    SVD_result = np.linalg.svd(training_data)
    s = SVD_result.S
    u = SVD_result.U

    s = s ** 2

    # finding correct number of components
    total = np.sum(s)
    partial_sum = 0

    found = False
    d = 1
    while(not found):
        partial_sum = 0
        for i in range(d):
            partial_sum += s[i]
        
        variance = partial_sum/total
        
        if(variance >= args.variance_percentage):
            num_components = d
            found = True
        
        d += 1

    # =================================== IMPLEMENT YOUR CODE HERE ===================================

    # ========================================= INSTRUCTIONS =========================================
    ### STEP 2: Image Reconstruction ###
    # TODO
    # 1) reconstruct training images using the selected principal component
    # 2) save the reconstructed images in the `results` folder (use the same name as the original images)
    # 3) compute the reconstruction error for each image and save it
    # NOTE
    # use `errors` to store the reconstruction errors (list of floats)
    # use `average_error` to store the average error (float)
    # ========================================= INSTRUCTIONS =========================================

    # =================================== IMPLEMENT YOUR CODE HERE ===================================
    errors = None
    average_error = None

    principal_components = u[:, range(num_components)]
    principal_components = principal_components.transpose()

    # projected data in terms of principal components
    projected_data = principal_components @ training_data

    # reconstructing data
    principal_components = principal_components.transpose()
    reconstructed_data = principal_components @ projected_data + mean

    # computing reconstruction error
    sum = 0
    errors = []

    training_data = training_data + mean

    for i in range(reconstructed_data.shape[0]):
        origional = training_data[i, :]
        reconstructed = reconstructed_data[i, :]
        error = mean_square_error(origional, reconstructed)

        sum += error
        errors.append(error)
    
    average_error = sum / reconstructed_data.shape[0]


    # saving reconstructed images
    reconstructed_data = reconstructed_data.reshape((39, 192, 168))

    for i in range(reconstructed_data.shape[0]):
        image = Image.fromarray(reconstructed_data[i, :, :])
        filename = "results/face" + "%02d"%(i+1) + ".pgm"
        image.save(filename)
    
    reconstructed_data = reconstructed_data.reshape((39, 32256))
    


    # =================================== IMPLEMENT YOUR CODE HERE ===================================

    # ========================================= INSTRUCTIONS =========================================
    ### STEP 3: Face Recognition ###
    # TODO
    # 1) recognize the test images using the nearest neighbor algorithm
    # 2) find the closest identity of each test image among the identities in the reconstructed training images
    # NOTE
    # use `recognized_indices` to store the indices of the recognized faces (list of ints)
    # ========================================= INSTRUCTIONS =========================================

    # =================================== IMPLEMENT YOUR CODE HERE ===================================
    recognized_indices = None

    recognized_indices = []
    test_data = images_to_array(args.test_folder)

    dist = []

    for i in range(test_data.shape[0]):
        dist.clear()
        for j in range(reconstructed_data.shape[0]):
            dist.append(l2_distance(test_data[i, :], reconstructed_data[j, :]))
        recognized_indices.append(dist.index(min(dist)))
            
    # =================================== IMPLEMENT YOUR CODE HERE ===================================

    # ==================================== SHOULD NOT BE MODIFIED ====================================
    # Save output text file
    save_output_file(args.output_file, args.variance_percentage,
                     num_components, average_error, errors, recognized_indices)
    # ==================================== SHOULD NOT BE MODIFIED ====================================

if __name__ == "__main__":
    main()
