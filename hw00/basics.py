import numpy as np
import matplotlib.pyplot as plt

def matrix_manip(A, B):
    output = {}

    if A.size == 0:
        raise ValueError("Matrix A is empty.")

    output['A_transpose'] = A.transpose()

    if A.shape[1] >= 3:
        output['A_3rd_col'] = A[:, 2:3]
    else:
        output['A_3rd_col'] = "A has fewer than 3 columns"
    
    if A.shape[0] >= 2 and A.shape[1] >= 3:
        output['A_slice'] = A[-2:, -3:]
    else:
        output['A_slice'] = "A is too small for this slice"

    # Find all positions in A greater then 3 and increment them by 1. Afterwards add a new column of ones to the matrix (from right). Save the result to output['A_gr_inc'] 
    if A.shape[0] > 0:
        mask = A > 3
        A_copy = A.copy().astype(A.dtype)
        A_copy[mask] += 1
        column_ones = np.ones((A_copy.shape[0], 1), dtype=A.dtype)
        A_copy = np.hstack((A_copy, column_ones))
        output['A_gr_inc'] = A_copy
    else:
        output['A_gr_inc'] = "A has no rows, cannot add a column of ones"

    C = np.dot(A_copy, np.transpose(A_copy))
    output['C'] = C

    column_indices = np.arange(1, A_copy.shape[1] + 1)
    column_sum = np.sum(A_copy, axis=0)
    weighted_sum = column_indices * column_sum
    output['A_weighted_col_sum'] = float(np.sum(weighted_sum))

    v = np.array([[4],
                  [6]])
    D = B - v
    output['D'] = D

    euclidean_len = np.linalg.norm(D, axis=0)
    mean = np.mean(euclidean_len)
    output['D_select'] = D[:, euclidean_len > mean]

    return output

def montage(images, colormap='gray'):
    """
    Show images in grid.

    :param images:  np.array (h x w x n_images)
    """
    h, w, count = np.shape(images)
    print(h)
    print(w)
    print(count)
    h_sq = int(np.ceil(np.sqrt(count)))
    w_sq = h_sq
    im_matrix = np.zeros((h_sq * h, w_sq * w))

    image_id = 0
    for k in range(w_sq):
        for j in range(h_sq):
            if image_id >= count:
                break
            slice_w = j * h
            slice_h = k * w
            im_matrix[slice_h:slice_h + w, slice_w:slice_w + h] = images[:, :, image_id]
            image_id += 1
    plt.imshow(im_matrix, cmap=colormap)
    plt.axis('off')
    return im_matrix

def compute_letter_mean(initial_char1, alphabet, images, labels):
    images = images.transpose(2, 0, 1)
    letter_index = np.where(alphabet == initial_char1)[0][0]
    image_indices = np.where(labels == letter_index)[0]
    relevant_images = images[image_indices]
    output_image = np.mean(relevant_images, axis=0)
    rounded_output_image = np.round(output_image).astype(np.uint8)
    return rounded_output_image

def compute_lr_features(letter_char, alphabet, images, labels):
    images = images.transpose(2, 0, 1)
    letter_index = np.where(alphabet == letter_char)[0][0]
    image_indices = np.where(labels == letter_index)[0]
    relevant_images = images[image_indices]
    left_halves = relevant_images[:, :, :5]
    right_halves = relevant_images[:, :, 5:]
    left_halves_sum = np.sum(left_halves, axis=(1, 2))
    right_halves_sum = np.sum(right_halves, axis=(1, 2))
    lr_features = np.int32(left_halves_sum) - np.int32(right_halves_sum)
    return lr_features

def plot_letter_feature_histogram(features_1, features_2, letters, n_bins=20):
    """
    Plot histograms from two sets of precomputed features
    :param features_1: features for all occurrences of specific letter 1, np.array of shape (n_letter_1, )
    :param features_2: features for all occurrences of specific letter 2, np.array of shape (n_letter_2, )
    :param letters:    are a characters representing letters which feature histogram we want to compute, e.g. 'CZ', string of the length = 2
    :param n_bins:     number of histogram bins, integer
    :return:
    """
    plt.figure()
    plt.title("letter feature histogram")
    plt.xlabel("LR feature")
    plt.ylabel("# Images")
    hist_data, edge_data = np.histogram([features_1, features_2], bins=n_bins)
    plt.hist(features_1, bins=edge_data, histtype='bar', edgecolor='black', linewidth=1.1, alpha=1., label=f'letter {letters[0]}')
    plt.hist(features_2, bins=edge_data, histtype='bar', edgecolor='black', linewidth=1.1, alpha=0.5, label=f'letter {letters[1]}')
    plt.legend()
