#!/usr/bin/python
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib.patches as mpatches
from scipy.stats import norm
import copy

import scipy.optimize as opt
# importing bayes doesn't work in BRUTE :(, please copy the functions into this file

def minimax_strategy_discrete(distribution1, distribution2):
    """
    q = minimax_strategy_discrete(distribution1, distribution2)

    Find the optimal Minimax strategy for 2 discrete distributions.

    :param distribution1:           pXk(x|class1) given as a (n, n) np array
    :param distribution2:           pXk(x|class2) given as a (n, n) np array
    :return q:                      optimal strategy, (n, n) np array, values 0 (class 1) or 1 (class 2)
    :return: opt_i:                 index of the optimal solution found during the search, Python int in [0, n*n + 1) range
    :return: eps1:                  cumulative error on the first class for all thresholds, (n * n + 1,) numpy array
    :return: eps2:                  cumulative error on the second class for all thresholds, (n * n + 1,) numpy array
    """

    eps1, eps2 = [], []
    q, opt_i = None, None

    # print("Distribution 1: ", distribution1)
    # print("Distribution 2: ", distribution2)
    # print("Number of zeros ds1: ", np.sum(distribution1 == 0))
    # print("Number of zeros ds2: ", np.sum(distribution2 == 0))
    # distribution_ratio = np.where(distribution2 == 0, np.inf, distribution2 / distribution1) # This is not working
    # distribution_ratio = distribution1 / distribution2
    distribution_ratio = distribution1 / distribution2
    # print("distribution_ratio: ", distribution_ratio)
    # Step 1: Flatten the array
    flat_dis_ratio = distribution_ratio.flatten()
    print(flat_dis_ratio)
    # print("Flat_dist: ", flat_dis_ratio)
    # Step 2: Get the sorted indices
    # sorted_indices = [275, 284, 247, 221, 330, 239, 241, 242, 243, 245, 246, 248, 249, 250, 258, 259, 260, 261,
    #         262, 263, 264, 265, 266, 269, 278, 280, 281, 283, 285, 286, 287, 300, 302, 305, 306, 326,
    #         223, 73, 74, 141, 142, 143, 159, 160, 114, 140, 116, 117, 118, 181, 120, 162, 203, 183,
    #         115, 125, 199, 200, 177, 194, 96, 179, 98, 180, 157, 133, 134, 158, 136, 137, 138, 139,
    #         110, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53,
    #         54, 0, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,
    #         72, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91,
    #         92, 93, 94, 95, 97, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 55, 111,
    #         112, 113, 119, 121, 122, 123, 124, 126, 127, 128, 129, 130, 131, 132, 135, 144, 145, 146,
    #         147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 161, 163, 164, 166, 167, 168, 169, 170,
    #         171, 172, 173, 174, 175, 176, 178, 182, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193,
    #         195, 196, 197, 198, 201, 202, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215,
    #         216, 217, 218, 219, 165, 1, 222, 2, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233,
    #         234, 235, 236, 237, 238, 3, 240, 4, 5, 6, 244, 7, 8, 9, 10, 11, 12, 251,
    #         252, 253, 254, 255, 256, 257, 13, 14, 15, 16, 17, 18, 19, 20, 21, 267, 268, 22,
    #         270, 271, 272, 273, 274, 220, 276, 277, 23, 279, 24, 25, 282, 26, 27, 28, 29, 30,
    #         288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 31, 301, 32, 303, 304, 33,
    #         34, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323,
    #         324, 325, 35, 327, 328, 329, 36, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341,
    #         342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359,
    #         360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377,
    #         378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395,
    #         396, 397, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413,
    #         414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431,
    #         432, 433, 434, 435, 436, 437, 438, 439, 440]
    # sorted_indices.reverse()
    sorted_indices = np.argsort(flat_dis_ratio)
    print("sorted_indices: ", sorted_indices)

    # Convert from 2d to 1d
    distribution1_flat = distribution1.flatten()
    distribution2_flat = distribution2.flatten()
    
    # Sort according to sorted indices
    sorted_distribution1 = distribution1_flat[sorted_indices]
    sorted_distribution2 = distribution2_flat[sorted_indices]
    
    print("Sorted distribution1: ")
    print(sorted_distribution1)
    # print(" ")
    # print("Sorted distribution2: ")
    # print(sorted_distribution2)

    eps1_sum = 0
    eps2_sum = 1

    eps1.append(np.float64(0))
    eps2.append(np.float64(1))
    
    '''
    for i in range((len(distribution1_flat)-1), -1, -1):
        eps1_sum += sorted_distribution1[i]
        eps2_sum -= sorted_distribution2[i]
        eps1.append(round(eps1_sum, 3))
        eps2.append(round(eps2_sum, 3))
    '''
    for i in range(len(distribution1_flat)):
        eps1_sum += sorted_distribution1[i]
        eps2_sum -= sorted_distribution2[i]
        eps1.append(round(eps1_sum, 3))
        eps2.append(round(eps2_sum, 3))
    # print("Eps1: ", eps1)
    # print("Eps2: ", eps2)
    eps_max = np.maximum(eps1, eps2)
    # print("Eps max: ", eps_max)
    opt_i = np.argmin(eps_max)
    # print(opt_i)

    q_flat = np.zeros_like(sorted_indices)
    # print(sorted_indices)
    # Split array according to trashold --> before treshold are 0s after treshold are 1s
    indices_for_ones = sorted_indices[(opt_i-1):]
    # print(indices_for_ones)
    q_flat[indices_for_ones] = 1
    # print("Q flat: ", q_flat)
    # Reshape q_flat to the original distribution shape
    q = q_flat.reshape(distribution1.shape)
    # print("Q: ", q)


    return q, opt_i, eps1, eps2

def minimax_strategy_discrete_work(distribution1, distribution2):
    fdis1 = distribution1.flatten()
    fdis2 = distribution2.flatten()
    #likelyhood = np.nan_to_num(fdis1/fdis2, nan=np.inf)
    likelyhood = fdis1/fdis2
    print("Flat_dist: ", likelyhood)
    sortedLikelyhood = np.argsort(likelyhood)
    # print(sortedLikelyhood)

    sorted1 = fdis1[sortedLikelyhood]
    sorted2 = fdis2[sortedLikelyhood]

    sorted1 = np.concatenate(([0], sorted1))
    sorted2 = np.concatenate((sorted2,[0]))
    # print("Sorted1: ", sorted1)
    # print("Sorted2: ", sorted2)
    eps1 = sorted1.cumsum()
    eps2 = sorted2[::-1].cumsum()[::-1]

    maxis = np.maximum(eps1, eps2)
    opt_i = np.argmin(maxis)

    q = np.zeros((fdis1.shape[0],), dtype=fdis1.dtype)
    q[sortedLikelyhood[:opt_i]] = 1
    q = q.reshape(distribution1.shape)

    return q, opt_i, eps1, eps2


def classify_discrete(imgs, q):
    """
    function label = classify_discrete(imgs, q)

    Classify images using discrete measurement and strategy q.

    :param imgs:    test set images, (h, w, n) uint8 np array
    :param q:       strategy (21, 21) np array of 0 or 1
    :return:        image labels, (n, ) np array of 0 or 1
    """

    raise NotImplementedError("You have to implement this function.")
    labels = None

    return labels


def worst_risk_cont(distribution_A, distribution_B, true_A_prior):
    """
    Find the optimal bayesian strategy for true_A_prior (assuming 0-1 loss) and compute its worst possible risk in case the priors are different.

    :param distribution_A:          parameters of the normal dist.
                                    distribution_A['Mean'], distribution_A['Sigma'] - python floats
    :param distribution_B:          the same as distribution_A
    :param true_A_prior:            true A prior probability - python float
    :return worst_risk:             worst possible bayesian risk when evaluated with different prior
    """
    raise NotImplementedError("You have to implement this function.")
    worst_risk = 42
    return worst_risk


def minimax_strategy_cont(distribution_A, distribution_B):
    """
    q, worst_risk = minimax_strategy_cont(distribution_A, distribution_B)

    Find minimax strategy.

    :param distribution_A:  parameters of the normal dist.
                            distribution_A['Mean'], distribution_A['Sigma'] - python floats
    :param distribution_B:  the same as distribution_A
    :return q:              strategy dict - see bayes.find_strategy_2normal
                               q['t1'], q['t2'] - decision thresholds - python floats
                               q['decision'] - (3, ) np.int32 np.array decisions for intervals (-inf, t1>, (t1, t2>, (t2, inf)
    :return worst_risk      worst risk of the minimax strategy q - python float
    """
    raise NotImplementedError("You have to implement this function.")
    q, worst_risk = None, None
    return q, worst_risk


def risk_fix_q_cont(distribution_A, distribution_B, distribution_A_priors, q):
    """
    Computes bayesian risks for fixed strategy and various priors.

    :param distribution_A:          parameters of the normal dist.
                                    distribution_A['Mean'], distribution_A['Sigma'] - python floats
    :param distribution_B:          the same as distribution_A
    :param distribution_A_priors:   priors (n, ) np.array
    :param q:                       strategy dict - see bayes.find_strategy_2normal
                                       q['t1'], q['t2'] - decision thresholds - python floats
                                       q['decision'] - (3, ) np.int32 np.array decisions for intervals (-inf, t1>, (t1, t2>, (t2, inf)
    :return risks:                  bayesian risk of the strategy q with varying priors (n, ) np.array
    """
    raise NotImplementedError("You have to implement this function.")
    risks = None
    return risks


################################################################################
#####                                                                      #####
#####                Put functions from previous labs here.                #####
#####            (Sorry, we know imports would be much better)             #####
#####                                                                      #####
################################################################################

def classification_error(predictions, labels):
    """
    error = classification_error(predictions, labels)

    :param predictions: (n, ) np.array of values 0 or 1 - predicted labels
    :param labels:      (n, ) np.array of values 0 or 1 - ground truth labels
    :return:            error - classification error ~ a fraction of predictions being incorrect
                        python float in range <0, 1>
    """
    raise NotImplementedError("You have to implement this function.")
    error = None
    return error


def find_strategy_2normal(distribution_A, distribution_B):
    """
    q = find_strategy_2normal(distribution_A, distribution_B)

    Find optimal bayesian strategy for 2 normal distributions and zero-one loss function.

    :param distribution_A:  parameters of the normal dist.
                            distribution_A['Mean'], distribution_A['Sigma'], distribution_A['Prior'] - python floats
    :param distribution_B:  the same as distribution_A

    :return q:              strategy dict
                               q['t1'], q['t2'] - decision thresholds - python floats
                               q['decision'] - (3, ) np.int32 np.array decisions for intervals (-inf, t1>, (t1, t2>, (t2, inf)
                               If there is only one threshold, q['t1'] should be equal to q['t2'] and the middle decision should be 0
                               If there is no threshold, q['t1'] and q['t2'] should be -/+ infinity and all the decision values should be the same (0 preferred)
    """
    raise NotImplementedError("You have to implement this function.")
    q = None

    return q


def bayes_risk_2normal(distribution_A, distribution_B, q):
    """
    R = bayes_risk_2normal(distribution_A, distribution_B, q)

    Compute bayesian risk of a strategy q for 2 normal distributions and zero-one loss function.

    :param distribution_A:  parameters of the normal dist.
                            distribution_A['Mean'], distribution_A['Sigma'], distribution_A['Prior'] python floats
    :param distribution_B:  the same as distribution_A
    :param q:               strategy
                               q['t1'], q['t2'] - float decision thresholds (python floats)
                               q['decision'] - (3, ) np.int32 np.array 0/1 decisions for intervals (-inf, t1>, (t1, t2>, (t2, inf)
    :return:    R - bayesian risk, python float
    """
    raise NotImplementedError("You have to implement this function.")
    R = None
    return R


def classify_2normal(measurements, q):
    """
    label = classify_2normal(measurements, q)

    Classify images using continuous measurements and strategy q.

    :param imgs:    test set measurements, np.array (n, )
    :param q:       strategy
                    q['t1'] q['t2'] - float decision thresholds
                    q['decision'] - (3, ) int32 np.array decisions for intervals (-inf, t1>, (t1, t2>, (t2, inf)
    :return:        label - classification labels, int32 np.array (n, )
    """
    raise NotImplementedError("You have to implement this function.")
    label = None
    return label


################################################################################
#####                                                                      #####
#####             Below this line are already prepared methods             #####
#####                                                                      #####
################################################################################


def plot_lr_threshold(eps1, eps2, thr):
    """
    Plot the search for the strategy

    :param eps1:  cumulative error on the first class for all thresholds, (N + 1, ) numpy array
    :param eps2:  cumulative error on the second class for all thresholds, (N + 1, ) numpy array
    :param thr:   index of the optimal solution found during the search, Python int in [0, N+1) range
    :return:      matplotlib.pyplot figure
    """

    fig = plt.figure(figsize=(15, 5))
    plt.plot(eps2, 'o-', label='$\epsilon_2$')
    plt.plot(eps1, 'o-', label='$\epsilon_1$')
    plt.plot([thr, thr], [-0.02, 1], 'k')
    plt.legend()
    plt.ylabel('classification error')
    plt.xlabel('i')
    plt.title('minimax - LR threshold search')
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))

    # inset axes....
    ax = plt.gca()
    axins = ax.inset_axes([0.4, 0.2, 0.4, 0.6])
    axins.plot(eps2, 'o-')
    axins.plot(eps1, 'o-')
    axins.plot([thr, thr], [-0.02, 1], 'k')
    axins.set_xlim(thr - 10, thr + 10)
    axins.set_ylim(-0.02, 1)
    axins.xaxis.set_major_locator(MaxNLocator(integer=True))
    axins.set_title('zoom in')
    # ax.indicate_inset_zoom(axins)

    return fig


def plot_discrete_strategy(q, letters):
    """
    Plot for discrete strategy

    :param q:        strategy (21, 21) np array of 0 or 1
    :param letters:  python string with letters, e.g. 'CN'
    :return:         matplotlib.pyplot figure
    """
    fig = plt.figure()
    im = plt.imshow(q, extent=[-10,10,10,-10])
    values = np.unique(q)   # values in q
    # get the colors of the values, according to the colormap used by imshow
    colors = [im.cmap(im.norm(value)) for value in values]
    # create a patch (proxy artist) for every color
    patches = [ mpatches.Patch(color=colors[i], label="Class {}".format(letters[values[i]])) for i in range(len(values))]
    # put those patched as legend-handles into the legend
    plt.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0. )
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.ylabel('X')
    plt.xlabel('Y')

    return fig


def compute_measurement_lr_cont(imgs):
    """
    x = compute_measurement_lr_cont(imgs)

    Compute measurement on images, subtract sum of right half from sum of
    left half.

    :param imgs:    set of images, (h, w, n) numpy array
    :return x:      measurements, (n, ) numpy array
    """
    assert len(imgs.shape) == 3

    width = imgs.shape[1]
    sum_rows = np.sum(imgs, dtype=np.float64, axis=0)

    x = np.sum(sum_rows[0:int(width / 2),:], axis=0) - np.sum(sum_rows[int(width / 2):,:], axis=0)

    assert x.shape == (imgs.shape[2], )
    return x


def compute_measurement_lr_discrete(imgs):
    """
    x = compute_measurement_lr_discrete(imgs)

    Calculates difference between left and right half of image(s).

    :param imgs:    set of images, (h, w, n) (or for color images (h, w, 3, n)) np array
    :return x:      measurements, (n, ) np array of values in range <-10, 10>,
    """
    assert len(imgs.shape) in (3, 4)
    assert (imgs.shape[2] == 3 or len(imgs.shape) == 3)

    mu = -563.9
    sigma = 2001.6

    if len(imgs.shape) == 3:
        imgs = np.expand_dims(imgs, axis=2)

    imgs = imgs.astype(np.int32)
    height, width, channels, count = imgs.shape

    x_raw = np.sum(np.sum(np.sum(imgs[:, 0:int(width / 2), :, :], axis=0), axis=0), axis=0) - \
            np.sum(np.sum(np.sum(imgs[:, int(width / 2):, :, :], axis=0), axis=0), axis=0)
    x_raw = np.squeeze(x_raw)

    x = np.atleast_1d(np.round((x_raw - mu) / (2 * sigma) * 10))
    x[x > 10] = 10
    x[x < -10] = -10

    assert x.shape == (imgs.shape[-1], )
    return x


def compute_measurement_ul_discrete(imgs):
    """
    x = compute_measurement_ul_discrete(imgs)

    Calculates difference between upper and lower half of image(s).

    :param imgs:    set of images, (h, w, n) (or for color images (h, w, 3, n)) np array
    :return x:      measurements, (n, ) np array of values in range <-10, 10>,
    """
    assert len(imgs.shape) in (3, 4)
    assert (imgs.shape[2] == 3 or len(imgs.shape) == 3)

    mu = -563.9
    sigma = 2001.6

    if len(imgs.shape) == 3:
        imgs = np.expand_dims(imgs, axis=2)

    imgs = imgs.astype(np.int32)
    height, width, channels, count = imgs.shape

    x_raw = np.sum(np.sum(np.sum(imgs[0:int(height / 2), :, :, :], axis=0), axis=0), axis=0) - \
            np.sum(np.sum(np.sum(imgs[int(height / 2):, :, :, :], axis=0), axis=0), axis=0)
    x_raw = np.squeeze(x_raw)

    x = np.atleast_1d(np.round((x_raw - mu) / (2 * sigma) * 10))
    x[x > 10] = 10
    x[x < -10] = -10

    assert x.shape == (imgs.shape[-1], )
    return x


def create_test_set(images_test, labels_test, letters, alphabet):
    """
    images, labels = create_test_set(images_test, letters, alphabet)

    Return subset of the <images_test> corresponding to <letters>

    :param images_test: test images of all letter in alphabet - np.array (h, w, n)
    :param labels_test: labels for images_test - np.array (n,)
    :param letters:     python string with letters, e.g. 'CN'
    :param alphabet:    alphabet used in images_test - ['A', 'B', ...]
    :return images:     images - np array (h, w, n)
    :return labels:     labels for images, np array (n,)
    """

    images = np.empty((images_test.shape[0], images_test.shape[1], 0), dtype=np.uint8)
    labels = np.empty((0,))
    for i in range(len(letters)):
        letter_idx = np.where(alphabet == letters[i])[0]
        images = np.append(images, images_test[:, :, labels_test == letter_idx], axis=2)
        lab = labels_test[labels_test == letter_idx]
        labels = np.append(labels, np.ones_like(lab) * i, axis=0)

    return images, labels


def show_classification(test_images, labels, letters):
    """
    show_classification(test_images, labels, letters)

    create montages of images according to estimated labels

    :param test_images:     np.array (h, w, n)
    :param labels:          labels for input images np.array (n,)
    :param letters:         string with letters, e.g. 'CN'
    """
    assert isinstance(labels, np.ndarray), "'labels' must be a numpy array!"

    def montage(images, colormap='gray'):
        """
        Show images in grid.

        :param images:      np.array (h, w, n)
        :param colormap:    numpy colormap
        """
        h, w, count = np.shape(images)
        h_sq = int(np.ceil(np.sqrt(count)))
        w_sq = h_sq
        im_matrix = np.zeros((h_sq * h, w_sq * w))

        image_id = 0
        for j in range(h_sq):
            for k in range(w_sq):
                if image_id >= count:
                    break
                slice_w = j * h
                slice_h = k * w
                im_matrix[slice_h:slice_h + w, slice_w:slice_w + h] = images[:, :, image_id]
                image_id += 1
        plt.imshow(im_matrix, cmap=colormap)
        plt.axis('off')
        return im_matrix

    for i in range(len(letters)):
        imgs = test_images[:,:,labels==i]
        subfig = plt.subplot(1,len(letters),i+1)
        montage(imgs)
        plt.title(letters[i])


################################################################################
#####                                                                      #####
#####             Below this line you may insert debugging code            #####
#####                                                                      #####
################################################################################

def main():
    # HERE IT IS POSSIBLE TO ADD YOUR TESTING OR DEBUGGING CODE
    # test
    D1_test = np.array([[0.12, 0.06, 0.14], 
                        [0.08, 0.12, 0.18], 
                        [0.04, 0.12, 0.14]])
    D2_test = np.array([[0.1,   0.075, 0.175], 
                        [0.175, 0.05,  0.125], 
                        [0.1,   0.025, 0.175]])

    q_minimax_discrete, opt_i, eps1, eps2 = minimax_strategy_discrete(D1_test, D2_test)

if __name__ == "__main__":
    main()
