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

    distribution1_flat = distribution1.flatten()
    distribution2_flat = distribution2.flatten()
    distribution_ratio = distribution1_flat / distribution2_flat
    # print(distribution_ratio)
    sorted_indices = np.argsort(distribution_ratio)
    # print("sorted_indices: ", sorted_indices)
    # Sort according to sorted indices
    sorted_distribution1 = distribution1_flat[sorted_indices]
    sorted_distribution2 = distribution2_flat[sorted_indices]

    eps1_sum = 0
    eps2_sum = 1

    eps1.append(np.float64(0))
    eps2.append(np.float64(1))

    for i in range(len(distribution1_flat)):
        eps1_sum += sorted_distribution1[i]
        eps2_sum -= sorted_distribution2[i]
        eps1.append(eps1_sum)
        eps2.append(eps2_sum)
    
    eps_max = np.maximum(eps1, eps2)
    opt_i = np.argmin(eps_max)

    q_flat = np.zeros_like(sorted_indices)
    indices_for_ones = sorted_indices[:opt_i]
    q_flat[indices_for_ones] = 1
    # Reshape q_flat to the original distribution shape
    q = q_flat.reshape(distribution1.shape)

    return q, opt_i, np.array(eps1), np.array(eps2)

def classify_discrete(imgs, q):
    """
    function label = classify_discrete(imgs, q)

    Classify images using discrete measurement and strategy q.

    :param imgs:    test set images, (h, w, n) uint8 np array
    :param q:       strategy (21, 21) np array of 0 or 1
    :return:        image labels, (n, ) np array of 0 or 1
    """
    # row index
    lr = compute_measurement_lr_discrete(imgs)
    # column index
    ul = compute_measurement_ul_discrete(imgs)

    # Convert from float to integer
    lr_int = lr.astype(int)
    ul_int = ul.astype(int)

    # Map from original interval to indices
    labels = q[lr_int+10, ul_int+10]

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
    worst_risk = 0

    true_B_prior = 1 - true_A_prior
    distribution_A["Prior"] = true_A_prior
    distribution_B["Prior"] = true_B_prior
    # Find strategy for true_A_prior and true_B_prior
    q = find_strategy_2normal(distribution_A, distribution_B)

    # Loop over all possible priors for A
    for prior_A in np.linspace(0, 1, 101):
        if prior_A == true_A_prior:
            continue
        distribution_A["Prior"] = prior_A
        distribution_B["Prior"] = 1 - prior_A

        risk = bayes_risk_2normal(distribution_A, distribution_B, q)

        if risk > worst_risk:
            worst_risk = risk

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
    q, worst_risk = None, None

    def helper_fun_for_risk(prior):
        return worst_risk_cont(distribution_A, distribution_B, prior)

    opt_prior = opt.fminbound(helper_fun_for_risk, 0, 1)
    distribution_A["Prior"] = opt_prior
    distribution_B["Prior"] = 1 - opt_prior

    q = find_strategy_2normal(distribution_A, distribution_B)

    worst_risk = worst_risk_cont(distribution_A, distribution_B, opt_prior)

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
    # raise NotImplementedError("You have to implement this function.")
    risks = np.zeros_like(distribution_A_priors)

    t1, t2 = q["t1"], q["t2"]
    decisions = q["decision"]

    sigma_A = distribution_A["Sigma"]
    mean_A = distribution_A["Mean"]

    sigma_B = distribution_B["Sigma"]
    mean_B = distribution_B["Mean"]

    decisions_error_A = decisions == 1
    decisions_error_B = decisions == 0
    
    # Computed errors of class A
    error_to_t1_A = norm.cdf(t1, loc=mean_A, scale=sigma_A)
    error_to_t2_A = norm.cdf(t2, loc=mean_A, scale=sigma_A)
    left_error_A = error_to_t1_A
    mid_error_A = error_to_t2_A - left_error_A
    right_error_A = 1 - error_to_t2_A

    # Computed errors of class B
    error_to_t1_B = norm.cdf(t1, loc=mean_B, scale=sigma_B)
    error_to_t2_B = norm.cdf(t2, loc=mean_B, scale=sigma_B)
    left_error_B = error_to_t1_B
    mid_error_B = error_to_t2_B - left_error_B
    right_error_B = 1 - error_to_t2_B

    strategy_error_A = (decisions_error_A[0] * left_error_A) + (decisions_error_A[1] * mid_error_A) + (decisions_error_A[2] * right_error_A)
    strategy_error_B = (decisions_error_B[0] * left_error_B) + (decisions_error_B[1] * mid_error_B) + (decisions_error_B[2] * right_error_B)
    
    for i, prior_A in enumerate(distribution_A_priors):
        # Prios for multiplying the integral error of intervals
        prior_B = 1 - prior_A

        error_A = prior_A * strategy_error_A
        error_B = prior_B * strategy_error_B

        risks[i] = error_A + error_B

    '''
    print("Distribution A: ", distribution_A)
    print("Distribution B: ", distribution_B)
    print("Distribution A priors: ", distribution_A_priors)
    print("Q: ", q)
    '''
    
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
    error = 0

    incorrect = predictions[predictions != labels]
    error = len(incorrect) / len(labels)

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
    # Extract parameters for class A
    s_A = distribution_A["Sigma"]
    m_A = distribution_A["Mean"]
    p_A = distribution_A["Prior"]

    # Extract parameters for class B (letter C)
    s_B = distribution_B["Sigma"]
    m_B = distribution_B["Mean"]
    p_B = distribution_B["Prior"]

    q = {}

    # extreme priors
    eps = 1e-10
    if p_A < eps:
        # if prior A is close to zero we always choose C
        q["t1"] = -float("inf")
        q["t2"] = float("inf")
        q["decision"] = np.array([1, 1, 1], dtype=int)
    elif p_B < eps:
        # if prior C is close to zero we always choose A
        q["t1"] = -float("inf")
        q["t2"] = float("inf")
        q["decision"] = np.array([0, 0, 0], dtype=int)
    else:
        # Calculation of coefficients
        s2_A = s_A**2
        s2_B = s_B**2
        m2_A = m_A**2
        m2_B = m_B**2
        ln_arg = (p_B / p_A) * (s_A / s_B)
        a = s2_A - s2_B
        b = (2 * s2_B * m_A) - (2 * s2_A * m_B)
        c = (s2_A * m2_B) - (s2_B * m2_A) - (np.log(ln_arg) * 2 * s2_A * s2_B)

        if a == 0:
            # same sigmas -> not quadratic
            if b == 0:
                # same sigmas and same means -> not even linear -> constant function
                if c >= 0:
                    q["t1"] = -float("inf")
                    q["t2"] = float("inf")
                    q["decision"] = np.array([0, 0, 0], dtype=int)
                else:
                    q["t1"] = -float("inf")
                    q["t2"] = float("inf")
                    q["decision"] = np.array([1, 1, 1], dtype=int)
            else:
                # same sigmas, different means -> linear equation
                t = -c / b
                if b > 0:
                    # Linear function is increasing
                    q["t1"] = t
                    q["t2"] = t
                    q["decision"] = np.array([1, 0, 0], dtype=int)
                else:
                    # Linear function is decreasing
                    q["t1"] = t
                    q["t2"] = t
                    q["decision"] = np.array([0, 0, 1], dtype=int)
        else:
            D = b**2 - (4 * a * c)
            if D > 0:
                # Two real roots
                t1_original = (-b + np.sqrt(D)) / (2 * a)
                t2_original = (-b - np.sqrt(D)) / (2 * a)
                # t1 < t2
                t1 = min(t1_original, t2_original)
                t2 = max(t1_original, t2_original)

                q["t1"] = t1
                q["t2"] = t2
                if a > 0:
                    # Function is convex
                    q["decision"] = np.array([0, 1, 0], dtype=int)
                else:
                    # Function is concave
                    q["decision"] = np.array([1, 0, 1], dtype=int)
            elif D == 0:
                # One real root
                t = -b / (2*a)
                # Function is convex
                if a > 0:
                    q["t1"] = t
                    q["t2"] = t
                    q["decision"] = np.array([0, 0, 0], dtype=int)
                else:
                    # Function is concave
                    q["t1"] = t
                    q["t2"] = t
                    q["decision"] = np.array([1, 0, 1], dtype=int)
                
            elif D < 0:
                # No real roots
                q["t1"] = -float("inf")
                q["t2"] = float("inf")
                if a > 0:
                    # Function is convex
                    q["decision"] = np.array([0, 0, 0], dtype=int)
                else:
                    # Function is concave
                    q["decision"] = np.array([1, 1, 1], dtype=int)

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
    # Extract parameters for class A
    sigma_A = distribution_A["Sigma"]
    mean_A = distribution_A["Mean"]
    prior_A = distribution_A["Prior"]
    
    # Extract parameters for class B (letter C)
    sigma_B = distribution_B["Sigma"]
    mean_B = distribution_B["Mean"]
    prior_B = distribution_B["Prior"]

    # Roots
    t1 = q["t1"]
    t2 = q["t2"]
    
    sum = 0
    
    for i, strategy in enumerate(q["decision"]):
        # Choose arguments according to strategy
        if strategy == 0:
            prior = prior_A
            mean = mean_A
            sigma = sigma_A
        else:
            prior = prior_B
            mean = mean_B
            sigma = sigma_B
        
        # Calculate integrals
        if i == 0:
            # -inf to t1
            integral_1 = norm.cdf(t1, loc=mean, scale=sigma)
            sum += integral_1 * prior
        elif i == 1:
            # t1 to t2
            cdf_at_t2 = norm.cdf(t2, loc=mean, scale=sigma)
            cdf_at_t1 = norm.cdf(t1, loc=mean, scale=sigma)
            integral_2 = cdf_at_t2 - cdf_at_t1
            sum += integral_2 * prior
        else:
            # t2 to inf
            integral_3 = 1 - norm.cdf(t2, loc=mean, scale=sigma)
            sum += integral_3 * prior

    R = 1 - sum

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
    label = np.zeros_like(measurements, dtype=int)

    t1 = q["t1"]
    t2 = q["t2"]
    
    for i, measurement in enumerate(measurements):
        if measurement < t1:
            # First interval decision
            label[i] = q["decision"][0]
        elif t1 <= measurement < t2:
            # Second interval decision
            label[i] = q["decision"][1]
        else:
            # Third interval decision
            label[i] = q["decision"][2]
            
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
