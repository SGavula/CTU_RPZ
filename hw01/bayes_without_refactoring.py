#!/usr/bin/python
# -*- coding: utf-8 -*-

from scipy.stats import norm
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def bayes_risk_discrete(discrete_A, discrete_B, W, q):
    """
    R = bayes_risk_discrete(discrete_A, discrete_B, W, q)

    Compute bayesian risk for a discrete strategy q

    :param discrete_A['Prob']:      pXk(x|A) given as a (n, ) np.array
    :param discrete_A['Prior']:     prior probability pK(A)
    :param discrete_B['Prob']:      pXk(x|B) given as a (n, ) np.array
    :param discrete_B['Prior']:     prior probability pK(B)
    :param W:                       cost function np.array (states, decisions)
                                    (nr. of states and decisions is fixed to 2)
    :param q:                       strategy - (n, ) np.array, values 0 or 1
    :return:                        bayesian risk - python float
    """
    R = 0
    A_prob = discrete_A['Prob']
    A_prior = discrete_A['Prior']
    B_prob = discrete_B['Prob']
    B_prior = discrete_B['Prior']

    # for i in range(len(A_prob)):
        # R += A_prob[i] * A_prior * W[0, q[i]] + B_prob[i] * B_prior * W[1, q[i]]
    R_A = A_prob * A_prior * W[0, q]
    R_B = B_prob * B_prior * W[1, q]
    
    R = np.sum(R_A + R_B)

    return R


def find_strategy_discrete(discrete_A, discrete_B, W):
    """
    q = find_strategy_discrete(distribution1, distribution2, W)

    Find bayesian strategy for 2 discrete distributions.

    :param discrete_A['Prob']:      pXk(x|A) given as a (n, ) np.array
    :param discrete_A['Prior']:     prior probability pK(A)
    :param discrete_B['Prob']:      pXk(x|B) given as a (n, ) np.array
    :param discrete_B['Prior']:     prior probability pK(B)
    :param W:                       cost function np.array (states, decisions)
                                    (nr. of states and decisions is fixed to 2)
    :return:                        q - optimal strategy (n, ) np.array, values 0 or 1
    """
    # A is 0
    # B is 1
    q = np.zeros_like(discrete_A["Prob"], dtype=int)

    # Input data
    A_prob = discrete_A['Prob']
    A_prior = discrete_A['Prior']
    B_prob = discrete_B['Prob']
    B_prior = discrete_B['Prior']

    riskA = A_prob * A_prior * W[0, 0] + B_prob * B_prior * W[1, 0]
    riskB = A_prob * A_prior * W[0, 1] + B_prob * B_prior * W[1, 1]

    q[riskA <= riskB] = 0
    q[riskB < riskA] = 1

    '''
    for i in range(len(A_prob)):
        riskA = A_prob[i] * A_prior * W[0, 0] + B_prob[i] * B_prior * W[1, 0]
        riskB = A_prob[i] * A_prior * W[0, 1] + B_prob[i] * B_prior * W[1, 1]
        if riskA < riskB:
            # We predict A
            q.append(0)
        elif riskB < riskA:
            # We predict B
            q.append(1)
        else:
            # Risks are same so we prefer A 
            q.append(0)
    '''

    return q


def classify_discrete(measurements, q):
    """
    function label = classify_discrete(measurements, q)

    Classify discrete measurement using a strategy q.

    :param measurements:    test set discrete measurements, (n, ) np.array, values from <-10, 10>
    :param q:               strategy (21, ) np.array of 0 or 1
    :return:                image labels, (n, ) np.array of 0 or 1
    """
    label = np.zeros_like(measurements, dtype=int)
    adjusted_indices = (measurements + 10).astype(int)
    label = q[adjusted_indices]
        
    return label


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
                               If there is no threshold, q['t1'] and q['t2'] should be -/+ infinity and all the decision values should be the same
                                (0 preferred if both strategies would have the same risk)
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
        
        # print("a: ", a)
        # print("b: ", b)
        # print("c: ", c)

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
            # print("D: ", D)
            if D > 0:
                # Two real roots
                t1_original = (-b + np.sqrt(D)) / (2 * a)
                t2_original = (-b - np.sqrt(D)) / (2 * a)
                # print("t1: ", t1_original)
                # print("t2: ", t2_original)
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
    :return:        label - classification labels, (n, ) int32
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


def compute_measurement_lr_cont(imgs):
    """
    x = compute_measurement_lr_cont(imgs)

    Compute measurement on images, subtract sum of right half from sum of
    left half.

    :param imgs:    set of images, (h, w, n)
    :return:        measurements, (n, )
    """
    assert len(imgs.shape) == 3

    width = imgs.shape[1]
    sum_rows = np.sum(imgs, dtype=np.float64, axis=0)

    x = np.sum(sum_rows[0:int(width / 2), :], axis=0) - np.sum(sum_rows[int(width / 2):, :], axis=0)

    assert x.shape == (imgs.shape[2], )
    return x


def visualize_discrete(discrete_A, discrete_B, q):
    """
    visualize_discrete(discrete_A, discrete_B, q)

    Visualize a strategy for 2 discrete distributions.

    :param discrete_A['Prob']:      pXk(x|A) given as a (n, ) np.array
    :param discrete_A['Prior']:     prior probability pK(A)
    :param discrete_B['Prob']:      pXk(x|B) given as a (n, ) np.array
    :param discrete_B['Prior']:     prior probability pK(B)
    :param q:                       strategy - (n, ) np.array, values 0 or 1
    """

    joint_A = discrete_A['Prob'] * discrete_A['Prior']
    joint_B = discrete_B['Prob'] * discrete_B['Prior']

    max_prob = np.max([joint_A, joint_B])

    fig = plt.figure()
    ax = fig.add_subplot(111)
    plt.title("Joint probabilities and strategy q")
    plt.xlabel("feature")
    plt.ylabel("joint probabilities")

    bins = np.array(range(joint_A.size + 1)) - int(joint_A.size / 2)

    width = 0.75
    bar_plot_A = plt.bar(bins[:-1], joint_A, width=width, color='b', alpha=0.75)
    bar_plot_B = plt.bar(bins[:-1], joint_B, width=width, color='r', alpha=0.75)

    plt.legend((bar_plot_A, bar_plot_B), (r'$p_{XK}(x,A)$', r'$p_{XK}(x,B)$'))

    sub_level = - max_prob / 8
    height = np.abs(sub_level)
    for idx in range(len(bins[:-1])):
        b = bins[idx]
        col = 'r' if q[idx] == 1 else 'b'
        patch = patches.Rectangle([b - 0.5, sub_level], 1, height, angle=0.0, color=col, alpha=0.75)
        ax.add_patch(patch)

    plt.ylim(bottom=sub_level)
    plt.text(bins[0], -max_prob / 16, 'strategy q')


def visualize_2norm(cont_A, cont_B, q):
    n_sigmas = 5
    n_points = 200

    A_range = (cont_A['Mean'] - n_sigmas * cont_A['Sigma'],
               cont_A['Mean'] + n_sigmas * cont_A['Sigma'])
    B_range = (cont_B['Mean'] - n_sigmas * cont_B['Sigma'],
               cont_B['Mean'] + n_sigmas * cont_B['Sigma'])
    start = min(A_range[0], B_range[0])
    stop = max(A_range[1], B_range[1])

    xs = np.linspace(start, stop, n_points)
    A_joint = cont_A['Prior'] * norm.pdf(xs, cont_A['Mean'], cont_A['Sigma'])
    B_joint = cont_B['Prior'] * norm.pdf(xs, cont_B['Mean'], cont_B['Sigma'])

    fig = plt.figure()
    colors = ['r', 'b']
    plt.plot(xs, A_joint, c=colors[0], label='A')
    plt.plot(xs, B_joint, c=colors[1], label='B')

    plt.axvline(x=q['t1'], c='k', lw=0.5, ls=':')
    plt.axvline(x=q['t2'], c='k', lw=0.5, ls=':')

    offset = 0.000007
    sub_level = -0.000025
    left = xs[0]
    right = xs[-1]

    def clip(x, lb, ub):
        res = x
        if res < lb:
            res = lb
        if res > ub:
            res = ub
        return res
    t1 = clip(q['t1'], xs[0], xs[-1])
    t2 = clip(q['t2'], xs[0], xs[-1])

    patch = patches.Rectangle([left, sub_level], t1-left, -sub_level-offset, angle=0.0,
                              color=colors[q['decision'][0]], alpha=0.75)
    plt.gca().add_patch(patch)
    patch = patches.Rectangle([t1, sub_level], t2-t1, -sub_level-offset, angle=0.0,
                              color=colors[q['decision'][1]], alpha=0.75)
    plt.gca().add_patch(patch)
    patch = patches.Rectangle([t2, sub_level], right-t2, -sub_level-offset, angle=0.0,
                              color=colors[q['decision'][2]], alpha=0.75)
    plt.gca().add_patch(patch)
    plt.legend()

    plt.title("Joint probabilities and strategy q")
    plt.xlabel("image LR feature")
    plt.ylabel("joint probabilities")


def compute_measurement_lr_discrete(imgs):
    """
    x = compute_measurement_lr_discrete(imgs)

    Calculates difference between left and right half of image(s).

    :param imgs:    set of images, (h, w, n) (or for color images (h, w, 3, n)) np.array
    :return:        (n, ) np.array of values in range <-10, 10>,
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


def montage(images, colormap='gray'):
    """
    Show images in grid.

    :param images:  np.array (h, w, n)
    """
    h, w, count = np.shape(images)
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


################################################################################
#####                                                                      #####
#####             Below this line you may insert debugging code            #####
#####                                                                      #####
################################################################################

def main():
    # HERE IT IS POSSIBLE TO ADD YOUR TESTING OR DEBUGGING CODE
    pass

if __name__ == "__main__":
    main()
