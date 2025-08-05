import cv2
import math
import matplotlib.pyplot as plt
import numpy as np
from skimage import transform, io, img_as_float
from scipy import ndimage
import matplotlib.pyplot as plt


def imgPreprocess(img, size=224):
    """
    Process the image by removing the mean and reszing so that the smallest
    edge is 256. Then take crops and average to predict.
    """
    mean = np.array([103.939, 116.779, 123.68])
    #img = img_as_float(io.imread(img_path)).astype(np.float32)
    # img = img_as_float(io.imread(img_path)).astype(np.float32)
    img = img_as_float(img).astype(np.float32)
    # Resize factor, smallest edge to 256.
    resFac = 256.0/min(img.shape[:2])
    newSize = list(map(int, (img.shape[0]*resFac, img.shape[1]*resFac)))
    img = transform.resize(img, newSize, mode='constant')
    # Calculate offsets of oversampling from caffe's oversample.
    if (size == 224):
        offset = [[0, 0], [0, newSize[1]-224], [newSize[0]-224, 0], [
                 newSize[0]-224, newSize[1]-224], [
                 newSize[0]/2.0-112, newSize[1]/2.0-112]]
    else:
        offset = [[0, 0], [0, newSize[1]-227], [newSize[0]-227, 0], [
                 newSize[0]-227, newSize[1]-227], [
                 newSize[0]/2.0-114, newSize[1]/2.0-114]]
    img = img*255.0
    img[:, :, 0] -= mean[2]
    img[:, :, 1] -= mean[1]
    img[:, :, 2] -= mean[0]
    return img, offset, resFac,  newSize


def pred(net, img):
    synsets = open('ilsvrc_synsets.txt').readlines()
    net.predict([img], oversample=True)
    # Pran edit
    # net.predict([img], oversample=False)
    p = net.blobs['prob'].data
    # mean label
    labels_mean = np.mean(p, axis=0)
    indx_max_mean = np.argmax (labels_mean)

    confidence_score =labels_mean [indx_max_mean]
    confidence_indx = indx_max_mean


    image_label = synsets[indx_max_mean].split(',')[0].strip()
    image_label = image_label[image_label.index(' ')+1:]
    # Individual labels of 5 crops (- ignore mirrored samples)
    crop_labels = [np.argmax(p[i]) for i in range(5)]
    # To check if mean label matches any crop otherwise assign label of center
    if indx_max_mean in crop_labels:
        p_m = indx_max_mean
    else:
        p_m = crop_labels[4]
    # Assign labels to crops
    points = []
    for i in range(5):
        if np.argmax(p[i, :]) == p_m:
            points.append([int(p_m)])
        else:
            points.append(0)

    return points, image_label, confidence_indx, confidence_score


def pred_occuded(net, img_occluded, prev_indx):

    net.predict([img_occluded], oversample=True)
    p = net.blobs['prob'].data
    labels_mean = np.mean(p, axis=0)
    # Claculating score from previous highest_index
    score_ = labels_mean[prev_indx]

    return score_


def outlier_removal(points, diag):
    neighbors = np.zeros((points.shape[0]))
    selPoints = np.empty((1, 2))
    for i in range(points.shape[0]):
        diff = np.sqrt(np.sum(np.square(points-points[i]), axis=1))
        neighbors[i] = np.sum(diff < diag)
    for i in range(points.shape[0]):
        if neighbors[i] > 0.05*points.shape[0]:
            selPoints = np.append(selPoints, points[i:i+1, :], axis=0)
    selPoints = selPoints[1:, :]
    selPoints = selPoints.astype(int)
    return selPoints


def heatmap(img, points, sigma=20):
    k = (np.min(img.shape[:2])) if (
        np.min(img.shape[:2]) % 2 == 1) else (np.min(img.shape[:2])-1)
    mask = np.zeros(img.shape[:2])
    shape = mask.shape
    for i in range(points.shape[0]):
        # Check if inside the image
        if points[i, 0] < shape[0] and points[i, 1] < shape[1]:
            mask[points[i, 0], points[i, 1]] += 1
    # Gaussian blur the points to get a nice heatmap
    blur = cv2.GaussianBlur(mask, (k, k), sigma)
    blur = blur*255/np.max(blur)

    return blur




def bb_increaseConfImg(img_path, points):

    img1 = cv2.imread(img_path)
    b, g, r = cv2.split(img1)
    img = cv2.merge((r, g, b))
    diag = math.sqrt(img.shape[0] ** 2 + img.shape[1] ** 2) * 0.1 # diag_percent=0.1
    values = np.asarray(points)
    selPoints = outlier_removal(values, diag)
    blur = heatmap(np.copy(img), selPoints)     # Make heatmap and show images

    mask = blur > blur.mean()

    label_im, nb_labels = ndimage.label(mask)

    sizes = ndimage.sum(mask, label_im, range(nb_labels + 1))     # Find the largest connected component
    mask_size = sizes < 1000
    remove_pixel = mask_size[label_im]
    label_im[remove_pixel] = 0
    labels = np.unique(label_im)
    label_im = np.searchsorted(labels, label_im)

    # Now that we have only one connected component, extract it's bounding box
    slice_x, slice_y = ndimage.find_objects(label_im == 1)[0]
    # roi = img[slice_x, slice_y]

    b  = slice_x.start
    d  = slice_x.stop
    a  = slice_y.start
    c  = slice_y.stop
    box_pred = [a, b, c, d]

    img_temp = img1.copy()
    # Draw rectangle on img_Temp
    cv2.rectangle(img_temp, (a, b), (c, d), (0, 0, 0), cv2.FILLED)

    loc_nonblack = np.where((img_temp != [0, 0, 0]).all(axis=2))

    img[loc_nonblack] = [0, 0, 0]

    # plt.figure()
    # plt.imshow(img)
    # plt.show()

    return img

