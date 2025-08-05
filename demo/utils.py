import cv2
import math, os
import matplotlib.pyplot as plt
import numpy as np
from skimage import transform, io, img_as_float
from scipy import ndimage

def imgPreprocess(img_path, size=224):
    """
    Process the image by removing the mean and reszing so that the smallest
    edge is 256. Then take crops and average to predict.
    """

    mean = np.array([103.939, 116.779, 123.68])
    # img = img_as_float(io.imread(img_path)).astype(np.float32)
    # Pran edit
    img= img_as_float(cv2.imread(img_path)).astype(np.float32)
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
    p_mean = np.argmax(np.mean(p, axis=0))
    image_label = synsets[p_mean].split(',')[0].strip()
    image_label = image_label[image_label.index(' ')+1:]
    # Individual labels of 5 crops (- ignore mirrored samples)
    crop_labels = [np.argmax(p[i]) for i in range(5)]
    # To check if mean label matches any crop otherwise assign label of center
    if p_mean in crop_labels:
        p_m = p_mean
    else:
        p_m = crop_labels[4]
    # Assign labels to crops
    points = []
    for i in range(5):
        if np.argmax(p[i, :]) == p_m:
            points.append([int(p_m)])
        else:
            points.append(0)
    return points, image_label


def outlier_removal(points, diag):
    threshold = 0.09 # Increasing will decrease the region, and vice-verse
    neighbors = np.zeros((points.shape[0]))
    selPoints = np.empty((1, 2))
    for i in range(points.shape[0]):
        diff = np.sqrt(np.sum(np.square(points-points[i]), axis=1))
        neighbors[i] = np.sum(diff < diag)
    for i in range(points.shape[0]):
        if neighbors[i] > threshold*points.shape[0]:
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


def visualize(img_path, points, diag_percent, image_label):
    img = cv2.imread(img_path)
    sh= img.shape


    b, g, r = cv2.split(img)
    img = cv2.merge((r, g, b))
    diag = math.sqrt(img.shape[0]**2 + img.shape[1]**2)*diag_percent
    values = np.asarray(points)
    selPoints = outlier_removal(values, diag)
    # Make heatmap and show images
    hm = heatmap(np.copy(img), selPoints)

    # Original
    _, ax = plt.subplots(1, 3, figsize=(20, 5))
    ax[0].imshow(img), ax[0].axis('off'), ax[0].set_title('Label: '+image_label)
    ax[1].imshow(img), ax[1].axis('off'),
    ax[1].scatter(selPoints[:, 1], selPoints[:, 0]),
    ax[1].set_title('Discriminative locations')
    ax[2].imshow(img), ax[2].imshow(hm, 'jet', alpha=0.6),
    ax[2].axis('off'), ax[2].set_title('Heatmap')
    plt.show()
    plt.close(_)  #

    # try this for saving heatmap
    _, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.imshow(img), ax.imshow(hm, 'jet', alpha=0.6),
    # ax.axis('off'), ax.set_title('Heatmap')
    ax.axis('off')
    # plt.show()
    # save the figure to file
    _.savefig('foo_heatmap.png', transparent = True, bbox_inches = 'tight', pad_inches = 0)
    plt.close(_)  #

    _, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.imshow(img), ax.axis('off'),
    ax.scatter(selPoints[:, 1], selPoints[:, 0]),
    ax.axis('off')
    # save the figure to file
    _.savefig('foo_location.png', transparent=True, bbox_inches='tight', pad_inches=0)
    plt.close(_)  #

    # Dont try
    # fin = cv2.addWeighted(img, 0.7, hm, 0.3, 0)



# def visualize(img_path, points, diag_percent,  image_label):
#     img = cv2.imread(img_path)
#     b, g, r = cv2.split(img)
#     img = cv2.merge((r, g, b))
#     diag = math.sqrt(img.shape[0] ** 2 + img.shape[1] ** 2) * diag_percent
#     values = np.asarray(points)
#     selPoints = outlier_removal(values, diag)
#     # Make heatmap and show images
#     hm = heatmap(np.copy(img), selPoints)
#     # _, ax = plt.subplots(1, 3, figsize=(15, 5))
#     # ax[0].imshow(img), ax[0].axis('off'), ax[0].set_title(image_label)
#     ht = cv2.applyColorMap(np.uint8(hm), cv2.COLORMAP_JET)
#     result = ht + img * 0.4
#     outputname = 'output' + '.jpeg'
#     print(outputname)
#     cv2.imwrite(outputname, result)

    # cam_heatmap = np.array(cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET))
    # fin = cv2.addWeighted(hm, 0.7, img, 0.3, 0)
    # plt.figure()
    # plt.imshow(fin)
    # plt.show()  #
    # cv2.imwrite('occ_image.png', img)
    # cv2.imwrite('occ_heatmap.png', fin)
    # plt.figure()
    # plt.imshow(img_notoccluded)
    # plt.show()  #

def saveImg (count, foldername):
    input_img = cv2.imread('foo.png')
    img_FOLDER = "/media/pran/My Drive/Project/cnn-fixation-pran-experiments/Experiment 1 (Sub Eval)/D_Results_new/"+ foldername+ "/"
    outputpath = img_FOLDER + str(count)+ ".png"
    cv2.imwrite(outputpath, input_img)
    print("save: "+ str(count))


def bb_pointingGame(box_gt, img_path, points):
    img = cv2.imread(img_path)
    b, g, r = cv2.split(img)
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

    mid_x = (a+c)//2
    mid_y = (b+d)//2


    heat = 0
    miss = 0
    if (mid_x > box_gt[0] and mid_x < box_gt[2] and mid_y >box_gt[1] and mid_y<box_gt[3]):
        heat = heat + 1
    else:
        miss = miss + 1

    return heat, miss



def visualize_interLayer( points):

    img_path = 'images/ILSVRC2012_val_00000001.JPEG'
    img = cv2.imread(img_path)
    # cv2.ShowImage('window', img)
    # cv2.imshow('ImageWindow', img)
    plt.figure()
    plt.imshow(img)
    plt.show()  #

    b, g, r = cv2.split(img)
    img = cv2.merge((r, g, b))
    # diag = math.sqrt(img.shape[0]**2 + img.shape[1]**2)*diag_percent
    plt.imshow(img)
    plt.show()


    sizeW = 55
    sizeH = 55
    img = cv2.resize(img, (sizeW,sizeH))
    plt.imshow(img)
    plt.show()

    values = np.asarray(points)
    values = values [4]

    selPoints = np.delete(values, np.s_[:1:], 1)

    img_bigg = img

    for i in range(len(selPoints)):

        val= selPoints[i]
        img_bigg[val[0], val[1]]= (255, 0, 0)

    img_bigg = cv2.resize(img_bigg, (227, 227))

    plt.imshow(img_bigg)
    plt.show()
    image_label = 'label'


    # Make heatmap and show images
    # hm = heatmap(np.copy(img), selPoints)

    _, ax = plt.subplots(1, 3, figsize=(15, 5))

    ax[0].imshow(img), ax[0].axis('off'), ax[0].set_title(image_label)

    ax[1].imshow(img), ax[1].axis('off'),
    ax[1].scatter(selPoints[:, 1], selPoints[:, 0]),
    ax[1].set_title('Proposed')

    ax[2].imshow(img_bigg), ax[2].axis('off'), ax[2].set_title('notun')

    # ax[2].imshow(img), ax[2].imshow(hm, 'jet', alpha=0.6),
    # ax[2].axis('off'), ax[2].set_title('Heatmap')
    plt.show()



def bb_iou(box_gt, img_path, points):

    img = cv2.imread(img_path)
    b, g, r = cv2.split(img)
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
    roi = img[slice_x, slice_y]

    b  = slice_x.start
    d  = slice_x.stop
    a  = slice_y.start
    c  = slice_y.stop
    box_pred = [a, b, c, d]

    cv2.circle(img, (a, b), 10, (255, 0, 0), -1)
    cv2.circle(img, (c, d), 10, (0, 255, 0), -1)

    # plt.figure()
    # plt.imshow(img)
    # plt.show()
    #
    # plt.figure(figsize=(4, 2))
    # plt.axes([0, 0, 1, 1])
    # plt.imshow(roi)
    # plt.axis('off')
    # plt.show()

    # determine the (x, y)-coordinates of the intersection rectangle
    xA = max(box_gt[0], box_pred[0])
    yA = max(box_gt[1], box_pred[1])
    xB = min(box_gt[2], box_pred[2])
    yB = min(box_gt[3], box_pred[3])

    # compute the area of intersection rectangle
    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)

    # compute the area of both the prediction and ground-truth  rectangles
    boxAArea = (box_gt[2] - box_gt[0] + 1) * (box_gt[3] - box_gt[1] + 1)
    boxBArea = (box_pred[2] - box_pred[0] + 1) * (box_pred[3] - box_pred[1] + 1)

    epsilon = 1e-5
    iou = interArea / (float(boxAArea + boxBArea - interArea)+0)

    return iou