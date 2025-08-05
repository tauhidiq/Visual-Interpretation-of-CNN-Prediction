from demo.layers import Fixations
from urllib.request import urlretrieve
from demo.utils import *
import caffe
import os
import glob
# %matplotlib inline

#%%

#initializing the model

# Specifying to use the GPU
caffe.set_mode_gpu()
caffe.set_device(0)

model_path = os.path.join('../models', 'bvlc_alexnet', 'bvlc_alexnet.caffemodel')
if not os.path.isfile(model_path):
        print('Downloading AlexNet weights...')
        urlretrieve ("http://dl.caffe.berkeleyvision.org/bvlc_alexnet.caffemodel", model_path)

net = caffe.Classifier('../models/bvlc_alexnet/deploy.prototxt', model_path, channel_swap=(2,1,0))
# layers = Fixations(net)


def alexNet(points, inc, resFac):
    points = layers.fc(points=points, layer='fc8', prevLayer='fc7', prepreVLayer='fc6')
    points = layers.fc(points=points, layer='fc7', prevLayer='fc6', prepreVLayer='pool5')
    points = layers.fc(points=points, layer='fc6', prevLayer='pool5', prepreVLayer='conv5')
    points = layers.pool(points=points, prevLayer='conv5', K=3, S=2)
    points = layers.conv(points=points,  layer='conv5', prevLayer='conv4', prepreVLayer='conv3', K=3, S=1, P=1, group=True)
    points = layers.conv(points=points,  layer='conv4', prevLayer='conv3', prepreVLayer='pool2', K=3, S=1, P=1, group=True)
    points = layers.conv(points=points,  layer='conv3', prevLayer='pool2', prepreVLayer='conv2', K=3, S=1, P=1)
    points = layers.pool(points=points, prevLayer='conv2', K=3, S=2)
    points = layers.conv(points=points,  layer='conv2', prevLayer='pool1', prepreVLayer='conv1', K=5, S=1, P=2, group=True)
    points = layers.pool(points=points, prevLayer='conv1', K=3, S=2)
    points = layers.conv(points=points,  layer='conv1', prevLayer='data', prepreVLayer='', K=11, S=4, P=0)
    points = layers.data(points=points, inc=inc, resFac=resFac)
    return points


#Load Images
N_images = 100
k=0
img_FOLDER = "/media/pran/Dataset/Imagenet Validation Set/ILSVRC2012_img_val/"
data_path = os.path.join(img_FOLDER,'*JPEG')
files = glob.glob(data_path)
IMG_data = []
for img_path in files:
    IMG_data.append(img_path)
    k=k+1
    if (k>N_images):
        break

# Load xml Files
import csv
import cv2
import glob
import os
import xml.etree.ElementTree as ET
xml_FOLDER = "/media/pran/Dataset/Imagenet Validation Set/ILSVRC2012_bbox_val_v3/val/"
k = 0
bbx_gt = []
xml_files = glob.glob("{}/*xml".format(xml_FOLDER))

for i, xml_file in enumerate(xml_files):
    tree = ET.parse(xml_file)
    path = os.path.join(xml_FOLDER, tree.findtext("./filename"))

    xmin = int(tree.findtext("./object/bndbox/xmin"))
    ymin = int(tree.findtext("./object/bndbox/ymin"))
    xmax = int(tree.findtext("./object/bndbox/xmax"))
    ymax = int(tree.findtext("./object/bndbox/ymax"))

    bbx_gt.append((xmin, ymin, xmax, ymax))
    k = k +1
    if (k>N_images):
        break


#Manually discard some of the faulty images
remove_indices = [24, 129, 130,131, 203, 204, 205]
bbx_gt = [i for j, i in enumerate(bbx_gt) if j not in remove_indices]
IMG_data = [i for j, i in enumerate(IMG_data) if j not in remove_indices]

# Localization scores....



Results =[]
with open('Parameter_results_log.txt', 'w') as myfile:

    for curr in range(0, 11):
        wc = curr/10
        for pre in range(0, 11):
            wp = pre/10
            weights = [wc, wp]

            layers = Fixations(net, wc, wp)
            count = 0
            total_iou = 0
            for k in range(0, N_images):
                img_path = IMG_data[k]
                bbx = bbx_gt[k]
                input_img = cv2.imread(img_path)

                img, offset, resFac, newSize = imgPreprocess(img_path=img_path)
                net.image_dims = newSize
                # points, image_label = pred(net, img)
                # Edit - not new-size .. give original size
                points, image_label = pred(net, input_img)
                points = alexNet(points, offset, resFac)

                curr_iou = bb_iou(bbx_gt[k], img_path, points)

                total_iou = (total_iou + curr_iou)
                # print("Image: " + str(k) + " Count: " + str(count) + " IOU: " + str(curr_iou))
                count = count + 1


            total_iou = (total_iou / count) * 100
            Results.append(total_iou)

            print("w_curr = " + str(wc) + " w_pre = "+str(wp))
            print("Total image : " + str(k) + " total count: " + str(count) + " Final IOU: " + str(total_iou) + " %")
            myString = str(wc) + " "+ str(wp)+ " " + str(total_iou)
            #.write() does not automatically add a newline, like print does
            myfile.write(myString + "\n")

    np.reshape(Results, (curr+1, pre+1))
    np.savetxt('Parameter_results.out', Results, delimiter=' ')








