# %%

# importing the necessary dependencies
from demo.layers import Fixations
# from urllib.request import urlretrieve
from demo.utils import *
import caffe
import os


try:
    from urllib.request import urlretrieve
except:
    from urllib import urlretrieve
# from utils import *

# BACKEND = 'tf'
BACKEND = 'caffe'

if BACKEND == 'tf':
    from demo.tf_helpers import Net, Data
else:
    from caffe.proto import caffe_pb2
    import caffe

# % matplotlib
# inline

# %%

# initializing the model

if BACKEND == 'tf':
    model_path = os.path.join('../models', 'vgg_16', 'vgg16.ckpt.data-00000-of-00001')
    index_path = os.path.join('../models', 'vgg_16', 'vgg16.ckpt.index')
    graph_path = os.path.join('../models', 'vgg_16', 'vgg16.ckpt.meta')
    checkpoint_path = os.path.join('../models', 'vgg_16', 'checkpoint')
    if not os.path.isfile(model_path):
        # currently downloading google drive files through urlretrieve does not work, please download them manually
        print('Downloading VGG-16 weights...')
        urlretrieve('https://drive.google.com/file/d/0B7_JBKQvp2qbUXhpZWl6eTd4eEk/view?usp=sharing', model_path)
        urlretrieve('https://drive.google.com/file/d/0B7_JBKQvp2qbTU9JbW82OWJhMEk/view?usp=sharing', checkpoint_path)
        urlretrieve('https://drive.google.com/file/d/0B7_JBKQvp2qbS1JZMDdyNkNZODQ/view?usp=sharing', graph_path)
        urlretrieve('https://drive.google.com/file/d/0B7_JBKQvp2qbbFZ4SHprSGtESDA/view?usp=sharing', index_path)

    net = Net('../models/vgg_16/vgg16.ckpt.meta', '../models/vgg_16/vgg16.ckpt')

else:
    # Specifying to use the GPU
    # caffe.set_mode_gpu()
    # caffe.set_device(0)

    model_path = os.path.join('../models', 'vgg_16', 'VGG_ILSVRC_16_layers.caffemodel')
    if not os.path.isfile(model_path):
        print('Downloading VGG-16 weights...')
        urlretrieve("http://www.robots.ox.ac.uk/~vgg/software/very_deep/caffe/VGG_ILSVRC_16_layers.caffemodel",
                    model_path)

    net = caffe.Classifier('../models/vgg_16/deploy.prototxt', model_path, channel_swap=(2, 1, 0))

layers = Fixations(net)


# %%

def vgg(points, inc, resFac):
    if BACKEND == 'tf':
        points = layers.fc(points=points, layer='fc3', prevLayer='fc2')
        points = layers.fc(points=points, layer='fc2', prevLayer='fc1')
        points = layers.fc(points=points, layer='fc1', prevLayer='pool4_1')
    else:
        points = layers.fc(points=points, layer='fc8', prevLayer='fc7', prepreVLayer='fc6')
        points = layers.fc(points=points, layer='fc7', prevLayer='fc6', prepreVLayer='pool5')
        points = layers.fc(points=points, layer='fc6', prevLayer='pool5', prepreVLayer='conv5_3')

    points = layers.pool(points=points, prevLayer='conv5_3', K=2, S=2)
    points = layers.conv(points=points, layer='conv5_3', prevLayer='conv5_2', prepreVLayer='conv5_1', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv5_2', prevLayer='conv5_1', prepreVLayer='pool4', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv5_1', prevLayer='pool4', prepreVLayer='conv4_3', K=3, S=1, P=1)
    points = layers.pool(points=points, prevLayer='conv4_3', K=2, S=2)
    points = layers.conv(points=points, layer='conv4_3', prevLayer='conv4_2', prepreVLayer='conv4_1', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv4_2', prevLayer='conv4_1', prepreVLayer='pool3', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv4_1', prevLayer='pool3', prepreVLayer='conv3_3', K=3, S=1, P=1)
    points = layers.pool(points=points, prevLayer='conv3_3', K=2, S=2)
    points = layers.conv(points=points, layer='conv3_3', prevLayer='conv3_2', prepreVLayer='conv3_1', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv3_2', prevLayer='conv3_1', prepreVLayer='pool2', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv3_1', prevLayer='pool2', prepreVLayer='conv2_2', K=3, S=1, P=1)
    points = layers.pool(points=points, prevLayer='conv2_2', K=2, S=2)
    points = layers.conv(points=points, layer='conv2_2', prevLayer='conv2_1', prepreVLayer='pool1', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv2_1', prevLayer='pool1', prepreVLayer='conv1_2', K=3, S=1, P=1)
    points = layers.pool(points=points, prevLayer='conv1_2', K=2, S=2)
    points = layers.data(points=points, inc=inc, resFac=resFac)
    return points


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
N_images = 50000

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

#Load Images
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

#Manually discard some of the faulty images

bbx_gt.pop(24)
IMG_data.pop(24)

bbx_gt.pop(129)
IMG_data.pop(129)

bbx_gt.pop(130)
IMG_data.pop(130)

bbx_gt.pop(131)
IMG_data.pop(131)

# Localization scores....
k=0
heat_all = 0
miss_all = 0
acc = 0
for k in range(0, N_images):

    img_path = IMG_data [k]
    bbx = bbx_gt[k]
    input_img = cv2.imread(img_path)

    img, offset, resFac, newSize = imgPreprocess(img_path=img_path)
    net.image_dims = newSize
    # points, image_label = pred(net, img)
    #Edit - not new-size .. give original size
    points, image_label = pred(net, input_img)
    points = vgg(points, offset, resFac)

    # Locaalization scores.
    heat, miss = bb_pointingGame(bbx_gt[k], img_path, points)
    heat_all = heat + heat_all
    miss_all = miss + miss_all

    pt_score = heat_all / (heat_all + miss_all)
    print("Image: " + str(k) + " heat: " + str(heat) + " miss: " + str(miss) + " pt_score = " + str(pt_score))

pt_score = heat_all / (heat_all + miss_all)
print("Final Pointting Game score: ", str(pt_score))











